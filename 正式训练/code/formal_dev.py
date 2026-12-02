"""Score ESPCN checkpoints on the same manifest-backed development pairs."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import shutil
from statistics import mean

import numpy as np
from PIL import Image
import torch

from baseline_common import bicubic_x2, experiment_device, load_espcn_type
from evaluate_samples import scores
from paired_data import GROUPS, RECIPE, atomic_json, paired_views, prepare
from run_baselines import ConditionedESPCN, GROUP_LABELS


ROOT = Path(__file__).resolve().parent
DEVELOPMENT_RECIPE_SEED = 90801
FINAL_STEP = 20000
DEV_INTERVAL = 1000


def quantize(values):
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def development_pairs(data, output):
    expected = json.loads((ROOT / "dev_manifest.json").read_bytes())
    actual = prepare(data, output, "dev", 4, False)
    if actual != expected:
        raise RuntimeError(f"Development crops differ from the pinned manifest: {output / 'dev.json'}")
    contexts = np.load(output / "dev.npy", mmap_mode="r", allow_pickle=False)
    recipe_rng = random.Random(DEVELOPMENT_RECIPE_SEED)
    rows, low_batches, hr_batches = [], [], []
    for pixels, source in zip(contexts, actual["records"], strict=True):
        sigma = recipe_rng.uniform(*RECIPE["sigma"])
        quality = recipe_rng.randint(*RECIPE["jpeg_q"])
        low, high, _ = paired_views(pixels, sigma, quality)
        low_batches.append(low)
        hr_batches.append(high.expand(len(GROUPS), -1, -1, -1))
        for group in GROUPS:
            blur, jpeg = GROUP_LABELS[group]
            rows.append({
                "image_id": f'{source["image"]:04d}', "left": source["left"],
                "top": source["top"], "group": group,
                "sigma_hr": sigma if blur else None, "jpeg_q": quality if jpeg else None,
            })
    return rows, torch.cat(low_batches), quantize(torch.cat(hr_batches).numpy()[:, 0])


def write_csv(path, rows):
    stage = path.with_suffix(".csv.part")
    with stage.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def group_means(rows, field):
    return {g: mean(row[field] for row in rows if row["group"] == g) for g in GROUPS}


def score_prediction(metadata, hr, out, step, include_ssim=False):
    if hr.shape != out.shape:
        raise ValueError(f"Incompatible development arrays {hr.shape} and {out.shape}")
    delta = hr[:, 2:-2, 2:-2].astype(np.float64) - out[:, 2:-2, 2:-2]
    per_image = -10 * np.log10(np.square(delta / 255).mean(axis=(1, 2)))
    if not np.isfinite(per_image).all():
        raise FloatingPointError("Non-finite development PSNR-Y")
    rows = [{**source, "step": step, "psnr_y": float(psnr)}
            for source, psnr in zip(metadata, per_image, strict=True)]
    means = group_means(rows, "psnr_y")
    report = {"step": step, "cases": len(rows), "macro_psnr_y": mean(means.values()),
              "psnr_y_by_group": means}
    if include_ssim:
        for row, reference, prediction in zip(rows, hr, out, strict=True):
            psnr, ssim = scores(Image.fromarray(reference), Image.fromarray(prediction))
            if not math.isclose(row["psnr_y"], psnr, abs_tol=1e-10) or not math.isfinite(ssim):
                raise ValueError("Development metric failed the D evaluator cross-check")
            row["ssim_y"] = ssim
        means = group_means(rows, "ssim_y")
        report.update(macro_ssim_y=mean(means.values()), ssim_y_by_group=means)
    return rows, report


@torch.inference_mode()
def predict(model, low):
    values = []
    for batch in low.split(16):
        estimate = model(batch)
        if isinstance(estimate, tuple):
            estimate = estimate[0]
        if not torch.isfinite(estimate).all():
            raise FloatingPointError("Non-finite super-resolution output")
        values.append(estimate.cpu())
    return quantize(torch.cat(values).numpy()[:, 0])


def copy_checkpoint(source, target):
    stage = target.with_suffix(".pt.part")
    shutil.copyfile(source, stage)
    stage.replace(target)


def evaluate(data, results, variant):
    metadata, low, hr = development_pairs(data, results / "development")
    if variant == "Bicubic":
        output = results / variant
        output.mkdir(exist_ok=True)
        predictions = np.stack([np.asarray(bicubic_x2(Image.fromarray(im)))
                                for im in quantize(low.numpy()[:, 0])])
        rows, report = score_prediction(metadata, hr, predictions, 0, include_ssim=True)
        write_csv(output / "dev_best_cases.csv", rows)
        atomic_json(output / "dev_selection.json", {"variant": variant, "best": report})
        return

    output = results / variant
    device = experiment_device("cuda")
    low = low.to(device)
    latest = output / "latest.pt"
    final = torch.load(latest, map_location="cpu", weights_only=True)
    model = load_espcn_type()(2)
    if variant in ("B2", "B3"):
        condition = final["config"]["conditioning"]
        if condition["variant"] != variant:
            raise ValueError(f"Conditioned checkpoint does not match {variant}")
        model = ConditionedESPCN(model, condition["mode"])
    model = model.to(device).eval()
    trials = []
    best = None
    last = None
    for step in range(DEV_INTERVAL, FINAL_STEP + 1, DEV_INTERVAL):
        path = latest if step == FINAL_STEP else output / f"latest.step{step:06d}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["step"] != step or state["config"] != final["config"]:
            raise ValueError(f"Development sweep encountered a mismatched checkpoint at {path}")
        model.load_state_dict(state["model"], strict=True)
        predictions = predict(model, low)
        _, report = score_prediction(metadata, hr, predictions, step)
        trials.append({
            "step": step, "cases": report["cases"], "macro_psnr_y": report["macro_psnr_y"],
            **{f"{group}_psnr_y": value for group, value in report["psnr_y_by_group"].items()},
        })
        if best is None or report["macro_psnr_y"] > best[0]["macro_psnr_y"]:
            best = (report, path, predictions)
        if step == FINAL_STEP:
            last = predictions
    best_report, best_path, best_output = best
    best_rows, best_report = score_prediction(metadata, hr, best_output, best_report["step"], include_ssim=True)
    last_rows, last_report = score_prediction(metadata, hr, last, FINAL_STEP, include_ssim=True)
    previous = output / f"latest.step{FINAL_STEP - 500:06d}.pt"
    copy_checkpoint(best_path, output / "best.pt")
    copy_checkpoint(previous, output / "previous.pt")
    write_csv(output / "dev_checkpoints.csv", trials)
    write_csv(output / "dev_best_cases.csv", best_rows)
    write_csv(output / "dev_last_cases.csv", last_rows)
    atomic_json(output / "dev_selection.json", {
        "variant": variant, "selection": "maximum mean of four group mean PSNR-Y; earliest step on ties",
        "recipe_seed": DEVELOPMENT_RECIPE_SEED, "best": best_report, "last": last_report,
    })
    print(f"{variant} dev: best {best_report['step']} ({best_report['macro_psnr_y']:.4f} dB), "
          f"last {FINAL_STEP} ({last_report['macro_psnr_y']:.4f} dB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("variant", choices=("Bicubic", "B0", "B1", "B2", "B3"))
    args = parser.parse_args()
    evaluate(args.data, args.results, args.variant)
