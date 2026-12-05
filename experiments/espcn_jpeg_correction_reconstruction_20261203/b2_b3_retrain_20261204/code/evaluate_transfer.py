"""Compare the transferred and separately retrained JPEG correctors on B2 and B3."""

import argparse
import csv
from io import BytesIO
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

from baseline_common import load_espcn_type
from correction import Corrector, apply_correction, pixel_confidence
from evaluate_whole import (EXPECTED, GROUPS, digest, load_operators, paired,
                            scores, source_hashes, tiled, variants, write_json)
from run_baselines import ConditionedESPCN


MODES = {"B2": "constant", "B3": "predicted"}
METRICS = ("psnr_y_db", "edge64_mae_y255")
CODE_FILES = ("evaluate_transfer.py", "evaluate_whole.py", "correction.py", "data_pipeline.py",
              "operators.py", "baseline_common.py", "run_baselines.py", "vendor/condition.py",
              "vendor/espcn_upstream.py", "train.py")


def load_conditioned(path, variant, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    condition = state["config"]["conditioning"]
    mode = MODES[variant]
    if condition["variant"] != variant or condition["mode"] != mode:
        raise ValueError(f"{path} does not contain the expected {variant} checkpoint")
    model = ConditionedESPCN(load_espcn_type()(2), mode)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval().requires_grad_(False), int(state["step"])


def predict(model, low, truth, phase):
    # B3 uses global pooling on conv2, so send the entire image into its native forward path.
    output, aux = model(low)
    psnr, edge, edge_count = scores(output, truth, phase)
    p_blur, p_jpeg = aux.probabilities[0].tolist()
    c_blur, c_jpeg = aux.condition[0].tolist()
    return dict(psnr_y_db=psnr, edge64_mae_y255=edge, edge64_count=edge_count,
                p_blur=p_blur, p_jpeg=p_jpeg, condition_blur=c_blur, condition_jpeg=c_jpeg)


def correct_low(low, corrector, confidence, tile):
    residual = tiled(corrector, low, 1, 4, tile)
    return apply_correction(low, residual, confidence)


def measure(label, group, low, truth, phase, models, corrector, new_correctors, operators, tile):
    confidence = pixel_confidence(low)
    active = confidence.item()
    transferred = correct_low(low, corrector, confidence, tile) if active else low
    route = operators.select_routing(low, jpeg=False, table=None, phase=None)
    adaptive = operators.apply_filter(low, "adaptive", route)
    for variant, model in models.items():
        direct = predict(model, low, truth, phase)
        methods = {
            "direct": direct,
            "learned_soft": predict(model, transferred, truth, phase) if active else direct,
            "adaptive_pixels": predict(model, adaptive, truth, phase),
        }
        if active:
            retrained = correct_low(low, new_correctors[variant], confidence, tile)
            methods["retrained"] = predict(model, retrained, truth, phase)
        else:
            methods["retrained"] = direct
        row = dict(image=label, group=group, variant=variant, confidence=active,
                   phase_y=phase[0], phase_x=phase[1])
        for method, stats in methods.items():
            row.update({f"{method}_{name}": value for name, value in stats.items()})
        yield row


def summarize(rows):
    outcome = {}
    comparisons = (("learned_soft", "direct"), ("adaptive_pixels", "direct"),
                   ("learned_soft", "adaptive_pixels"), ("retrained", "direct"),
                   ("retrained", "learned_soft"), ("retrained", "adaptive_pixels"))
    for variant in MODES:
        outcome[variant] = {}
        for group in GROUPS:
            records = [r for r in rows if r["variant"] == variant and r["group"] == group]
            result = dict(images=len(records), active_images=sum(r["confidence"] > 0 for r in records),
                          mean_confidence=float(np.mean([r["confidence"] for r in records])))
            for left, right in comparisons:
                result[f"{left}_vs_{right}"] = {
                    metric: paired(records, f"{left}_{metric}", f"{right}_{metric}")
                    for metric in METRICS
                }
            if variant == "B3":
                for method in ("learned_soft", "retrained"):
                    result[f"predicted_conditions_{method}_vs_direct"] = {
                        name: paired(records, f"{method}_{name}", f"direct_{name}")
                        for name in ("p_blur", "p_jpeg")
                    }
            outcome[variant][group] = result
    return outcome


def load_retrained(run, variant, backbone, manifest, device):
    latest = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    best_path = run / "best.pt"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    cfg = best["config"]
    if (latest["step"] != 20_000 or best["step"] != latest["best_step"] or latest["config"] != cfg
            or cfg["variant"] != variant or cfg["backbone_sha256"] != digest(backbone)
            or cfg["train_manifest_sha256"] != digest(manifest)
            or cfg["training_views"] != ["jpeg", "mixed"]):
        raise ValueError(f"Incompatible or incomplete {variant} training checkpoints: {run}")
    model = Corrector(cfg["corrector_variant"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(best["corrector"], strict=True)
    metadata = dict(sha256=digest(best_path), best_step=best["step"], final_step=latest["step"],
                    best_score_db=best["best_score_db"])
    return model, metadata


@torch.inference_mode()
def evaluate(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = source_hashes(args.manifest)
    paths = {"B2": args.b2, "B3": args.b3}
    loaded = {variant: load_conditioned(path, variant, device) for variant, path in paths.items()}
    models = {variant: model for variant, (model, _) in loaded.items()}
    new_runs = {"B2": args.retrained_b2, "B3": args.retrained_b3}
    retrained = {variant: load_retrained(run, variant, paths[variant], args.train_manifest, device)
                 for variant, run in new_runs.items()}
    new_correctors = {variant: model for variant, (model, _) in retrained.items()}
    state = torch.load(args.corrector, map_location="cpu", weights_only=True)
    corrector_sha = digest(args.corrector)
    selection = json.loads(args.selection.read_bytes())
    selected = selection["runs"][selection["selected"]]
    if selected["checkpoint_sha256"] != corrector_sha or selected["step"] != state["step"]:
        raise ValueError("The supplied JPEG corrector does not match the selected B1-trained corrector")
    corrector = Corrector(state["config"]["corrector_variant"]).to(device).eval().requires_grad_(False)
    corrector.load_state_dict(state["corrector"], strict=True)
    code = Path(__file__).resolve().parent
    operators = load_operators(code / "operators.py")
    context = dict(corrector_sha256=corrector_sha, corrector_step=state["step"],
                   corrector_training_backbone_sha256=state["config"]["backbone_sha256"],
                   retrained={variant: metadata for variant, (_, metadata) in retrained.items()},
                   train_manifest_sha256=digest(args.train_manifest),
                   backbones={k: dict(sha256=digest(p), step=loaded[k][1], mode=MODES[k])
                              for k, p in paths.items()}, manifest_sha256=digest(args.manifest),
                   code_sha256={name: digest(code / name) for name in CODE_FILES},
                   corrector_tile_lr=args.tile,
                   protocol="DIV2K 0821-0900; full-image native B2/B3; 8-bit Y; 2-pixel HR border",
                   torch=str(torch.__version__), pillow=pillow_version, numpy=np.__version__,
                   accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    output = args.output
    records = output / "records"
    records.mkdir(parents=True, exist_ok=True)
    context_path = output / "context.json"
    if context_path.exists() and json.loads(context_path.read_bytes()) != context:
        raise ValueError("Output already belongs to a different checkpoint, source or runtime")
    write_json(context_path, context)
    rows = []
    expected_rows = [(group, variant) for group in GROUPS for variant in MODES]
    with ZipFile(args.archive) as archive:
        members = {}
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.name in EXPECTED and "__MACOSX" not in path.parts and not member.is_dir():
                if path.name in members:
                    raise ValueError(f"Duplicate original in ZIP: {path.name}")
                members[path.name] = member
        if set(members) != EXPECTED:
            raise ValueError(f"Missing originals in ZIP: {sorted(EXPECTED - members.keys())}")
        for i, name in enumerate(sorted(EXPECTED), 1):
            raw = archive.read(members[name])
            if hashlib.sha256(raw).hexdigest() != source[name]:
                raise ValueError(f"Image differs from pinned DIV2K data: {name}")
            label = Path(name).stem
            record = records / f"{label}.json"
            if record.exists():
                result = json.loads(record.read_bytes())
            else:
                with Image.open(BytesIO(raw)) as image:
                    result = [row for group, low, truth, phase in variants(image, label, device)
                              for row in measure(label, group, low, truth, phase, models, corrector,
                                                 new_correctors, operators, args.tile)]
                write_json(record, result)
            if [(r["group"], r["variant"]) for r in result] != expected_rows or any(
                    r["image"] != label for r in result):
                raise ValueError(f"Incomplete or mismatched measurement: {record}")
            rows.extend(result)
            if i == 1 or i % 5 == 0:
                print(f"{i}/{len(EXPECTED)} verified full images", flush=True)
    temporary = output / "measurements.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "measurements.csv")
    write_json(output / "summary.json", dict(context=context, images=len(EXPECTED), rows=len(rows),
               intervals="10000 paired whole-image bootstrap resamples, seed 110, percentile 95%",
               strongest_edge_unit="0..255 luminance levels; lower is better", variants=summarize(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "train-manifest", "b2", "b3", "corrector", "selection",
                 "retrained-b2", "retrained-b3", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--tile", type=int, default=256, help="LR tile size for the JPEG corrector")
    args = parser.parse_args()
    if args.tile < 1:
        parser.error("--tile must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
