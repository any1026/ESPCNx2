"""Compare uniform and JPEG-error-weighted gradient targets for the same ESPCN."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import PIL
import torch
from torch.nn import functional as F

from pilot import (PREVIOUS, GROUPS, GridESPCN, atomic_json, batch, bootstrap, cli_device, edge_error,
                   guard_splits, image_scores, load_cache, persist_csv, read_hash, save_checkpoint)


ARMS = ("base", "uniform", "jpeg_weighted")
GRADIENT_WEIGHT = 0.1


def gradient_weights(residual):
    """Map each LR edge to the matching HR edge, with per-image unit mean."""
    weights = []
    for direction, perpendicular in ((-1, -2), (-2, -1)):
        magnitude = residual.diff(dim=direction).abs()
        ratio = (magnitude / (magnitude.mean(dim=(2, 3), keepdim=True) + 1e-6)).clamp(max=4)
        weight = 1 + 0.5 * (ratio - ratio.mean(dim=(2, 3), keepdim=True))
        weights.append(weight.repeat_interleave(2, dim=perpendicular))
    return weights


def aligned_gradient_error(error):
    return (error.diff(dim=-1)[..., 1::2].abs(), error.diff(dim=-2)[..., 1::2, :].abs())


@torch.inference_mode()
def evaluate(models, dev, device):
    contexts, manifest = dev
    rows = []
    for model in models.values():
        model.eval()
    rng, placebo_rng = random.Random(90801), random.Random(65091)
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = torch.exp(-axis.square() / (2 * 1.5**2))
    axis /= axis.sum()
    kernel = (axis[:, None] * axis[None, :])[None, None]
    for start in range(0, len(contexts), 4):
        indices = range(start, min(start + 4, len(contexts)))
        low, high, before, offsets, _, settings = batch(contexts, indices, rng, placebo_rng)
        low, high, before, offsets = (x.to(device) for x in (low, high, before, offsets))
        weights = gradient_weights(low - before)
        results = {}
        for name, model in models.items():
            output = model(low, offsets)
            if not torch.isfinite(output).all():
                raise FloatingPointError(f"Non-finite result from {name}")
            psnr, ssim = image_scores(output, high, kernel)
            quantized_error = output.clamp(0, 1).mul(255).round().div(255) - high
            hr_on, hr_off = edge_error(quantized_error, offsets, scale=2)
            gx_error = aligned_gradient_error(quantized_error)
            high_error = mean_per_patch(gx_error, weights).tolist()
            results[name] = list(zip(psnr, ssim, hr_on, hr_off, high_error))
        metrics = ("psnr_y", "ssim_y", "hr_on", "hr_off", "weighted_gradient_mae")
        for j, index in enumerate(indices):
            left, top, quality, sigma = settings[j]
            context = manifest["records"][index]
            for k, group in enumerate(GROUPS):
                i = 4 * j + k
                row = {"image": context["image"], "context_left": context["left"], "context_top": context["top"],
                       "offset_x": left, "offset_y": top, "group": group, "q": quality, "sigma": sigma}
                row.update({f"{name}_{key}": value for name, values in results.items()
                            for key, value in zip(metrics, values[i])})
                rows.append(row)
    return rows


def mean_per_patch(errors, weights):
    # The two directions have the same size for the square pilot patches.
    return sum((err * weight).mean(dim=(1, 2, 3)) for err, weight in zip(errors, weights)) / 2


def summarize(rows):
    summary = {}
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        means = {key: mean(row[key] for row in selected) for key in selected[0]
                 if key.startswith(tuple(f"{name}_" for name in ARMS))}
        comparisons = {}
        for name, reference in (("jpeg_weighted", "base"), ("jpeg_weighted", "uniform"), ("uniform", "base")):
            by_image = defaultdict(list)
            for row in selected:
                by_image[row["image"]].append(row[f"{name}_psnr_y"] - row[f"{reference}_psnr_y"])
            deltas = [mean(values) for values in by_image.values()]
            comparisons[f"{name}_vs_{reference}"] = {"mean_delta_db": mean(deltas),
                                                     "image_bootstrap_95": bootstrap(deltas)}
        summary[group] = {"means": means, "comparisons": comparisons}
    return summary


def run_seed(args, contexts, train_meta, dev, device, seed):
    output_dir = args.output / str(seed)
    output_dir.mkdir(parents=True, exist_ok=False)
    models = {}
    for name in ARMS:
        torch.manual_seed(seed)
        models[name] = GridESPCN(conditioned=False).to(device)
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=0.001) for name, model in models.items()}
    schedulers = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00001)
                  for name, opt in optimizers.items()}
    rng, placebo_rng = random.Random(seed + 1963), random.Random(seed + 65091)
    start = perf_counter()
    for step in range(1, args.steps + 1):
        indices = [rng.randrange(len(contexts)) for _ in range(4)]
        low, high, before, offsets, _, _ = batch(contexts, indices, rng, placebo_rng)
        low, high, before, offsets = (x.to(device) for x in (low, high, before, offsets))
        weights = gradient_weights(low - before)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            output = model(low, offsets)
            loss = F.l1_loss(output, high)
            if name != "base":
                errors = aligned_gradient_error(output - high)
                if name == "uniform":
                    grad_loss = (errors[0].mean() + errors[1].mean()) / 2
                else:
                    grad_loss = mean_per_patch(errors, weights).mean()
                loss = loss + GRADIENT_WEIGHT * grad_loss
            loss.backward()
            optimizer.step()
            schedulers[name].step()
        if step % 500 == 0 or step == args.steps:
            print(f"seed={seed} step={step} elapsed_s={perf_counter() - start:.2f}", flush=True)
    rows = evaluate(models, dev, device)
    persist_csv(output_dir / "dev.csv", rows)
    config = {"seed": seed, "steps_per_arm": args.steps, "batch": 16, "gradient_weight": GRADIENT_WEIGHT,
              "training_images": train_meta["sources"], "development_images": dev[1]["sources"],
              "dev_crops_per_image": dev[1]["crops_per_source"], "train_sha256": train_meta["contexts_sha256"],
              "dev_sha256": dev[1]["contexts_sha256"], "code_sha256": read_hash(Path(__file__)),
              "shared_pilot_sha256": read_hash(Path(__file__).with_name("pilot.py")),
              "torch": str(torch.__version__), "pillow": PIL.__version__,
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "parameters_per_arm": sum(p.numel() for p in models["base"].parameters())}
    save_checkpoint({"config": config, "models": {name: model.state_dict() for name, model in models.items()}},
                    output_dir / "weights.pt")
    atomic_json(output_dir / "result.json", {"config": config, "dev": summarize(rows),
                                            "total_seconds": round(perf_counter() - start, 2)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=PREVIOUS / "pilot_cache")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(100, 101, 102))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.steps < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use positive training steps and distinct seeds")
    contexts, train_meta = load_cache(args.cache, "train")
    dev = load_cache(args.cache, "dev")
    guard_splits(train_meta, dev[1])
    device = cli_device(args.device)
    for seed in args.seeds:
        run_seed(args, contexts, train_meta, dev, device, seed)


if __name__ == "__main__":
    main()

