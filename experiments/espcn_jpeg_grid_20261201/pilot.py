"""Development-only comparison of JPEG grid coordinates for ESPCN ×2."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter

import PIL
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F

PREVIOUS = Path(__file__).resolve().parent.parent / "espcn_condition_branches_20261201"
sys.path.insert(0, str(PREVIOUS))
from audit_results import bootstrap
from baseline_common import load_espcn_type, save_checkpoint, y_tensor
from paired_data import GROUPS, RECIPE, atomic_json, guard_splits, jpeg_roundtrip, load_cache, read_hash
from train_condition import cli_device, image_scores, persist_csv


class GridESPCN(nn.Module):
    def __init__(self, conditioned):
        super().__init__()
        self.base = load_espcn_type()(2)
        self.grid = nn.Conv2d(2, 64, 1, bias=False) if conditioned else None
        if self.grid is not None:
            nn.init.zeros_(self.grid.weight)

    def forward(self, low, offsets):
        base = self.base
        if self.grid is None:
            return base(low)
        col_idx = torch.arange(low.shape[-1], device=low.device)
        row_idx = torch.arange(low.shape[-2], device=low.device)
        x = (col_idx + offsets[:, 0, None]).remainder(8).eq(0)
        y = (row_idx + offsets[:, 1, None]).remainder(8).eq(0)
        columns = x[:, None, :].expand(-1, low.shape[-2], -1)
        rows = y[:, :, None].expand(-1, -1, low.shape[-1])
        grid = torch.stack((columns, rows), dim=1).to(low.dtype)
        first = base.relu(base.conv1(low) + self.grid(grid))
        third = base.relu(base.conv3(base.relu(base.conv2(first))))
        return base.pixel_shuffle(base.conv4(third))


def batch(contexts, indices, rng, placebo_rng):
    observed, target, pre_jpeg, offsets, placebo, settings = [], [], [], [], [], []
    for index in indices:
        sigma = rng.uniform(*RECIPE["sigma"])
        quality = rng.randint(*RECIPE["jpeg_q"])
        left, top = (rng.randrange(4, 12) for _ in range(2))
        crop = (left, top, left + 48, top + 48)
        context = Image.fromarray(contexts[index])
        clean = context.resize((64, 64), Image.Resampling.BICUBIC)
        blur = context.filter(ImageFilter.GaussianBlur(sigma)).resize((64, 64), Image.Resampling.BICUBIC)
        lr = [y_tensor(im.crop(crop)) for im in (clean, blur, jpeg_roundtrip(clean, quality),
                                              jpeg_roundtrip(blur, quality))]
        hr = y_tensor(context.crop(tuple(2 * coordinate for coordinate in crop)))
        observed.extend(lr)
        target.extend([hr] * 4)
        pre_jpeg.extend(lr[:2] * 2)
        offsets.extend([(left, top)] * 4)
        placebo.extend([(placebo_rng.randrange(8), placebo_rng.randrange(8))] * 4)
        settings.append((left, top, quality, sigma))
    tensors = tuple(torch.stack(items) for items in (observed, target, pre_jpeg))
    return (*tensors, torch.tensor(offsets), torch.tensor(placebo), settings)


def edge_error(error, offsets, scale):
    """Mean absolute error in the signed gradient, at and away from the grid."""
    coordinates = torch.arange(3, error.shape[-1] - 2, device=error.device)
    error = error[:, 0, 2:-2, 2:-2]
    horizontal = error.diff(dim=2).abs().mean(dim=1)
    vertical = error.diff(dim=1).abs().mean(dim=2)
    jumps = torch.stack((horizontal, vertical), dim=1)
    boundary = (coordinates + scale * offsets[..., None]).remainder(8 * scale).eq(0)
    on = (jumps * boundary).sum(dim=(1, 2)) / boundary.sum(dim=(1, 2))
    off = (jumps * ~boundary).sum(dim=(1, 2)) / (~boundary).sum(dim=(1, 2))
    return on.tolist(), off.tolist()


@torch.inference_mode()
def measure(models, dev, device):
    contexts, manifest = dev
    rows = []
    for model in models.values():
        model.eval()
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = torch.exp(-axis.square() / (2 * 1.5**2))
    axis /= axis.sum()
    kernel = (axis[:, None] * axis[None, :])[None, None]
    rng, placebo_rng = random.Random(90801), random.Random(65091)
    for start in range(0, len(contexts), 4):
        indices = range(start, min(start + 4, len(contexts)))
        low, high, before, offsets, placebo, settings = batch(contexts, indices, rng, placebo_rng)
        low, high, before, offsets, placebo = (x.to(device) for x in (low, high, before, offsets, placebo))
        lr_on, lr_off = edge_error(low - before, offsets, scale=1)
        scores = {}
        model_inputs = [(name, model, placebo if name == "random" else offsets) for name, model in models.items()]
        model_inputs.append(("grid_shifted", models["grid"], offsets + 4))
        for name, model, grid in model_inputs:
            output = model(low, grid)
            if not torch.isfinite(output).all():
                raise FloatingPointError(f"Non-finite result from {name}")
            psnr, ssim = image_scores(output, high, kernel)
            hr_on, hr_off = edge_error(output.clamp(0, 1).mul(255).round().div(255) - high, offsets, scale=2)
            scores[name] = zip(psnr, ssim, hr_on, hr_off)
        metrics = ("psnr_y", "ssim_y", "hr_on", "hr_off")
        arrays = {name: list(values) for name, values in scores.items()}
        for j, index in enumerate(indices):
            left, top, quality, sigma = settings[j]
            context = manifest["records"][index]
            for k, group in enumerate(GROUPS):
                i = 4 * j + k
                row = {"image": context["image"], "context_left": context["left"], "context_top": context["top"],
                       "offset_x": left, "offset_y": top, "group": group, "q": quality, "sigma": sigma,
                       "lr_on": lr_on[i], "lr_off": lr_off[i]}
                row.update({f"{name}_{key}": value for name, values in arrays.items()
                            for key, value in zip(metrics, values[i])})
                rows.append(row)
    return rows


def summarize(rows):
    summary = {}
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        metrics = [key for key in selected[0] if key.endswith(("psnr_y", "ssim_y", "_on", "_off"))]
        means = {name: mean(row[name] for row in selected) for name in metrics}
        comparison = {}
        for reference in ("base", "random", "grid_shifted"):
            sample = defaultdict(list)
            for row in selected:
                delta = row["grid_psnr_y"] - row[f"{reference}_psnr_y"]
                sample[row["image"]].append(delta)
            paired = [mean(values) for values in sample.values()]
            comparison[reference] = {"mean_delta_db": mean(paired), "image_bootstrap_95": bootstrap(paired)}
        summary[group] = {"means": means, "grid_comparisons": comparison}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=PREVIOUS / "pilot_cache")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    contexts, train_meta = load_cache(args.cache, "train")
    dev = load_cache(args.cache, "dev")
    guard_splits(train_meta, dev[1])
    args.output.mkdir(parents=True, exist_ok=False)
    device = cli_device(args.device)

    models = {}
    for name in ("base", "random", "grid"):
        torch.manual_seed(args.seed)
        models[name] = GridESPCN(conditioned=name != "base").to(device)
    # Both conditioned variants start as the exact baseline.
    low = torch.rand(1, 1, 48, 48, device=device)
    offset = torch.tensor([[1, 2]], device=device)
    for name in ("random", "grid"):
        torch.testing.assert_close(models[name](low, offset), models["base"](low, offset), atol=0, rtol=0)

    optimizers = {name: torch.optim.Adam(model.parameters(), lr=0.001) for name, model in models.items()}
    schedulers = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00001)
                  for name, opt in optimizers.items()}
    rng = random.Random(args.seed + 1963)
    placebo_rng = random.Random(args.seed + 65091)
    start = perf_counter()
    for step in range(1, args.steps + 1):
        indices = [rng.randrange(len(contexts)) for _ in range(4)]
        low, high, _, offsets, placebo, _ = batch(contexts, indices, rng, placebo_rng)
        low, high, offsets, placebo = (x.to(device) for x in (low, high, offsets, placebo))
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            output = model(low, placebo if name == "random" else offsets)
            loss = F.l1_loss(output, high)
            loss.backward()
            optimizer.step()
            schedulers[name].step()
        if step % 500 == 0 or step == args.steps:
            print(json.dumps({"step": step, "elapsed_s": round(perf_counter() - start, 2)}), flush=True)
    rows = measure(models, dev, device)
    persist_csv(args.output / "dev.csv", rows)
    config = {"seed": args.seed, "steps_per_arm": args.steps, "batch": 16, "training_images": train_meta["sources"],
              "development_images": dev[1]["sources"], "dev_crops_per_image": dev[1]["crops_per_source"],
              "train_sha256": train_meta["contexts_sha256"], "dev_sha256": dev[1]["contexts_sha256"],
              "code_sha256": read_hash(Path(__file__)), "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "torch": str(torch.__version__), "pillow": PIL.__version__,
              "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}}
    save_checkpoint({"config": config, "models": {name: model.state_dict() for name, model in models.items()}},
                    args.output / "weights.pt")
    atomic_json(args.output / "result.json", {"config": config, "dev": summarize(rows),
                                             "total_seconds": round(perf_counter() - start, 2)})


if __name__ == "__main__":
    main()
