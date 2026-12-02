"""Matched DIV2K ESPCN ×2 runs for three cutoff-frequency losses."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from random import Random
import tarfile
from time import perf_counter

import numpy as np
import PIL
from PIL import Image, ImageFilter
import torch
from torch.nn import functional as F

import pilot


EVALUATION_BANDS = {"f025": (0.225, 0.275), "f040": (0.375, 0.425), "f055": (0.525, 0.575)}
TRAINING_BANDS = {"f040": EVALUATION_BANDS["f040"], "f055": EVALUATION_BANDS["f055"], "ramp": (0.25, 0.55)}
MODELS = ("base", *TRAINING_BANDS)
SEEDS = (100, 101, 102)
GROUPS = (*pilot.GROUPS, "jpeg_q25", "mixed_q25")
CALIBRATION_BATCHES = 8
FREQUENCY_GRADIENT_RATIO = 0.2
EDGE_THRESHOLD = 16 / 255


def frequency_terms(shape, device, bands=EVALUATION_BANDS):
    height, width = shape
    y = torch.fft.fftfreq(height, device=device).abs() * 2
    x = torch.fft.fftfreq(width, device=device).abs() * 2
    radius = torch.maximum(y[:, None], x[None, :])
    window = torch.hann_window(height, periodic=False, device=device)[:, None]
    window = window * torch.hann_window(width, periodic=False, device=device)[None, :]
    masks = {}
    for name, (start, end) in bands.items():
        transition = ((radius - start) / (end - start)).clamp(0, 1)
        mask = (1 - torch.cos(torch.pi * transition)) / 2
        masks[name] = mask / mask.sum()
    return window, masks


def spectral_magnitude(error, window):
    return torch.fft.fft2(error * window, norm="ortho").abs()


def frequency_loss(error, window, mask):
    return (spectral_magnitude(error, window) * mask).sum(dim=(-2, -1)).mean()


def make_models(seed, device):
    torch.manual_seed(seed)
    base = pilot.GridESPCN(conditioned=False).to(device)
    if sum(param.numel() for param in base.parameters()) != 58212:
        raise ValueError("Unexpected ESPCN capacity")
    return {"base": base, **{name: deepcopy(base) for name in TRAINING_BANDS}}


def get_batch(contexts, indices, rng, placebo_rng, device):
    low, high, _, offsets, _, settings = pilot.batch(contexts, indices, rng, placebo_rng)
    return low.to(device), high.to(device), offsets.to(device), settings


def calibrate(base, contexts, seed, device, window, masks):
    sampler, rng, placebo = Random(seed + 52091), Random(seed + 1905), Random(3919)
    norms = {name: [] for name in MODELS}
    for _ in range(CALIBRATION_BATCHES):
        indices = sampler.sample(range(len(contexts)), 4)
        low, high, offsets, _ = get_batch(contexts, indices, rng, placebo, device)
        with torch.no_grad():
            residual = base(low, offsets) - high
        residual.requires_grad_()
        norms["base"].append(torch.autograd.grad(residual.abs().mean(), residual)[0].norm().item())
        for name, mask in masks.items():
            gradient = torch.autograd.grad(frequency_loss(residual, window, mask), residual)[0]
            norms[name].append(gradient.norm().item())
    averages = {name: sum(values) / len(values) for name, values in norms.items()}
    if not all(value > 0 and value < float("inf") for value in averages.values()):
        raise FloatingPointError(f"Unusable calibration gradient: {averages}")
    weights = {name: FREQUENCY_GRADIENT_RATIO * averages["base"] / averages[name] for name in masks}
    return {"lambdas": weights, "gradient_norms": averages}


def code_fingerprint():
    root = Path(__file__).resolve().parent
    return {path.relative_to(root).as_posix(): pilot.read_hash(path) for path in sorted(root.rglob("*.py"))}


def provenance(args, sets, seed, device):
    return {
        "seed": seed, "steps": args.steps, "warmup": args.warmup, "batch": 16,
        "contexts": {name: info["contexts_sha256"] for name, (_, info) in sets.items()},
        "recipe": pilot.RECIPE, "transitions": TRAINING_BANDS, "gradient_ratio": FREQUENCY_GRADIENT_RATIO,
        "calibration_batches": CALIBRATION_BATCHES, "code": code_fingerprint(), "torch": str(torch.__version__),
        "pillow": PIL.__version__, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }


def train_seed(args, sets, device, seed):
    contexts, manifest = sets["train"]
    config = provenance(args, sets, seed, device)
    output = args.output / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    final, latest = output / "weights.pt", output / "latest.pt"
    if final.exists():
        saved = torch.load(final, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["step"] != args.steps:
            raise ValueError(f"Existing model belongs to a different experiment: {final}")
        print(f"Verified existing final checkpoint for seed {seed}", flush=True)
        return
    models = make_models(seed, device)
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=0.001) for name, model in models.items()}
    schedulers = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00001)
                  for name, opt in optimizers.items()}
    window, masks = frequency_terms((96, 96), device, TRAINING_BANDS)
    rng, placebo, shuffle = Random(seed + 1963), Random(seed + 65091), Random(seed + 72641)
    order, cursor, completed = [], 0, 0
    observed = set()
    route = "0" * 64
    calibration = None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"Run configuration changed for seed {seed}")
        completed, order, cursor, route, calibration = (state[k] for k in ("step", "order", "cursor", "route", "calibration"))
        observed = set(state["observed"])
        for generator, saved in zip((rng, placebo, shuffle), state["rng"], strict=True):
            generator.setstate(saved)
        for name, model in models.items():
            model.load_state_dict(state["models"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
            schedulers[name].load_state_dict(state["schedulers"][name])
        common = {key: state[key] for key in ("config", "step", "route", "observed", "calibration", "models")}

    start = perf_counter()
    for step in range(completed + 1, args.steps + 1):
        if cursor == len(order):
            order = list(range(len(contexts)))
            shuffle.shuffle(order)
            cursor = 0
        indices = order[cursor:cursor + 4]
        cursor += 4
        low, high, offsets, settings = get_batch(contexts, indices, rng, placebo, device)
        observed.update(manifest["records"][index]["image"] for index in indices)
        route = sha256((route + repr((indices, settings))).encode()).hexdigest()
        active = ("base",) if step <= args.warmup else MODELS
        recent = {}
        for name in active:
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            error = models[name](low, offsets) - high
            loss = error.abs().mean()
            if name in TRAINING_BANDS:
                loss = loss + calibration["lambdas"][name] * frequency_loss(error, window, masks[name])
            recent[name] = loss.detach()
            loss.backward()
            opt.step()
            schedulers[name].step()
        if step == args.warmup:
            for name in TRAINING_BANDS:
                models[name].load_state_dict(models["base"].state_dict())
                optimizers[name].load_state_dict(deepcopy(optimizers["base"].state_dict()))
                schedulers[name].load_state_dict(schedulers["base"].state_dict())
                torch.testing.assert_close(models[name](low, offsets), models["base"](low, offsets), rtol=0, atol=0)
            calibration = calibrate(models["base"], contexts, seed, device, window, masks)
            pilot.atomic_json(output / "calibration.json", calibration)
        if step % 500 == 0 or step in {args.warmup, args.steps}:
            losses = {name: value.item() for name, value in recent.items()}
            if not all(0 <= value < float("inf") for value in losses.values()):
                raise FloatingPointError(f"Non-finite training loss: {losses}")
            common = {"config": config, "step": step, "route": route, "observed": sorted(observed),
                      "calibration": calibration, "models": {name: model.state_dict() for name, model in models.items()}}
            pilot.save_checkpoint({**common, "order": order, "cursor": cursor,
                                   "rng": [gen.getstate() for gen in (rng, placebo, shuffle)],
                                   "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
                                   "schedulers": {name: sched.state_dict() for name, sched in schedulers.items()}}, latest)
            print(json.dumps({"seed": seed, "step": step, "sources": len(observed), "loss": losses,
                              "seconds": round(perf_counter() - start, 2)}), flush=True)
    if not args.smoke and len(observed) != manifest["sources"]:
        raise ValueError(f"Seed {seed} saw only {len(observed)} sources")
    pilot.save_checkpoint(common, final)


def heavy_jpeg(contexts, indices, settings):
    values = []
    for index, (left, top, _, sigma) in zip(indices, settings, strict=True):
        context = Image.fromarray(contexts[index])
        region = (left, top, left + 48, top + 48)
        views = (context, context.filter(ImageFilter.GaussianBlur(sigma)))
        for view in views:
            low = view.resize((64, 64), Image.Resampling.BICUBIC)
            values.append(pilot.y_tensor(pilot.jpeg_roundtrip(low, 25).crop(region)))
    return torch.stack(values)


def true_edge_error(error, target):
    count = torch.zeros(error.shape[0], device=error.device)
    total = torch.zeros_like(count)
    for dimension in (-2, -1):
        reference = target.diff(dim=dimension)
        mask = reference.abs().ge(EDGE_THRESHOLD)
        count += mask.sum(dim=(1, 2, 3))
        total += (error.diff(dim=dimension).abs() * mask).sum(dim=(1, 2, 3))
    return total, count


@torch.inference_mode()
def evaluate(models, dataset, device, limit=None):
    contexts, manifest = dataset
    for model in models.values():
        model.eval()
    window, masks = frequency_terms((92, 92), device)
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = (-axis.square() / (2 * 1.5**2)).exp()
    axis /= axis.sum()
    kernel = (axis[:, None] * axis[None, :])[None, None]
    rng, placebo = Random(90801), Random(65091)
    rows = []
    for start in range(0, limit or len(contexts), 4):
        indices = range(start, min(start + 4, len(contexts)))
        low, high, offsets, settings = get_batch(contexts, indices, rng, placebo, device)
        q25 = heavy_jpeg(contexts, indices, settings).to(device)
        low = torch.cat((low, q25))
        high = torch.cat((high, high[2::4].repeat_interleave(2, 0)))
        offsets = torch.cat((offsets, offsets[2::4].repeat_interleave(2, 0)))
        truth = high[..., 2:-2, 2:-2]
        no_error = torch.zeros_like(truth)
        _, edge_counts = true_edge_error(no_error, truth)
        stats = {}
        for name, model in models.items():
            output = model(low, offsets)
            if not torch.isfinite(output).all():
                raise FloatingPointError(f"Non-finite predictions: {name}")
            error = output.clamp(0, 1).mul(255).round().div(255) - high
            interior = error[..., 2:-2, 2:-2]
            psnr, ssim = pilot.image_scores(output, high, kernel)
            exact = ~interior.flatten(1).ne(0).any(1)
            if any(value != value for value in psnr + ssim):
                raise FloatingPointError(f"Non-finite evaluation metric: {name}")
            on, off = pilot.edge_error(error, offsets, scale=2)
            edge_sum, _ = true_edge_error(interior, truth)
            power = spectral_magnitude(interior, window).square()
            values = {"psnr_y": [min(120, value) for value in psnr], "ssim_y": ssim, "grid_mae": on,
                      "nongrid_mae": off, "edge_sum": edge_sum.tolist(), "exact": exact.int().tolist()}
            for freq, mask in masks.items():
                values[f"{freq}_rmse"] = (power.mul(mask).sum(dim=(1, 2, 3)).sqrt()).tolist()
            stats[name] = values
        counts = edge_counts.int().tolist()
        for position, index in enumerate(indices):
            left, top, quality, sigma = settings[position]
            source = manifest["records"][index]
            for group_id, group in enumerate(GROUPS):
                i = 4 * position + group_id if group_id < 4 else 4 * len(indices) + 2 * position + group_id - 4
                row = {"image": source["image"], "context_left": source["left"], "context_top": source["top"],
                       "offset_x": left, "offset_y": top, "group": group,
                       "q": 25 if group_id >= 4 else quality if group in ("jpeg", "mixed") else 0,
                       "sigma": sigma if group in ("blur", "mixed", "mixed_q25") else 0, "edges": counts[i]}
                for name, values in stats.items():
                    row.update({f"{name}_{key}": series[i] for key, series in values.items()})
                rows.append(row)
    return rows


def selection_stamps(output, seeds):
    return {str(seed): {name: pilot.read_hash(output / str(seed) / name) for name in ("weights.pt", "dev.csv")}
            for seed in seeds}


def load_bsds(archive, sets):
    rng = Random(8121)
    contexts, records = [], []
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and "/images/test/" in m.name and m.name.endswith(".jpg")]
        if len(members) != 200:
            raise ValueError("Expected the 200 BSDS500 test photographs")
        for index, member in enumerate(sorted(members, key=lambda item: item.name), start=1):
            raw = tar.extractfile(member).read()
            digest = sha256(raw).hexdigest()
            with Image.open(BytesIO(raw)) as source:
                width, height = source.size
                for position in rng.sample(range((width - 127) * (height - 127)), 4):
                    top, left = divmod(position, width - 127)
                    crop = source.crop((left, top, left + 128, top + 128)).convert("RGB")
                    contexts.append(np.array(crop))
                    records.append({"image": index, "file": PurePosixPath(member.name).name, "left": left,
                                    "top": top, "source_sha256": digest})
    if len({record["source_sha256"] for record in records}) != 200:
        raise ValueError("Duplicate photographs in BSDS500")
    metadata = {"sources": 200, "contexts_sha256": pilot.read_hash(archive), "records": records}
    pilot.guard_splits(*(info for _, info in sets.values()), metadata)
    return contexts, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "dev", "test", "bsds"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=10000, type=int)
    parser.add_argument("--warmup", default=1000, type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--bsds-archive", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.warmup < args.steps:
        parser.error("Training needs at least one warm-up and one frequency step")
    seeds = (args.seed,) if args.seed is not None else SEEDS
    device = pilot.cli_device(args.device)
    sets = {split: pilot.load_cache(args.cache, split) for split in ("train", "dev", "test")}
    pilot.guard_splits(*(metadata for _, metadata in sets.values()))
    if not args.smoke and any(not meta["complete_split"] for _, meta in sets.values()):
        raise ValueError("Formal experiment requires all DIV2K partitions")
    if len(sets["train"][0]) % 4:
        raise ValueError("Training cache must yield full batches")
    dataset = sets.get(args.stage)
    if args.stage in ("test", "bsds"):
        lock = json.loads((args.output / "evaluation_lock.json").read_text(encoding="utf-8"))
        if lock["fingerprints"] != selection_stamps(args.output, seeds):
            raise ValueError("Weights or development records changed before held-out evaluation")
    if args.stage == "bsds":
        if args.bsds_archive is None:
            parser.error("--bsds-archive is required for BSDS500")
        dataset = load_bsds(args.bsds_archive, sets)
        pilot.atomic_json(args.output / "bsds_manifest.json", dataset[1])
    for seed in seeds:
        out = args.output / str(seed)
        if args.stage == "train":
            train_seed(args, sets, device, seed)
            continue
        state = torch.load(out / "weights.pt", map_location="cpu", weights_only=True)
        if state["config"] != provenance(args, sets, seed, device) or state["step"] != args.steps:
            raise ValueError("Checkpoint provenance check failed")
        models = make_models(seed, device)
        for name, model in models.items():
            model.load_state_dict(state["models"][name])
        rows = evaluate(models, dataset, device, 4 if args.smoke else None)
        pilot.persist_csv(out / f"{args.stage}.csv", rows)
        print(json.dumps({"seed": seed, "scored": args.stage, "rows": len(rows),
                          "weights": pilot.read_hash(out / "weights.pt")}), flush=True)


if __name__ == "__main__":
    main()
