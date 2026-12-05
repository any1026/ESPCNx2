"""Run Bicubic, train the B0–B3 ESPCN variants, or apply a baseline checkpoint."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from PIL import Image, ImageFilter
import torch
from torch.nn.functional import binary_cross_entropy_with_logits, l1_loss

from baseline_common import (
    COMMIT, bicubic_x2, experiment_device, load_espcn_type, save_checkpoint,
    tensor_image, training_step, y_tensor,
)


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
GROUP_LABELS = {"clean": (0, 0), "blur": (1, 0), "jpeg": (0, 1), "mixed": (1, 1)}
SIGMA_RANGE = (0.4, 1.2)
JPEG_QUALITY_RANGE = (45, 85)
C_COMMIT = "3e2d26433b081385e805f3d9c309a55d47100527"


class ConditionedESPCN(torch.nn.Module):
    def __init__(self, backbone, mode):
        super().__init__()
        from vendor.condition import ConditionBlock

        self.backbone = backbone
        self.block = ConditionBlock()
        self.mode = mode

    def forward(self, low):
        from vendor.condition import forward_espcn

        return forward_espcn(self.backbone, self.block, low, self.mode)


def make_patch(image, path, rng, recipe=None, trace=None):
    if min(image.size) < 128:
        raise ValueError(f"A 128 × 128 HR crop does not fit in {path}")
    left = rng.randrange(image.width - 127)
    top = rng.randrange(image.height - 127)
    context = image.crop((left, top, left + 128, top + 128)).convert("RGB")
    if trace is not None:
        trace.append((path.name, left, top))
    _, sigma, quality = recipe or ("clean", None, None)
    degraded = context.filter(ImageFilter.GaussianBlur(sigma)) if sigma is not None else context
    low = degraded.resize((64, 64), Image.Resampling.BICUBIC)
    if quality is not None:
        with BytesIO() as stream:
            low.save(stream, format="JPEG", quality=quality, subsampling=2)
            stream.seek(0)
            with Image.open(stream) as compressed:
                low = compressed.convert("RGB")
    low = low.crop((8, 8, 56, 56))
    high = context.crop((16, 16, 112, 112))
    return y_tensor(low), y_tensor(high)


def crop_pair(path, rng, cache, recipe=None, trace=None):
    if cache is None:
        with Image.open(path) as image:
            return make_patch(image, path, rng, recipe, trace)
    if path not in cache:
        with Image.open(path) as image:
            cache[path] = image.copy()
    return make_patch(cache[path], path, rng, recipe, trace)


def load_pairs(manifest, mixed):
    raw = manifest.read_bytes()
    rows = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    selected = sorted((row for row in rows if mixed or row["group"] == "clean"), key=lambda row: row["sample_id"])
    sample_ids = [row["sample_id"] for row in selected]
    if not selected or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Training requires pairs with unique sample IDs")
    splits = {row["split"] for row in selected}
    if splits not in ({"startup"}, {"train"}):
        raise ValueError("Training pairs must come from one startup or training split")
    fingerprint = hashlib.sha256(raw)
    pairs = []
    grouped = {}
    targets = {}
    for row in selected:
        group = row["group"]
        if GROUP_LABELS.get(group) != (int(row["blur"]), int(row["jpeg"])):
            raise ValueError(f"Incorrect degradation labels for {row['sample_id']}")
        tensors = []
        for field, size in (("lr_path", (48, 48)), ("hr_path", (96, 96))):
            path = (manifest.parent / row[field]).resolve(strict=True)
            if not path.is_relative_to(manifest.parent):
                raise ValueError(f"Pair path is outside the manifest directory: {path}")
            data = path.read_bytes()
            fingerprint.update(hashlib.sha256(data).digest())
            with Image.open(BytesIO(data)) as image:
                if image.size != size:
                    raise ValueError(f"Expected {size} in {path}, got {image.size}")
                tensors.append(y_tensor(image))
        if mixed:
            source = row["source_id"]
            per_source = grouped.setdefault(source, {})
            previous_hr = targets.setdefault(source, row["hr_path"])
            if group in per_source or row["hr_path"] != previous_hr:
                raise ValueError(f"Expected one group per source and a shared HR target for {source}")
            params = (group, float(row["sigma_hr"]) if row["blur"] == "1" else None,
                      int(row["jpeg_q"]) if row["jpeg"] == "1" else None)
            per_source[group] = (*tensors, params)
        else:
            pairs.append(tuple(tensors))
    if mixed:
        if any(mapping.keys() != GROUP_LABELS.keys() for mapping in grouped.values()):
            raise ValueError("B1 requires all four groups for each source in the pair manifest")
        pairs = [(source, grouped[source]) for source in sorted(grouped)]
    config = {
        "pairs_csv": str(manifest), "sample_ids": sample_ids,
        "split": next(iter(splits)), "data_sha256": fingerprint.hexdigest(),
    }
    return pairs, config


def batch_fingerprint(records):
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def model_fingerprint(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(args):
    variant = args.command.removeprefix("train-").upper()
    mixed = variant != "B0"
    conditioned = variant in ("B2", "B3")
    if mixed and args.batch_size % len(GROUP_LABELS):
        raise ValueError("Mixed-degradation batch size must be divisible by four")
    if args.pairs_csv:
        samples, data_config = load_pairs(args.pairs_csv.resolve(strict=True), mixed)
    else:
        root = args.hr_dir.resolve(strict=True)
        samples = sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not samples:
            raise ValueError(f"No high-resolution training images found in {root}")
        data_config = {"hr_dir": str(root), "image_names": [path.name for path in samples]}
    config = {
        **data_config,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "schedule_steps": args.schedule_steps,
        "upstream_commit": COMMIT,
    }
    if mixed:
        config["degradation"] = {"per_group_per_batch": args.batch_size // len(GROUP_LABELS),
            "seed": args.seed + 1, "sigma_range": list(SIGMA_RANGE),
            "jpeg_quality_range": list(JPEG_QUALITY_RANGE), "jpeg_subsampling": "4:2:0"}
    if conditioned:
        variants_path = Path(__file__).resolve().parent / "vendor" / "variants.json"
        variants = json.loads(variants_path.read_bytes())
        assert variants["label_order"] == ["blur", "jpeg"]
        assert variants["reconstruction_loss"] == "l1" and variants["auxiliary_loss"] == "bce_with_logits"
        mode = variants["variants"][variant]["condition_mode"]
        aux_weight = variants["auxiliary_weight"]
        config["conditioning"] = {"variant": variant, "mode": mode, "auxiliary_weight": aux_weight,
                                  "label_order": variants["label_order"], "c_commit": C_COMMIT}
    if args.checkpoint.exists() and not args.resume:
        raise FileExistsError(f"Use --resume or choose a new checkpoint path: {args.checkpoint}")
    restored = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.resume else None
    if restored is not None and restored["config"] != config:
        raise ValueError("Resume requires the original data configuration, seed, batch size and schedule")

    device = experiment_device(args.device)
    torch.manual_seed(args.seed)
    sampler = random.Random(args.seed)
    degradation = random.Random(args.seed + 1) if mixed else None
    model = load_espcn_type()(2)
    if conditioned:
        model = ConditionedESPCN(model, mode)
        initial_sha256 = model_fingerprint(model)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.schedule_steps, eta_min=1e-5)
    start_step = 0
    if restored is not None:
        model.load_state_dict(restored["model"], strict=True)
        optimizer.load_state_dict(restored["optimizer"])
        scheduler.load_state_dict(restored["scheduler"])
        sampler.setstate(restored["sampler"])
        if mixed:
            degradation.setstate(restored["degradation_rng"])
        torch.set_rng_state(restored["torch_rng"])
        if device.type == "cuda" and restored.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(restored["cuda_rng"], device)
        start_step = restored["step"]
    end_step = start_step + args.steps
    if end_step > args.schedule_steps:
        raise ValueError(f"Requested step {end_step} exceeds schedule length {args.schedule_steps}")

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    loop_start = perf_counter()
    losses = []
    timings = []
    hr_cache = {} if args.cache_hr and args.hr_dir else None
    group_counts = Counter()
    hr_fingerprints, degradation_fingerprints = [], []
    sigmas, qualities = [], []
    bce_losses, total_losses = [], []
    for step in range(start_step + 1, end_step + 1):
        step_start = perf_counter()
        if mixed:
            groups = list(GROUP_LABELS) * (args.batch_size // len(GROUP_LABELS))
            degradation.shuffle(groups)
            trace, recipes, pairs = [], [], []
            for group in groups:
                sample = sampler.choice(samples)
                if args.pairs_csv:
                    source, all_pairs = sample
                    low, high, recipe = all_pairs[group]
                    trace.append(source)
                    pairs.append((low, high))
                else:
                    blur, jpeg = GROUP_LABELS[group]
                    recipe = (group, degradation.uniform(*SIGMA_RANGE) if blur else None,
                              degradation.randint(*JPEG_QUALITY_RANGE) if jpeg else None)
                    pairs.append(crop_pair(sample, sampler, hr_cache, recipe, trace))
                recipes.append(recipe)
            group_counts.update(group for group, _, _ in recipes)
            sigmas.extend(sigma for _, sigma, _ in recipes if sigma is not None)
            qualities.extend(quality for _, _, quality in recipes if quality is not None)
            hr_fingerprints.append(batch_fingerprint(trace))
            degradation_fingerprints.append(batch_fingerprint(recipes))
        elif args.pairs_csv:
            pairs = [sampler.choice(samples) for _ in range(args.batch_size)]
        else:
            pairs = [crop_pair(sampler.choice(samples), sampler, hr_cache) for _ in range(args.batch_size)]
        low_items, high_items = zip(*pairs)
        low = torch.stack(low_items).to(device)
        high = torch.stack(high_items).to(device)
        if conditioned:
            labels = torch.tensor([GROUP_LABELS[group] for group in groups], dtype=low.dtype, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction, auxiliary = model(low)
            if prediction.shape != high.shape:
                raise ValueError(f"Output shape {tuple(prediction.shape)} does not match target {tuple(high.shape)}")
            reconstruction = l1_loss(prediction, high)
            bce = binary_cross_entropy_with_logits(auxiliary.logits, labels)
            total = reconstruction + aux_weight * bce
            total.backward()
            optimizer.step()
            loss, bce_value, total_value = torch.stack((reconstruction.detach(), bce.detach(), total.detach())).tolist()
            if not math.isfinite(bce_value) or not math.isfinite(total_value):
                raise FloatingPointError(f"Non-finite conditioned loss at step {step}")
            bce_losses.append(bce_value)
            total_losses.append(total_value)
        else:
            loss = training_step(model, optimizer, low, high, l1_loss).item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite L1 at step {step}")
        losses.append(loss)
        scheduler.step()
        timings.append(perf_counter() - step_start)
        if step % 500 == 0 or step == end_step:
            state = {
                "config": config, "step": step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "sampler": sampler.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
            }
            if mixed:
                state["degradation_rng"] = degradation.getstate()
            save_checkpoint(state, args.checkpoint)
            if args.keep_checkpoints and step < end_step:
                numbered = args.checkpoint.with_suffix(f".step{step:06d}.pt")
                save_checkpoint(state, numbered)

    result = {
        "status": "passed", "experiment": variant, "loss": f"L1 + {aux_weight:g} BCE" if conditioned else "L1", "start_step": start_step,
        "end_step": end_step, "l1_by_step": losses, "next_lr": optimizer.param_groups[0]["lr"],
        "input": list(low.shape), "output": list(high.shape), "config": config,
        "device": torch.cuda.get_device_name(device) if cuda else "CPU",
        "training_loop_wall_s": round(perf_counter() - loop_start, 3),
        "step_median_ms": round(1000 * median(timings), 3),
        "step_p95_ms": round(1000 * sorted(timings)[math.ceil(0.95 * len(timings)) - 1], 3),
        "samples_per_second": round(args.steps * args.batch_size / sum(timings), 2),
        "decoded_hr_images_cached": len(hr_cache) if hr_cache is not None else None,
        "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if cuda else None,
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2) if cuda else None,
    }
    if mixed:
        result.update(group_counts=dict(group_counts), hr_batch_sha256=hr_fingerprints,
                      degradation_batch_sha256=degradation_fingerprints,
                      observed_sigma_range=[min(sigmas), max(sigmas)],
                      observed_jpeg_quality_range=[min(qualities), max(qualities)])
    if conditioned:
        result.update(initial_model_sha256=initial_sha256, parameters=sum(p.numel() for p in model.parameters()),
                      bce_by_step=bce_losses, total_by_step=total_losses)
    print(json.dumps(result, indent=2, ensure_ascii=True))


def predict(args):
    with Image.open(args.input) as image:
        if args.command == "bicubic":
            result = bicubic_x2(image)
        else:
            device = experiment_device(args.device)
            model = load_espcn_type()(2).to(device).eval()
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"], strict=True)
            with torch.inference_mode():
                output = model(y_tensor(image).unsqueeze(0).to(device))
            result = tensor_image(output[0])
        expected = (image.width * 2, image.height * 2)
    if result.size != expected:
        raise ValueError(f"Expected ×2 output {expected}, got {result.size}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    print(f"{result.width}x{result.height} Y image saved to {args.output}")


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, label in (("train-b0", "clean"), ("train-b1", "four-group mixed"),
                        ("train-b2", "mixed with constant conditioning"),
                        ("train-b3", "mixed with predicted conditioning")):
        training = commands.add_parser(name, help=f"Train on {label} pairs")
        source = training.add_mutually_exclusive_group(required=True)
        source.add_argument("--hr-dir", type=Path)
        source.add_argument("--pairs-csv", type=Path)
        training.add_argument("--checkpoint", type=Path, required=True)
        training.add_argument("--steps", type=positive_int, required=True, help="Updates to perform this time")
        training.add_argument("--schedule-steps", type=positive_int, default=20000)
        training.add_argument("--batch-size", type=positive_int, default=16)
        training.add_argument("--seed", type=int, default=100)
        training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        training.add_argument("--resume", action="store_true")
        training.add_argument("--keep-checkpoints", action="store_true", help="Keep numbered intermediate checkpoints")
        training.add_argument("--cache-hr", action="store_true", help="Reuse decoded HR images in host memory")
        training.set_defaults(run=train)

    cubic = commands.add_parser("bicubic", help="Resize one LR image by two using Bicubic")
    sr = commands.add_parser("predict-b0", help="Run B0 on one LR image")
    sr.add_argument("--checkpoint", type=Path, required=True)
    sr.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for command in (cubic, sr):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(run=predict)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
