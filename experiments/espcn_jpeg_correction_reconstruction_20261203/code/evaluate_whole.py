"""Evaluate a dev-selected JPEG corrector on 80 independent DIV2K whole images."""

import argparse
import csv
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, __version__ as pillow_version
import torch

from correction import Corrector, apply_correction, edge_error_bins, load_backbone, pixel_confidence
from data_pipeline import luminance


GROUPS = ("clean", "jpeg_q45_85", "jpeg_q25", "mixed_q45_85", "mixed_q25", "cropped_q25")
EXPECTED = {f"{i:04d}.png" for i in range(821, 901)}
OPERATORS_SHA = "6dea2ac4fc4848993a4b593f3bf0019dfb4a746a29415559107e720a1801dd4e"


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_hashes(path):
    manifest = json.loads(path.read_bytes())
    if "records" in manifest:
        hashes = {}
        for row in manifest["records"]:
            name, sha = f"{int(row['image']):04d}.png", row["source_sha256"]
            if hashes.setdefault(name, sha) != sha:
                raise ValueError(f"Inconsistent source SHA-256 for {name}")
    else:
        hashes = manifest.get("images_sha256", manifest)
    if set(hashes) != EXPECTED or len(set(hashes.values())) != len(EXPECTED):
        raise ValueError("Manifest must uniquely identify all 80 DIV2K originals 0821..0900")
    return hashes


def load_operators(path):
    if path is None:
        return None
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != OPERATORS_SHA:
        raise ValueError("The supplied operators.py differs from the pinned published prefilter")
    spec = spec_from_file_location("published_prefilter_operators", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def variants(original, label, device):
    """Reproduce C_预处理_20261203 variants, converting reporting phase to [y,x]."""
    w, h = (n - n % 2 for n in original.size)
    hr = original.crop((0, 0, w, h)).convert("RGB")
    rng = random.Random(f"c-prefilter-100:{label}")
    sigma, quality = rng.uniform(.4, 1.2), rng.randint(45, 85)
    clean = hr.resize((w // 2, h // 2), Image.Resampling.BICUBIC)
    blur = hr.filter(ImageFilter.GaussianBlur(sigma)).resize(clean.size, Image.Resampling.BICUBIC)
    truth = luminance(hr)[None].to(device)
    yield "clean", luminance(clean)[None].to(device), truth, (0, 0)
    for group in GROUPS[1:]:
        q = quality if group.endswith("45_85") else 25
        buf = BytesIO()
        source = clean if group.startswith("jpeg") else blur
        source.save(buf, format="JPEG", quality=q, subsampling=2)
        with Image.open(buf) as decoded:
            if group == "cropped_q25":
                low = decoded.crop((3, 5, *decoded.size))
                # First boundary after removing x=3, y=5 occurs at x=5, y=3.
                yield group, luminance(low)[None].to(device), truth[..., 10:, 6:], (3, 5)
            else:
                yield group, luminance(decoded)[None].to(device), truth, (0, 0)


def tiled(model, pixels, scale, halo, tile):
    """Run local convolutions with enough real neighboring pixels for each output tile."""
    h, w = pixels.shape[-2:]
    out = pixels.new_empty(1, 1, h * scale, w * scale)
    for y in range(0, h, tile):
        y1, top, bottom = min(y + tile, h), max(0, y - halo), min(h, y + tile + halo)
        for x in range(0, w, tile):
            x1, left, right = min(x + tile, w), max(0, x - halo), min(w, x + tile + halo)
            pred = model(pixels[..., top:bottom, left:right].contiguous())
            out[..., y*scale:y1*scale, x*scale:x1*scale] = pred[
                ..., (y-top)*scale:(y1-top)*scale, (x-left)*scale:(x1-left)*scale]
    return out


def scores(pred, truth, phase_yx):
    if pred.shape != truth.shape or not torch.isfinite(pred).all():
        raise ValueError("Nonfinite or misaligned whole-image prediction")
    rounded = pred.clamp(0, 1).mul(255).round().div(255)
    error = (rounded[..., 2:-2, 2:-2] - truth[..., 2:-2, 2:-2]).double()
    psnr = (-10 * error.square().mean().clamp_min(1e-12).log10()).item()
    phase = torch.tensor([phase_yx], device=truth.device)
    s, n = edge_error_bins(rounded, truth, phase)["64_plus"]
    count = int(n.item())
    return psnr, 255 * s.item() / count if count else None, count


def measure(group, low, truth, phase, b1, corrector, ops, tile):
    conf = pixel_confidence(low)
    row = dict(group=group, confidence=conf.item(), phase_y=phase[0], phase_x=phase[1])
    for method in ("b1", "learned_soft", *(("adaptive_pixels",) if ops else ())):
        if method == "b1":
            pixels = low
        elif method == "learned_soft":
            pixels = (apply_correction(low, tiled(corrector, low, 1, 4, tile), conf)
                      if row["confidence"] else low)
        else:
            route = ops.select_routing(low, jpeg=False, table=None, phase=None)
            pixels = ops.apply_filter(low, "adaptive", route)
        psnr, edge, count = scores(tiled(b1, pixels, 2, 5, tile), truth, phase)
        row[method + "_psnr_y_db"] = psnr
        row[method + "_edge64_mae_y255"] = edge
        row["edge64_count"] = count

    for suffix in ("psnr_y_db", "edge64_mae_y255"):
        lhs, rhs = row["learned_soft_" + suffix], row["b1_" + suffix]
        row["delta_" + suffix] = None if lhs is None else lhs - rhs
    return row


def paired(rows, left, right):
    pairs = [(r[left], r[right]) for r in rows if r[left] is not None and r[right] is not None]
    if not pairs:
        return dict(images=0, mean_left=None, mean_right=None, mean_delta=None, ci95=None,
                    positive_images=0, negative_images=0)
    a, b = np.asarray(pairs, dtype=np.float64).T
    delta = a - b
    draws = np.random.default_rng(110).choice(delta, size=(10000, len(delta))).mean(axis=1)
    return dict(images=len(delta), mean_left=float(a.mean()), mean_right=float(b.mean()),
                mean_delta=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                positive_images=int((delta > 0).sum()), negative_images=int((delta < 0).sum()))


def summarize(rows, has_adaptive):
    comparisons = [("learned_soft", "b1")]
    if has_adaptive:
        comparisons.extend([("adaptive_pixels", "b1"), ("learned_soft", "adaptive_pixels")])
    groups = {}
    for group in GROUPS:
        records = [r for r in rows if r["group"] == group]
        result = dict(images=len(records), mean_confidence=float(np.mean([r["confidence"] for r in records])))
        for left, right in comparisons:
            result[f"{left}_vs_{right}"] = {s: paired(records, f"{left}_{s}", f"{right}_{s}")
                                            for s in ("psnr_y_db", "edge64_mae_y255")}
        groups[group] = result
    return groups


@torch.inference_mode()
def evaluate(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = source_hashes(args.manifest)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    backbone_sha = digest(args.backbone)
    if state["config"]["backbone_sha256"] != backbone_sha:
        raise ValueError("The supplied B1 differs from the frozen backbone used by this corrector")
    if int(state["step"]) != int(state["best_step"]) or int(state["step"]) <= 0:
        raise ValueError("Expected the checkpoint selected on development images")
    b1 = load_backbone(args.backbone, device)
    corrector = Corrector(state["config"].get("corrector_variant", "relu")).to(device).eval()
    corrector.load_state_dict(state["corrector"], strict=True)
    ops = load_operators(args.operators)
    context = dict(backbone_sha256=backbone_sha, checkpoint_sha256=digest(args.checkpoint),
                   selected_step=int(state["step"]), selected_dev_delta_db=float(state["best_score_db"]),
                   manifest_sha256=digest(args.manifest), tile_lr=args.tile,
                   code_sha256={f: digest(Path(__file__).with_name(f)) for f in
                                ("evaluate_whole.py", "correction.py", "data_pipeline.py")},
                   operators_sha256=OPERATORS_SHA if ops else None, torch=str(torch.__version__),
                   pillow=pillow_version, device=str(device), accelerator=(
                       torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"),
                   protocol="DIV2K 0821-0900, whole images, rounded 8-bit Y, 2-pixel HR border")
    records_dir = args.output / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    context_path = args.output / "context.json"
    if context_path.exists() and json.loads(context_path.read_bytes()) != context:
        raise ValueError("Existing results use a different checkpoint, manifest, code or environment")
    write_json(context_path, context)
    rows = []
    with ZipFile(args.archive) as archive:
        index = {}
        for member in archive.infolist():
            name = PurePosixPath(member.filename).name
            if name in EXPECTED and not member.is_dir() and "__MACOSX" not in PurePosixPath(member.filename).parts:
                if name in index:
                    raise ValueError(f"Duplicate original in ZIP: {name}")
                index[name] = member
        if set(index) != EXPECTED:
            raise ValueError(f"Missing expected originals in ZIP: {sorted(EXPECTED - set(index))}")
        for i, name in enumerate(sorted(EXPECTED), 1):
            raw = archive.read(index[name])
            if hashlib.sha256(raw).hexdigest() != source[name]:
                raise ValueError(f"Original differs from the pinned source: {name}")
            label = name[:-4]
            path = records_dir / f"{label}.json"
            if path.exists():
                records = json.loads(path.read_bytes())
            else:
                with Image.open(BytesIO(raw)) as image:
                    records = [dict(image=label, **measure(g, low, hr, p, b1, corrector, ops, args.tile))
                               for g, low, hr, p in variants(image, label, device)]
                write_json(path, records)
            if [r["group"] for r in records] != list(GROUPS) or any(r["image"] != label for r in records):
                raise ValueError(f"Incomplete or mismatched measurements in {path}")
            rows.extend(records)
            if i % 5 == 0:
                print(f"{i}/{len(EXPECTED)} verified whole images", flush=True)

    temporary = args.output / "measurements.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output / "measurements.csv")
    write_json(args.output / "summary.json", dict(context=context, images=len(EXPECTED), rows=len(rows),
               intervals="10000 paired whole-image bootstrap resamples, seed 110, percentile 95%",
               edge64_units="gray levels 0..255; lower is better; values pooled within each original",
               groups=summarize(rows, ops is not None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "backbone", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--operators", type=Path, help="Pinned C prefilter operators.py for adaptive_pixels")
    parser.add_argument("--tile", type=int, default=256, help="LR tile side, before halos")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.tile < 1:
        parser.error("--tile must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
