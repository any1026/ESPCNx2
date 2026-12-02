"""Recompute paired DIV2K metrics from returned per-crop CSVs."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import numpy as np


VARIANTS = ("base", "f040", "f055", "ramp")
SEEDS = (100, 101, 102)
GROUPS = ("clean", "blur", "jpeg", "mixed", "jpeg_q25", "mixed_q25")
METRICS = ("psnr_y", "ssim_y", "grid_mae", "nongrid_mae", "edge_mae",
           "f025_rmse", "f040_rmse", "f055_rmse")
PAIR_KEYS = ("image", "context_left", "context_top", "offset_x", "offset_y", "group", "q", "sigma", "edges")


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_records(root, seeds, split, smoke):
    reference = None
    records = {}
    expected = {"dev": range(801, 821), "test": range(821, 901), "bsds": range(1, 201)}[split]
    for seed in seeds:
        with (root / str(seed) / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        keys = [tuple(row[key] for key in PAIR_KEYS) for row in rows]
        if not rows or len(set(key[:-3] for key in keys)) != len(rows) or (reference is not None and keys != reference):
            raise ValueError(f"Unpaired or duplicated observation in {split}, seed {seed}")
        groups = Counter((row["group"], int(row["image"])) for row in rows)
        if not smoke and groups != {(group, image): 4 for group in GROUPS for image in expected}:
            raise ValueError(f"Missing observations in {split}, seed {seed}")
        for row in rows:
            group = row["group"]
            q = int(row["q"])
            if (group.endswith("_q25") and q != 25) or (group in ("jpeg", "mixed") and not 45 <= q <= 85):
                raise ValueError(f"Unexpected JPEG quality in {split}: {q}")
        reference = keys
        records[seed] = rows
    return records


def image_values(rows, variant, metric):
    values = defaultdict(list)
    for row in rows:
        if metric == "edge_mae":
            count = int(row["edges"])
            if count == 0:
                continue
            value = float(row[f"{variant}_edge_sum"]) / count
        else:
            value = float(row[f"{variant}_{metric}"])
        if not np.isfinite(value):
            raise FloatingPointError(f"Invalid {variant} {metric}")
        values[int(row["image"])].append(value)
    return {image: mean(crops) for image, crops in values.items()}


def paired_interval(difference):
    rng = np.random.default_rng(1202)
    draws = rng.integers(0, len(difference), (10000, len(difference)))
    return np.quantile(difference[draws].mean(axis=1), [.025, .975]).tolist()


def metrics_for_group(records, group):
    rows = {seed: [r for r in file if r["group"] == group] for seed, file in records.items()}
    values = {}
    for metric in METRICS:
        by_variant = {variant: {seed: image_values(file, variant, metric) for seed, file in rows.items()}
                      for variant in VARIANTS}
        eligible = sorted(by_variant["base"][next(iter(rows))])
        if not eligible:
            continue
        if any(set(by_seed) != set(eligible) for variant in by_variant.values() for by_seed in variant.values()):
            raise ValueError(f"Unpaired metric {group} {metric}")
        arrays = {variant: np.array([[by_seed[i] for i in eligible] for by_seed in mapping.values()])
                  for variant, mapping in by_variant.items()}
        base = arrays["base"]
        base_average = float(base.mean())
        contrasts = {}
        comparisons = [(variant, variant, "base") for variant in VARIANTS[1:]]
        comparisons += [("ramp_vs_f040", "ramp", "f040"), ("ramp_vs_f055", "ramp", "f055")]
        for label, variant, reference in comparisons:
            delta = arrays[variant] - arrays[reference]
            image_delta = delta.mean(axis=0)
            average = float(image_delta.mean())
            reference_average = float(arrays[reference].mean())
            contrasts[label] = {
                "mean": float(arrays[variant].mean()), "delta": average,
                "relative_pct": 100 * average / reference_average if reference_average != 0 else None,
                "ci95": paired_interval(image_delta), "per_seed": dict(zip(rows, delta.mean(axis=1).tolist())),
            }
        values[metric] = {"images": len(eligible), "base": base_average, "contrasts": contrasts}
    values["exact_crop_counts"] = {
        variant: {seed: sum(int(r[f"{variant}_exact"]) for r in file) for seed, file in rows.items()}
        for variant in VARIANTS
    }
    return values


def stamps(root, seeds):
    return {str(seed): {name: hash_file(root / str(seed) / name) for name in ("weights.pt", "dev.csv")}
            for seed in seeds}


def write_json(path, data):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("lock", "audit"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed is not None else SEEDS
    fingerprints = stamps(args.root, seeds)
    dev = load_records(args.root, seeds, "dev", args.smoke)
    dev_summary = {group: metrics_for_group(dev, group) for group in GROUPS}
    lock = {"primary": "ramp_vs_f040", "fingerprints": fingerprints}
    lock_file = args.root / "evaluation_lock.json"
    if args.phase == "lock":
        if lock_file.exists() and json.loads(lock_file.read_text(encoding="utf-8")) != lock:
            raise ValueError("Held-out evaluation has already been frozen with different inputs")
        write_json(lock_file, lock)
    else:
        if json.loads(lock_file.read_text(encoding="utf-8")) != lock:
            raise ValueError("Held-out evaluation lock failed independent reproduction")
        audited = {"lock": lock, "dev": dev_summary}
        splits = ("test",) if args.smoke else ("test", "bsds")
        for split in splits:
            data = load_records(args.root, seeds, split, args.smoke)
            audited[split] = {group: metrics_for_group(data, group) for group in GROUPS}
        audited["csv_sha256"] = {split: {seed: hash_file(args.root / str(seed) / f"{split}.csv") for seed in seeds}
                                 for split in splits}
        write_json(args.root / "verified_summary.json", audited)
    print(json.dumps({"phase": args.phase, "primary": lock["primary"]}), flush=True)


if __name__ == "__main__":
    main()
