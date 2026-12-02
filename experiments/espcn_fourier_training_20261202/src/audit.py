"""Recompute paired DIV2K metrics from returned per-crop CSVs."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import numpy as np


VARIANTS = ("base", "f025", "f040", "f055")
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
    expected = range(801, 821) if split == "dev" else range(821, 901)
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
        for variant in VARIANTS[1:]:
            delta = arrays[variant] - base
            image_delta = delta.mean(axis=0)
            average = float(image_delta.mean())
            contrasts[variant] = {
                "mean": float(arrays[variant].mean()), "delta": average,
                "relative_pct": 100 * average / base_average if base_average != 0 else None,
                "ci95": paired_interval(image_delta), "per_seed": dict(zip(rows, delta.mean(axis=1).tolist())),
            }
        values[metric] = {"images": len(eligible), "base": base_average, "contrasts": contrasts}
    values["exact_crop_counts"] = {
        variant: {seed: sum(int(r[f"{variant}_exact"]) for r in file) for seed, file in rows.items()}
        for variant in VARIANTS
    }
    return values


def pick_cutoff(summary):
    primary = summary["mixed"]
    candidates = {}
    for variant in VARIANTS[1:]:
        changes = {metric: primary[metric]["contrasts"][variant]["delta"]
                   for metric in ("psnr_y", "f040_rmse", "edge_mae")}
        changes["grid_pct"] = primary["grid_mae"]["contrasts"][variant]["relative_pct"]
        changes["eligible"] = (changes["psnr_y"] >= -0.03 and changes["grid_pct"] <= 1.0
                               and changes["edge_mae"] <= 0 and changes["f040_rmse"] < 0)
        candidates[variant] = changes
    eligible = [arm for arm, row in candidates.items() if row["eligible"]]
    selected = min(eligible, key=lambda arm: (candidates[arm]["f040_rmse"], -candidates[arm]["psnr_y"], arm),
                   default="base")
    return selected, candidates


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
    parser.add_argument("phase", choices=("select", "audit"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed is not None else SEEDS
    fingerprints = stamps(args.root, seeds)
    dev = load_records(args.root, seeds, "dev", args.smoke)
    dev_summary = {group: metrics_for_group(dev, group) for group in GROUPS}
    arm, candidates = pick_cutoff(dev_summary)
    selection = {"selected": arm, "candidates": candidates, "fingerprints": fingerprints}
    selection_file = args.root / "selection.json"
    if args.phase == "select":
        if selection_file.exists() and json.loads(selection_file.read_text(encoding="utf-8")) != selection:
            raise ValueError("Development selection has already been frozen with different inputs")
        write_json(selection_file, selection)
    else:
        if json.loads(selection_file.read_text(encoding="utf-8")) != selection:
            raise ValueError("Development selection failed independent reproduction")
        test = load_records(args.root, seeds, "test", args.smoke)
        test_summary = {group: metrics_for_group(test, group) for group in GROUPS}
        audited = {"selection": selection, "dev": dev_summary, "test": test_summary,
                   "test_csv_sha256": {seed: hash_file(args.root / str(seed) / "test.csv") for seed in seeds}}
        write_json(args.root / "verified_summary.json", audited)
    print(json.dumps({"phase": args.phase, "selected": arm, "candidates": candidates}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
