"""Independently aggregate the matched ESPCN evaluation files by original image."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean


ARMS = ("base", "b3", "shared", "split")
GROUPS = ("clean", "blur", "jpeg", "mixed")
SCORES = ("psnr_y", "ssim_y")
PAIRS = (("b3", "base"), ("shared", "b3"), ("split", "shared"), ("split", "b3"), ("split", "base"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def row_key(row):
    return tuple(row[key] for key in ("image", "left", "top", "group", "sigma", "jpeg_q"))


def result_data(path):
    meta = read_json(path.with_suffix(".json"))
    with path.with_suffix(".csv").open(encoding="utf-8", newline="") as reader:
        rows = {row_key(row): row for row in csv.DictReader(reader)}
    assert len(rows) == meta["images"] * meta["crops_per_image"] * len(GROUPS), path
    for group in GROUPS:
        subset = [row for key, row in rows.items() if key[3] == group]
        for metric in SCORES:
            value = mean(float(row[metric]) for row in subset)
            assert abs(value - meta["groups"][group][metric]) < 1e-10, (path, metric)
    return meta, rows


def bootstrap(image_differences, seed=30402, count=10000):
    scores = list(image_differences)
    n = len(scores)
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(scores, k=n)) for _ in range(count))
    return [draws[int(0.025 * count)], draws[int(0.975 * count) - 1]]


def comparison(check, reference):
    results = {}
    assert check.keys() == reference.keys(), "Comparison requires exactly the same test cases and recipes"
    for group in GROUPS:
        by_image = defaultdict(list)
        for key, row in check.items():
            if key[3] == group:
                by_image[key[0]].append(float(row["psnr_y"]) - float(reference[key]["psnr_y"]))
        deltas = [mean(values) for values in by_image.values()]
        results[group] = {"mean_delta_db": mean(deltas), "image_bootstrap_95": bootstrap(deltas),
                          "images_improved": sum(v > 0 for v in deltas), "images": len(deltas)}
    return results


def audit(root, split):
    records = {}
    row_sets = {}
    progress = [read_json(root / arm / "progress.json") for arm in ARMS]
    signatures = [record["history"][-1]["route_signature"] for record in progress]
    assert len(set(signatures)) == 1, "Training sample schedules did not match"
    assert all(record["step"] == record["config"]["steps"] for record in progress)
    for arm, run in zip(ARMS, progress):
        path = root / arm
        meta, rows = result_data(path / split)
        assert meta["split"] == split and meta["variant"] == arm
        assert meta["seed"] == run["config"]["seed"] and meta["step"] == run["history"][-1]["best_step"]
        assert sha256((path / "best.pt").read_bytes()).hexdigest() == meta["checkpoint_sha256"]
        assert meta["parameters_inference"] == run["params_inference"]
        records[arm] = meta | {"wall_s": run["wall_this_invocation_s"]}
        row_sets[arm] = rows
    assert len(set(r["parameters_inference"] for arm, r in records.items() if arm in ("shared", "split"))) == 1
    assert len(set(r["contexts_sha256"] for r in records.values())) == 1
    comparisons = {f"{check}_minus_{ref}": comparison(row_sets[check], row_sets[ref]) for check, ref in PAIRS}
    ablations = {}
    for branch in ("jpeg", "blur"):
        path = root / "split" / f"{split}-disabled-{branch}"
        if path.with_suffix(".json").exists():
            meta, rows = result_data(path)
            assert meta["checkpoint_sha256"] == records["split"]["checkpoint_sha256"]
            ablations[f"both_minus_without_{branch}"] = comparison(row_sets["split"], rows)
    config = progress[0]["config"]
    return {"split": split, "train_images": config["train_images"], "steps": config["steps"],
            "device": config["device"], "seed": config["seed"], "route_signature": signatures[0],
            "variants": records, "comparisons": comparisons, "ablations": ablations}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("split", choices=("dev", "test"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(audit(args.root, args.split), indent=2) + "\n", encoding="utf-8")
