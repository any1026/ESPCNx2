"""Recompute matched seed and image contrasts from the server's raw evaluations."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "reference"))
from audit_results import bootstrap


METHODS = ("base", "random", "grid", "grid_shifted", "uniform", "jpeg_weighted")
CONTRASTS = (("uniform", "base"), ("jpeg_weighted", "base"), ("jpeg_weighted", "uniform"),
             ("grid", "base"), ("grid", "random"), ("grid", "grid_shifted"))
GROUPS = ("clean", "blur", "jpeg", "mixed")
SEEDS = (100, 101, 102)
KEY = ("image", "context_left", "context_top", "offset_x", "offset_y", "group", "q", "sigma")


def file_hash(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_results(runs, split):
    results = {}
    manifests = {}
    expected_images = 20 if split == "dev" else 80
    for seed in SEEDS:
        root = runs / str(seed)
        manifest = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        assert manifest["weights_sha256"] == file_hash(root / "weights.pt")
        assert manifest["rows"] == expected_images * 16 and manifest["images"] == expected_images
        with (root / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            raw = list(csv.DictReader(stream))
        keyed = {tuple(row[key] for key in KEY): row for row in raw}
        assert len(keyed) == len(raw) == manifest["rows"]
        if results:
            assert keyed.keys() == results[SEEDS[0]].keys()
            assert manifest["contexts_sha256"] == manifests[SEEDS[0]]["contexts_sha256"]
        results[seed] = keyed
        manifests[seed] = manifest
    return results, manifests


def summarize(results, manifests, group):
    means_by_seed = {}
    for seed, data in results.items():
        rows = [row for key, row in data.items() if key[5] == group]
        means_by_seed[seed] = {}
        for method in METHODS:
            metrics = ("psnr_y", "ssim_y", "hr_on", "hr_off")
            if method in ("base", "uniform", "jpeg_weighted"):
                metrics = (*metrics, "weighted_gradient_mae")
            values = {metric: mean(float(row[f"{method}_{metric}"]) for row in rows) for metric in metrics}
            branch = "grid" if method in ("random", "grid", "grid_shifted") else "gradient"
            recorded = manifests[seed][branch][group]["means"]
            for metric, value in values.items():
                assert abs(value - recorded[f"{method}_{metric}"]) < 1e-10
            means_by_seed[seed][method] = values
    pooled = {name: {metric: mean(means_by_seed[seed][name][metric] for seed in SEEDS)
                     for metric in means_by_seed[SEEDS[0]][name]} for name in METHODS}
    contrasts = {}
    for method, reference in CONTRASTS:
        by_image = defaultdict(list)
        per_seed = {}
        for seed in SEEDS:
            differences = []
            for key, row in results[seed].items():
                if key[5] == group:
                    delta = float(row[f"{method}_psnr_y"]) - float(row[f"{reference}_psnr_y"])
                    differences.append(delta)
                    by_image[key[0]].append(delta)
            per_seed[seed] = mean(differences)
        assert len(by_image) == manifests[SEEDS[0]]["images"]
        assert all(len(deltas) == 4 * len(SEEDS) for deltas in by_image.values())
        paired = [mean(deltas) for deltas in by_image.values()]
        contrasts[f"{method}_vs_{reference}"] = {"delta_db": mean(paired), "per_seed_db": per_seed,
                                                 "image_bootstrap_95_db": bootstrap(paired)}
    return {"means": pooled, "means_by_seed": means_by_seed, "psnr_contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {}
    dev = None
    for split in ("dev", "test"):
        results, manifests = load_results(args.runs, split)
        ids = {key[0] for key in results[SEEDS[0]]}
        if split == "dev":
            dev = (ids, manifests)
        else:
            assert ids.isdisjoint(dev[0])
            for seed in SEEDS:
                assert manifests[seed]["weights_sha256"] == dev[1][seed]["weights_sha256"]
        report[split] = {group: summarize(results, manifests, group) for group in GROUPS}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(SEEDS)} seeds, 2 splits and {len(GROUPS)} matched degradation groups.")


if __name__ == "__main__":
    main()

