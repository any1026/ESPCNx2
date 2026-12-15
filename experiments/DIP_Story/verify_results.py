"""Read-only audit: python -B verify_results.py (Python 3.9+, NumPy).

Checks archived figures without importing training code or loading checkpoints.
Place optional EdgeStudy_1213 alongside DIP_Story or inside it. Byte fingerprints
are of the recovered snapshot, including original line endings. They detect
changes since recovery and do not independently establish experiment provenance.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OLD = ROOT / "EdgeStudy_1213"
if not OLD.is_dir():
    OLD = ROOT.parent / "EdgeStudy_1213"
IDS = tuple(f"{i:04}" for i in range(821, 901))
MODES = ("nocue", "coupled", "single")
SEEDS = (100, 101, 102)
Q25, Q80 = "mixed_q25", "mixed_q80"
PREVIOUS = {"team", "one", "blend"}
PRIMARY = PREVIOUS.union(MODES)
EXTRA = {"mean_only", "detail_only", "uniform", "no_mean_old", "mean_only_old"}
REPEATS = {f"{m}_{s}" for s in SEEDS[1:] for m in MODES}
GROUPS = {Q25: PRIMARY | EXTRA | REPEATS, Q80: PRIMARY, "clean": PRIMARY}
METRICS = ("psnr", "ssim", "edge64", "weak_rate", "mean_mse", "detail_mse", "location")
STATS = ("avg", "delta", "lo", "hi", "better", "worse")
SNAPSHOT = {
    "settings.json": "32e6182c841af3e61198f13fd1de7eb270db37840c917810b01b0c427cba6d24",
    "results/protocol.json": "b37c1a87963aeb46febf844ffacd339b7ffcde2791da9ac9bf82ae7f39d23dce",
    "results/per_image.csv": "a05093451dd6675c015e7cab438268d52fc661bea24bdc3bf5fc405b7452c7df",
    "results/paired.csv": "6d61032815b3b1be99e1a7f0aa4a160cf89a235a7565833174fb08c6cef8cf31",
    "tripod.json": "3c5cd3315c8bfe8b53c3d170c46d3adbf0e75956f459c7219306351639fb27ea",
    "train.log": "10d0b53e520e470e385930ce87051d40c69cc3110af04b0da61716650ac12e20",
    "sample.py": "a18c8f8b0e2672b555e762a509e03a04c0b7057774144830e61ffab2a25c3316",
    "results/camera.csv": "9187bef73bdce4be6b1d1a580d98ebb1de771c261cde408b3caab4f67ebdbbae",
}


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"SHA256 mismatch: {path}")


def audit_files():
    for name, digest in SNAPSHOT.items():
        fingerprint(ROOT / name, digest)
    cfg = read(ROOT / "settings.json")
    check(tuple(cfg["seeds"]) == SEEDS and tuple(cfg["modes"]) == MODES, "runs")
    check(cfg["steps"] == 2250 and cfg["parameters"] == dict(nocue=4737, coupled=4737, single=4695), "settings")
    fingerprint(ROOT / "couple.py", cfg["source"])
    log = (ROOT / "train.log").read_text(encoding="utf-8").splitlines()[3:]
    expected = [[str(s), m, str(step)] for s in SEEDS for m in MODES for step in (750, 1500, 2250)]
    check([line.split()[:3] for line in log] == expected, "train.log milestones")
    lock = read(RESULTS / "protocol.json")["frozen_sha256"]
    files = [ROOT / "assess.py", ROOT / "couple.py"]
    files += [OLD / name for name in ("strong.py", "judge.py", "dataset.py", "contour_check.py", "strong/runs/100/blend.pt")]
    files += [ROOT / "weights" / str(s) / (m + ".pt") for s in SEEDS for m in MODES]
    check(len(files) == len(lock), "protocol length")
    skipped = 0
    for path, digest in zip(files, lock):
        if OLD in path.parents and not path.exists():
            skipped += 1
            continue
        fingerprint(path, digest)
    print(f"OK protocol SHA256: {len(files)-skipped}/{len(files)} (external files skipped: {skipped}); 9 weights, 27 log milestones")
    old_lock = OLD / "strong/protocol.json"
    if old_lock.exists():
        fingerprint(old_lock, "297e6121098c7fbe199b9d2643abead5885334318be402e9aeea3f0788fb4d47")
        hashes = read(old_lock)["hashes"]
        found = 0
        for name, digest in hashes.items():
            if (OLD / name).is_file():
                fingerprint(OLD / name, digest)
                found += 1
        print(f"OK optional EdgeStudy_1213 SHA256: {found}/{len(hashes)}")
    else:
        print("SKIP EdgeStudy_1213/strong/protocol.json")


def audit_rows():
    paths = sorted((RESULTS / "records").glob("*.json"))
    check([p.stem for p in paths] == list(IDS), "expected exactly 0821..0900.json")
    digest = hashlib.sha256()
    data = {}
    for path in paths:
        raw = path.read_bytes()
        digest.update(raw)
        for row in json.loads(raw):
            im, g, m = key = row["image"], row["group"], row["method"]
            check(path.stem == im and m in GROUPS[g] and key not in data, key)
            has_location = g == Q25 and m in PRIMARY | {"mean_only"}
            check((row["location"] is not None) == has_location, (key, "location"))
            mse = row["mean_mse"] + row["detail_mse"]
            check(abs(row["psnr"] + 10 * math.log10(mse / 255**2)) < 4e-5, (key, "MSE split"))
            data[key] = row
    check(len(data) == len(IDS) * sum(map(len, GROUPS.values())), "missing image/group/method")
    for im in IDS:
        for m in PRIMARY:
            for k in METRICS:
                check(data[im, "clean", m][k] == data[im, "clean", "team"][k], (im, m, k, "clean"))
    seen = set()
    for row in rows(RESULTS / "per_image.csv"):
        key = row["image"], row["group"], row["method"]
        check(key not in seen and set(row) == set(data[key]), key)
        seen.add(key)
        for k in METRICS + ("n64",):
            check((float(row[k]) if row[k] else None) == data[key][k], (key, k))
    check(seen == data.keys(), "per_image.csv coverage")
    check(digest.hexdigest() == "75590b3b8ca7f0e6aca0e1e343c56f090a8b7558a73a298f0de8d122add554d5", "records SHA256")
    print(f"OK 80 records, {len(data)} per-image rows, 2x2 MSE split, clean equality")
    return data


def audit_old(data):
    for name in ("strong", "contours"):
        path = OLD / name / "per_image.csv"
        if not path.exists():
            print(f"SKIP {path}")
            continue
        seen = set()
        for row in rows(path):
            if row["method"] not in PREVIOUS:
                continue
            key = row["image"], row.get("group", Q25), row["method"]
            check(key not in seen, (path, key))
            seen.add(key)
            if name == "strong":
                for k in ("psnr", "ssim", "edge64", "weak_rate", "n64"):
                    check(float(row[k]) == data[key][k], (path, key, k))
            else:
                check(float(row["mae"]) == data[key]["location"], (path, key, "location"))
        check(len(seen) == len(IDS) * len(PREVIOUS) * (len(GROUPS) if name == "strong" else 1), path)
        print(f"OK original {name} B/C/D (seed 100), {len(seen)} matched rows")


def audit_paired(data):
    expected = {(g, m, "team") for g, methods in GROUPS.items() for m in methods}
    expected |= {(g, "coupled", r) for g in GROUPS for r in ("blend", "one", "single", "nocue")}
    expected |= {(Q25, "blend", "mean_only_old"), (Q25, "coupled", "mean_only"), (Q25, "coupled", "uniform")}
    expected |= {(Q25, f"coupled_{s}", f"{r}_{s}") for s in SEEDS[1:] for r in ("single", "nocue")}
    # Same image indices for all contrasts. Seeds remain separate; n=80, never 240.
    draws = np.random.default_rng(110).integers(len(IDS), size=(10000, len(IDS)))
    checked = 0
    print("PSNR: group method reference | mean delta [95% CI] wins/losses (ties excluded)")
    for row in rows(RESULTS / "paired.csv"):
        g, m, r = key = row["group"], row["method"], row["ref"]
        expected.remove(key)
        for k in METRICS:
            fields = [row[f"{k}_{suffix}"] for suffix in STATS]
            xy = [(data[i, g, m][k], data[i, g, r][k]) for i in IDS]
            if any(None in pair for pair in xy):
                check(not any(fields), (key, k, "unexpected values"))
                continue
            x, y = np.array(xy, dtype=float).T
            d = x - y
            improved = d if k in ("psnr", "ssim") else -d
            wins, losses = int(sum(improved > 0)), int(sum(improved < 0))
            lo, hi = np.quantile(d[draws].mean(axis=1), (0.025, 0.975))
            calculated = (x.mean(), d.mean(), lo, hi, wins, losses)
            check(np.allclose(calculated, list(map(float, fields)), atol=1e-10, rtol=0), (key, k, calculated))
            if k == "psnr" and m.startswith("coupled"):
                print(f"{g:10} {m:12} {r:12} | {x.mean():.6f} {d.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] {wins}/{losses}")
        checked += 1
    check(not expected, f"missing comparisons {expected}")
    print(f"OK {checked} paired comparisons, {len(METRICS)} metrics incl. unavailable cells, 10000 bootstrap draws")


def audit_tripod():
    record = read(ROOT / "tripod.json")
    check(record["location_hr"] == [280, 350], "tripod ROI")
    b, base, first, second, blend, truth = [np.array(record[k]) for k in ("B", "base", "first", "second", "blend", "truth")]
    w = np.array(record["weights"])
    check(np.ptp(base - b) < 0.0002, "common offset")
    check(max(abs((p - base).sum()) for p in (first, second)) < 0.0005, "zero-sum candidates")
    check(np.all(w >= 0) and abs(w.sum() - 1) < 1e-6, "weights")
    check(np.allclose(w @ np.stack([base, first, second]), blend, atol=0.0002, rtol=0), "blend")
    pixels = np.rint(np.clip([base, first, second, blend, truth], 0, 255)).astype(int)
    contrast = pixels @ np.array([1, -1, 1, -1]) / 2
    check(contrast.tolist() == [5.5, 13, -2, 5.5, -24.5], "tripod signed contrast")
    check(np.array_equal(pixels[0], pixels[3]), "tripod quantized base vs blend")
    camera = RESULTS / "camera"
    if camera.is_dir():
        paths = sorted(camera.glob("*.png"))
        check({p.stem for p in paths} == GROUPS[Q25], "camera PNG coverage")
        digest = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
        check(digest == "73464004ac05552095be858926b99f13d3fdd36c02169e2a47e2b629222d9d37", "camera PNG SHA256")
        print("OK 17 camera PNG fingerprints")
    print("OK tripod (280,350) 8-bit left minus right [base, first, second, blend, truth]:", contrast.tolist())


if __name__ == "__main__":
    audit_files()
    measurements = audit_rows()
    audit_old(measurements)
    audit_paired(measurements)
    audit_tripod()
    print("PASS archived outputs only. No training, inference or independent blind test.")

