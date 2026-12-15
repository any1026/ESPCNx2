"""Image-paired comparisons. Usage: python summarize.py path/to/metrics.csv"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

METRICS = ("psnr", "ssim", "edge64", "weak_rate")
THREE = ("mixed", "q25", "q80")


def _load(path):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        missing = {"image", "group", "method", *METRICS} - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for r in rows:
            img, g, m = ((r[k] or "").strip() for k in ("image", "group", "method"))
            if not (img and g and m) or g == "avg3":
                raise ValueError(f"Missing key or reserved group avg3 at line {rows.line_num}")
            images = data.setdefault(g, {}).setdefault(m, {})
            if img in images:
                raise ValueError(f"Duplicate image: {g}, {m}, {img}")
            v = [float((r[k] or "").strip() or "nan") for k in METRICS]
            if np.isinf(v).any():
                raise ValueError(f"Infinite value at line {rows.line_num}")
            images[img] = v
    if not data:
        raise ValueError("No observations")
    return data


def _paired(group, methods):
    ids = sorted(next(iter(methods.values())))
    out = {}
    for name, observations in methods.items():
        if observations.keys() != set(ids):
            raise ValueError(f"Unpaired image IDs in {group}/{name}")
        out[name] = np.asarray([observations[i] for i in ids], dtype=float)
    return ids, out


@lru_cache(maxsize=4)
def _draws(n):
    return np.random.default_rng(110).choice(n, size=(10000, n))


def _interval(delta):
    n = len(delta)
    if n <= 128:
        means = delta[_draws(n)].mean(axis=1)
    else:
        # Keep the same sequence of draws without allocating a large Vimeo matrix.
        rng = np.random.default_rng(110)
        means = np.empty(10000)
        batch = max(1, 1_000_000 // n)
        for i in range(0, len(means), batch):
            count = min(batch, len(means) - i)
            means[i:i + count] = rng.choice(delta, size=(count, n)).mean(axis=1)
    return np.quantile(means, [.025, .975])


def _pairs(names, only_full):
    pairs = {("full", name) for name in names} if "full" in names else set()
    if not only_full:
        if "base" in names:
            pairs.update((name, "base") for name in names)
        pairs.update([("full", "q_only"), ("hint", "q_only"), ("base", "direct")])
    return sorted((m, r) for m, r in pairs if m != r and m in names and r in names)


def summarize(path):
    path = Path(path)
    groups = {g: _paired(g, v) for g, v in _load(path).items()}
    if all(g in groups for g in THREE):
        parts = [groups[g] for g in THREE]
        common = set.intersection(*(set(d) for _, d in parts))
        if "full" in common and len(common) > 1:
            ids = parts[0][0]
            if any(keys != ids for keys, _ in parts):
                raise ValueError("Unpaired image IDs across mixed, q25 and q80")
            # A missing metric on any tier excludes that image for this metric.
            groups["avg3"] = ids, {m: np.mean([d[m] for _, d in parts], axis=0)
                                   for m in common}
    summary, comparisons = [], []
    for group, (_, data) in groups.items():
        for m in sorted(data):
            for metric, x in zip(METRICS, data[m].T):
                x = x[np.isfinite(x)]
                if x.size:
                    summary.append((group, m, metric, x.size, x.mean()))
        for m, ref in _pairs(data, group == "avg3"):
            for metric, x, y in zip(METRICS, data[m].T, data[ref].T):
                valid = np.isfinite(x) & np.isfinite(y)
                if not valid.any():
                    continue
                x, y = x[valid], y[valid]
                delta = x - y
                lo, hi = _interval(delta)
                gain = delta if metric in ("psnr", "ssim") else -delta
                comparisons.append((group, m, ref, metric, delta.size, x.mean(), y.mean(),
                                    delta.mean(), lo, hi, (gain > 0).sum(), (gain < 0).sum(),
                                    (gain == 0).sum()))
    for name, head, records in [
        ("summary.csv", "group,method,metric,n,mean", summary),
        ("comparisons.csv", "group,method,ref,metric,n,mean,base,delta,lo,hi,better,worse,tie",
         comparisons),
    ]:
        with path.with_name(name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(head.split(","))
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(parser.parse_args().path)
