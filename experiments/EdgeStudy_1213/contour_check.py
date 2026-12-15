"""Exploratory reference-anchored isolated step location, with frozen models."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import pixel_shuffle

import strong
from dataset import TEST, manifest, whole
from models import pixel_confidence, sha

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'contours'
METHODS = ('team', 'one', 'blend')
PROTOCOL = {
    'scope': 'Previously used DIV2K IDs 0821-0900, full mixed_q25, frozen B3C and seed 100 heads. No training.',
    'sample': 'Use HR Y only, rounded 8 bit after border 2. Every horizontal and vertical 12-pixel profile. Center jump >=32, strictly largest in profile. Range of each outer triple <=12, absolute difference of their means >=64. Total variation <=1.35 times that contrast.',
    'target': 'Use mean of two reference plateau levels as fixed threshold, orient to increasing. Exactly one threshold crossing (< to >=) between samples 5 and 6. Linear interpolation on both images.',
    'prediction': 'Score the identical 12 positions. Exactly one crossing, correct polarity, absolute error <=3 HR pixels. All other cases get a 4-HR-pixel penalty and count as failures.',
    'aggregation': 'Pool directions per image, retain failures. Images without sites have missing values. Equal image weights; paired 95% percentile bootstrap, 10000 resamples, seed 110; lower is better.',
    'limits': 'Axis-aligned position of a fixed luminance threshold on isolated sharp steps only. Sensitive to brightness and contrast. Excludes ambiguous textures and thin lines. Nearby profiles may overlap. No inference about all contours or untested images.',
}


def crossing(a):
    hi = a >= 0
    flip = hi[:, :-1] != hi[:, 1:]
    index = flip.int().argmax(1)
    i = torch.arange(len(a), device=a.device)
    x0, x1 = a[i, index], a[i, index + 1]
    valid = (flip.sum(1) == 1) & (x0 < 0) & (x1 >= 0)
    pos = index - x0 / (x1 - x0).clamp_min(1)
    return valid, pos, index


def collect(truth, outputs):
    totals = truth.new_zeros((len(outputs), 4), dtype=torch.float64)
    for axis in (0, 1):
        ref = truth.transpose(axis, 1)
        row, j = torch.where((ref[:, 6:-5] - ref[:, 5:-6]).abs() >= 32)
        col = j[:, None] + torch.arange(12, device=ref.device)
        prof = ref[row[:, None], col]
        l, r = prof[:, :3], prof[:, -3:]
        gap = r.mean(1) - l.mean(1)
        mid = (r.mean(1) + l.mean(1)) * .5
        step = prof.diff(dim=1).abs()
        mask = (gap.abs() >= 64) & (step.sum(1) <= 1.35 * gap.abs())
        mask &= (l.amax(1) - l.amin(1) <= 12) & (r.amax(1) - r.amin(1) <= 12)
        mask &= (step[:, :5].amax(1) < step[:, 5]) & (step[:, 6:].amax(1) < step[:, 5])
        sign = gap.sign()
        valid, pos, where = crossing((prof - mid[:, None]) * sign[:, None])
        mask &= valid & (where == 5)
        row, col, mid, sign, pos = row[mask], col[mask], mid[mask], sign[mask], pos[mask]
        if not len(row):
            continue
        for i, out in enumerate(outputs):
            q = out.transpose(axis, 1)[row[:, None], col]
            ok, location, _ = crossing((q - mid[:, None]) * sign[:, None])
            err = (location - pos).abs()
            ok &= err <= 3
            totals[i, 0] += len(row)
            totals[i, 1] += (~ok).sum()
            totals[i, 2] += torch.where(ok, err, 4.).sum(dtype=torch.float64)
            totals[i, 3] += torch.where(ok, err, 0.).sum(dtype=torch.float64)
    return totals.tolist()


def summaries(rows):
    a = {(r['image'], r['method']): r for r in rows}
    ids = sorted(im for im, m in a if m == 'team' and a[im, m]['sites'])
    out = []
    for method, ref in [('team', 'team'), ('one', 'team'), ('blend', 'team'), ('blend', 'one')]:
        d = dict(method=method, reference=ref, images=len(ids), sites=sum(a[im, method]['sites'] for im in ids),
                 failures=sum(a[im, method]['failures'] for im in ids))
        for k in ('mae', 'failure_rate'):
            vals = np.array([a[im, method][k] for im in ids])
            delta = vals - np.array([a[im, ref][k] for im in ids])
            draws = np.random.default_rng(110).choice(delta, (10000, len(ids))).mean(1)
            lo, hi = np.quantile(draws, (.025, .975))
            d.update({k:vals.mean(), k+'_delta':delta.mean(), k+'_lo':lo, k+'_hi':hi,
                      k+'_wins':int((delta < 0).sum()), k+'_losses':int((delta > 0).sum()),
                      k+'_ties':int((delta == 0).sum())})
        out.append(d)
    return out


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    device = strong.blend.device
    ids = {r['image']: r['source_sha256'] for r in manifest('test')['records']}
    assets = ('strong/runs/100/blend.pt', 'strong/assets/B3.pt', 'strong/assets/B3_front.pt',
              'strong.py', 'dataset.py', 'models.py', 'blend.py', 'contour_check.py')
    cfg = dict(**PROTOCOL, sources=ids, device=device, hashes={p:sha(ROOT / p) for p in assets})
    signature = json.dumps(cfg, sort_keys=True, indent=2)
    lock = OUT / 'protocol.json'
    if lock.exists():
        if lock.read_text(encoding='utf-8') != signature:
            raise ValueError('Changed protocol or models')
    else:
        lock.write_text(signature, encoding='utf-8')
    model, net = strong.Team().to(device), strong.load(100, device)
    rows = []
    start = time.monotonic()
    for i in range(821, 901):
        label = f'{i:04d}'
        path = TEST / (label + '.png')
        if sha(path) != ids[i]:
            raise ValueError(path)
        with Image.open(path) as im:
            hr, views = whole(im, label)
        x = views['mixed_q25'].to(device)
        c = pixel_confidence(x)
        z, b = model.feature(x, c)
        def y8(v):
            return v[0, 0, 2:-2, 2:-2].clamp(0, 1).mul(255).round()
        preds = [y8(pixel_shuffle(strong.compute(z, b, c, net, m), 2)) for m in METHODS]
        stats = collect(y8(hr.to(device)), preds)
        for m, (n, failed, error, located) in zip(METHODS, stats, strict=True):
            rows.append(dict(image=label, method=m, sites=int(n), failures=int(failed),
                             failure_rate=failed/n if n else None, mae=error/n if n else None,
                             matched_only_mae=located/(n-failed) if n > failed else None))
        del z, b, preds
        if i % 20 == 0:
            print(label, round(time.monotonic() - start, 2), flush=True)
    strong.table(OUT/'per_image.csv', rows)
    summary = summaries(rows)
    strong.table(OUT/'summary.csv', summary)
    for row in summary:
        print(row, flush=True)


if __name__ == '__main__':
    main()
