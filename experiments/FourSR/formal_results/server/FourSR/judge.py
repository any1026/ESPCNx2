"""DIV2K whole-image Y evaluation for aligned, phase-zero JPEG blocks.

The reconstruction archive defines PSNR, Edge64 and paired intervals.
SSIM follows the project's Gaussian-window protocol in train_condition.py.
The weak-edge false-alarm fraction follows engineering/audit/natural.py.
"""
from functools import lru_cache
import math

import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=8)
def _gaussian(device, dtype):
    x = torch.arange(-5, 6, dtype=torch.float64, device=device)
    w = torch.exp(-x.square() / (2 * 1.5**2))
    return (w / w.sum()).to(dtype=dtype).reshape(1, 1, 1, 11)


def _ssim(x, y):
    # Each stripe owns distinct valid window starts and reads ten more rows.
    # The separable Gaussian and stripes avoid materializing all 11x11 patches.
    dtype = torch.float32 if x.is_cuda else torch.float64
    w = _gaussian(x.device, dtype)
    height, width = x.shape[-2:]
    total = x.new_zeros((), dtype=torch.float64)
    # Work with centered midpoint m=(x+y)/2-.5 and difference d=x-y.
    # var(x)+var(y)=2 var(m)+var(d)/2. Computing 1-var(d)/(...) avoids
    # subtracting three nearly equal second moments for flat, similar images.
    for start in range(0, height - 10, 1024):
        a = x[..., start:start + 1034, :].to(dtype)
        b = y[..., start:start + 1034, :].to(dtype)
        m, d = (a + b - 1) * .5, a - b
        moments = torch.cat((m, d, m.square(), d.square()))
        smooth = F.conv2d(F.conv2d(moments, w), w.transpose(-1, -2))
        u, v, mm, dd = smooth.chunk(4)
        v2 = v.square()
        vm, vd = (mm - u.square()).clamp_min_(0), (dd - v2).clamp_min_(0)
        light = 1 - v2 / (2 * (u + .5).square() + .5 * v2 + .01**2)
        texture = 1 - vd / (2 * vm + .5 * vd + .03**2)
        total += (light * texture).sum(dtype=torch.float64)
    return total / ((height - 10) * (width - 10))


@torch.inference_mode()
def score(pred, truth, *, with_ssim=True):
    """Return one image's 8-bit Y scores. Both inputs must be [1,1,H,W].

    Edge64 is a signed-jump absolute error in gray levels. weak_rate is a
    fraction (not percent). A missing edge class gives None, never zero.
    """
    if (pred.shape != truth.shape or pred.ndim != 4 or pred.shape[:2] != (1, 1)
            or min(pred.shape[-2:]) < 15 or pred.device != truth.device):
        raise ValueError("Expected aligned [1,1,H,W] tensors on one device, H,W >= 15")
    raw = pred[..., 2:-2, 2:-2].float()
    ref = truth[..., 2:-2, 2:-2].float()
    finite = torch.isfinite(raw).all() & torch.isfinite(ref).all()
    p, t = (a.clamp(0, 1).mul(255).round() for a in (raw, ref))
    x, y = p / 255, t / 255
    mse = (x - y).double().square().mean()
    psnr = -10 * mse.clamp_min(1e-12).log10()
    if with_ssim and x.is_cuda:
        # Never let surrounding AMP/TF32 settings round these small variances.
        with torch.autocast("cuda", enabled=False), torch.backends.cudnn.flags(
                enabled=True, allow_tf32=False):
            ssim = _ssim(x, y)
    else:
        ssim = _ssim(x, y) if with_ssim else psnr.new_zeros(())

    stats = x.new_zeros(4, dtype=torch.float64)
    for axis in (-2, -1):
        # After the 2-pixel crop, original sites 15 and 16 are indices 13,14.
        # Both endpoints must survive the crop, including on the far border.
        def jumps(a):
            b = a.transpose(axis, -1)
            return b[..., 14::16] - b[..., 13:-1:16]

        du, dv = jumps(t), jumps(p)
        strong, weak = du.abs() >= 64, du.abs() < 8
        stats += torch.stack(((strong * (du - dv).abs()).sum(dtype=torch.float64),
                              strong.sum(), (weak & (dv.abs() >= 16)).sum(), weak.sum()))
    valid, db, similarity, error, count, alarms, sites = torch.cat(
        (torch.stack((finite, psnr, ssim)), stats)).tolist()
    if not valid:
        raise ValueError("Non-finite luminance in the evaluated image")
    return dict(psnr=db, ssim=similarity if with_ssim else None, edge64=error / count if count else None,
                weak_rate=alarms / sites if sites else None, n64=count)


def fast_score(pred, truth):
    """Use the identical scoring path without calculating SSIM."""
    return score(pred, truth, with_ssim=False)


def paired(rows):
    """Compare each method with 'team' within each group, keyed by original ID.

    Report means over images, not pooled edge sites. Match the reconstruction
    archive's percentile bootstrap of 10,000 paired image means, seed 110.
    """
    groups = {}
    for row in rows:
        g, m, im = row["group"], row["method"], str(row["image"])
        by_id = groups.setdefault(g, {}).setdefault(m, {})
        if im in by_id:
            raise ValueError(f"Duplicate measurement for {(g, m, im)}")
        by_id[im] = row
    results = []
    for g, methods in groups.items():
        if "team" not in methods:
            raise ValueError(f"Missing team reference for {g}")
        base = methods["team"]
        ids = sorted(base)
        for m, by_id in methods.items():
            if by_id.keys() != base.keys():
                raise ValueError(f"Image ID mismatch for {(g, m)}")
            out = dict(group=g, method=m, reference="team", n=len(ids))
            for key in ("psnr", "ssim", "edge64", "weak_rate"):
                data = []
                for im in ids:
                    a, b = by_id[im][key], base[im][key]
                    if a in (None, "") or b in (None, ""):
                        if key == "psnr" or not (a in (None, "") and b in (None, "")):
                            raise ValueError(f"Missing {key} for {(g, m, im)}")
                        continue
                    a, b = float(a), float(b)
                    if not (math.isfinite(a) and math.isfinite(b)):
                        raise ValueError(f"Non-finite {key} for {(g, m, im)}")
                    data.append((a, a - b))
                if key in ("edge64", "weak_rate"):
                    out["n_" + key] = len(data)
                if not data:
                    out["mean_" + key] = out["delta_" + key] = None
                    continue
                values, delta = np.asarray(data, dtype=np.float64).T
                out["mean_" + key] = float(values.mean())
                out["delta_" + key] = float(delta.mean())
                if key == "psnr":
                    bootstrap = np.random.default_rng(110).choice(delta, (10000, len(ids))).mean(1)
                    lo, hi = np.quantile(bootstrap, (.025, .975))
                    out.update(ci_lo=float(lo), ci_hi=float(hi), wins=int((delta > 0).sum()),
                               losses=int((delta < 0).sum()), ties=int((delta == 0).sum()))
            results.append(out)
    return results
