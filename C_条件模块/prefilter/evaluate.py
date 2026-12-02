"""Evaluate five prefilters on DIV2K dev or the 100 BSDS500 validation images."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
from statistics import mean, median
import tarfile

import numpy as np
from PIL import Image, ImageFilter, __version__ as pillow_version
import torch
from torch.nn.functional import conv2d

from infer import input_info, load_model, luminance, run_method, write_json
from operators import METHODS


ROOT = Path(__file__).resolve().parent
GROUPS = ('clean', 'jpeg_q45_85', 'jpeg_q25', 'mixed_q45_85', 'mixed_q25', 'cropped_q25')
METRICS = ('psnr_y', 'ssim_y', 'seam_mae', 'strong_edge_mae')


def digest(path):
    with path.open('rb') as stream:
        from hashlib import file_digest
        return file_digest(stream, 'sha256').hexdigest()


def identities(dev_dir, archive, limit):
    if dev_dir:
        paths = [dev_dir / f'{i:04d}.png' for i in range(801, 821)][:limit]
        return [(path.stem, path.read_bytes) for path in paths]
    names = sorted(member.name for member in archive.getmembers() if member.isfile()
                   and PurePosixPath(member.name).parent.parts[-2:] == ('images', 'val')
                   and member.name.lower().endswith('.jpg'))
    if len(names) != 100 or len({PurePosixPath(name).stem for name in names}) != 100:
        raise ValueError('Expected exactly 100 unique BSDS500 validation images')
    return [(PurePosixPath(name).stem, lambda name=name: archive.extractfile(name).read()) for name in names]


def variants(hr, label, device):
    width, height = (size - size % 2 for size in hr.size)
    hr = hr.crop((0, 0, width, height)).convert('RGB')
    rng = random.Random(f'c-prefilter-100:{label}')
    sigma, quality = rng.uniform(0.4, 1.2), rng.randint(45, 85)
    clean = hr.resize((width // 2, height // 2), Image.Resampling.BICUBIC)
    blur = hr.filter(ImageFilter.GaussianBlur(sigma)).resize(clean.size, Image.Resampling.BICUBIC)
    for group in GROUPS:
        if group == 'clean':
            low, routing = input_info(clean, device)
            yield group, low, luminance(hr, device), routing, (0, 0)
            continue
        buffer = BytesIO()
        q = quality if group.endswith('45_85') else 25
        (clean if group.startswith('jpeg') else blur).save(buffer, format='JPEG', quality=q, subsampling=2)
        with Image.open(buffer) as decoded:
            if group != 'cropped_q25':
                low, routing = input_info(decoded, device)
                yield group, low, luminance(hr, device), routing, (0, 0)
            else:
                # Simulate a decoded-and-cropped image without its bitstream or crop metadata.
                low, routing = input_info(decoded.crop((3, 5, *decoded.size)), device)
                phase = (5, 3)
                # Supply oracle alignment to fixed controls only. Adaptive estimates from pixels.
                routing = replace(routing, fixed_phase=phase)
                yield group, low, luminance(hr.crop((6, 10, width, height)), device), routing, phase


def scores(sr, hr, phase, kernel):
    if sr.shape != hr.shape or min(hr.shape[-2:]) < 15 or not torch.isfinite(sr).all():
        raise ValueError('Expected finite SR and its aligned, sufficiently large HR')
    x = sr[..., 2:-2, 2:-2].clamp(0, 1).mul(255).round().div(255).double()
    y = hr[..., 2:-2, 2:-2].double()
    psnr = float((-10 * (x - y).square().mean().clamp_min(1e-12).log10()).item())
    ux, uy, xx, yy, xy = conv2d(torch.cat((x, y, x.square(), y.square(), x*y)), kernel).chunk(5)
    ssim = ((2*ux*uy + .01**2)*(2*(xy-ux*uy)+.03**2)
             / ((ux.square()+uy.square()+.01**2)*(xx-ux.square()+yy-uy.square()+.03**2))).mean().item()
    by_seam, by_edge = [], []
    for axis, origin in ((-1, phase[0]), (-2, phase[1])):
        dx, dy = x.diff(dim=axis), y.diff(dim=axis)
        error = (dx - dy).abs().transpose(axis, -1)
        edge = (dy.abs() >= 16/255).transpose(axis, -1)
        seam = (torch.arange(3, 3 + error.shape[-1], device=x.device) - 2*origin) % 16 == 0
        by_seam.append(error[..., seam].reshape(-1))
        by_edge.append(error[edge])
    seam_errors, edge_errors = torch.cat(by_seam), torch.cat(by_edge)
    return dict(psnr_y=psnr, ssim_y=ssim, seam_mae=seam_errors.mean().item() if seam_errors.numel() else None,
                strong_edge_mae=edge_errors.mean().item() if edge_errors.numel() else None)


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row['group']][row['image'], row['seed'], row['method']] = row
    comparisons = [('jump', 'base'), ('slope', 'base'), ('shifted', 'base'), ('adaptive', 'base'),
                   ('slope', 'jump'), ('slope', 'shifted'), ('adaptive', 'slope')]
    result = {}
    for group, records in groups.items():
        by_image = sorted({key[0] for key in records})
        seeds = sorted({key[1] for key in records})
        result[group] = dict(images=len(by_image))
        for left, right in comparisons:
            stats = {}
            for metric in METRICS:
                values = []
                for image in by_image:
                    pairs = [(records[image, seed, left][metric], records[image, seed, right][metric])
                             for seed in seeds]
                    if all(a is not None and b is not None for a, b in pairs):
                        values.append(mean(a-b for a, b in pairs))
                if values:
                    rng = np.random.default_rng(110)
                    draws = rng.choice(values, size=(4000, len(values))).mean(axis=1)
                    stats[metric] = dict(delta=mean(values), ci95=np.quantile(draws, (.025, .975)).tolist(),
                                         images=len(values))
            result[group][f'{left}_vs_{right}'] = stats
    return result


@torch.inference_mode()
def evaluate(args, archive):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    models = {path.parent.name: load_model(path, device) for path in args.weights}
    if len(models) != len(args.weights):
        raise ValueError('Weight parent directory names must uniquely label the seed')
    samples = identities(args.dev_dir, archive, args.limit)
    context = dict(weights={key: entry[1] for key, entry in models.items()}, methods=METHODS, groups=GROUPS,
                   files={file: digest(ROOT/file) for file in ('operators.py', 'infer.py', 'evaluate.py',
                                                               'vendor/espcn_upstream.py')},
                   dataset=digest(args.archive) if archive else {key: sha256(fn()).hexdigest() for key, fn in samples},
                   split='bsds500-val' if archive else 'div2k-dev', seed=100, device=str(device),
                   torch=str(torch.__version__), pillow=pillow_version)
    checkpoints = args.output / 'records'
    checkpoints.mkdir(parents=True, exist_ok=True)
    context_path = args.output / 'context.json'
    if context_path.exists() and json.loads(context_path.read_text(encoding='utf-8')) != json.loads(json.dumps(context)):
        raise ValueError('Code, weights, dataset or environment changed; choose a fresh output directory')
    write_json(context_path, context)
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = (-axis.square() / (2 * 1.5**2)).exp()
    axis /= axis.sum()
    kernel = torch.outer(axis, axis)[None, None]
    for model, _ in models.values():
        model(torch.zeros(1, 1, 64, 64, device=device))
    rows, scanned = [], 0
    for index, (name, read) in enumerate(samples, 1):
        result = checkpoints / f'{name}.json'
        if result.exists():
            rows.extend(json.loads(result.read_text(encoding='utf-8')))
            continue
        image_rows = []
        with Image.open(BytesIO(read())) as hr:
            for group, low, truth, route, phase in variants(hr, name, device):
                for seed, (model, _) in models.items():
                    for method in METHODS:
                        sr, elapsed = run_method(model, low, method, route)
                        image_rows.append(dict(image=name, group=group, seed=seed, method=method,
                                               ms=elapsed, phase=list(phase), estimated=list(route.adaptive_grid.phase),
                                               confidence=list(route.adaptive_grid.confidence), strength=route.strength,
                                               **scores(sr, truth, phase, kernel)))
        write_json(result, image_rows)
        rows.extend(image_rows)
        if index % 10 == 0:
            print(f'{index}/{len(samples)} images', flush=True)
        scanned += 1
        if args.stop_after is not None and scanned >= args.stop_after and index < len(samples):
            print(f'Paused after {index}/{len(samples)} images', flush=True)
            return
    if len(rows) != len(samples)*len(GROUPS)*len(METHODS)*len(models) or len({
            (row['image'], row['group'], row['seed'], row['method']) for row in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate measurements')
    temporary = args.output / 'measurements.tmp'
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output / 'measurements.csv')
    timing = {method: median(row['ms'] for row in rows if row['method'] == method) for method in METHODS}
    write_json(args.output / 'summary.json', dict(images=len(samples), rows=len(rows), context=context,
                                                 model_and_prefilter_median_ms=timing, groups=summarize(rows)))
    print(f'Complete: {len(samples)} images, {len(rows)} paired measurements', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument('--dev-dir', type=Path)
    data.add_argument('--archive', type=Path)
    parser.add_argument('--weights', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    if (args.limit is not None and (args.archive or not 1 <= args.limit <= 20)
            or args.stop_after is not None and args.stop_after < 1):
        parser.error('--limit is a positive DIV2K dev-only count up to 20; --stop-after must be positive')
    if args.archive:
        with tarfile.open(args.archive, 'r:gz') as archive:
            evaluate(args, archive)
    else:
        evaluate(args, None)


if __name__ == '__main__':
    main()
