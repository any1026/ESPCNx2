"""Exploratory test of blur inference and fixed blur in JPEG-bin backprojection."""

import argparse
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from analyze import audit_design, mean_key, paired
import experiment as exp


GRID = (0., .4, .6, .8, 1., 1.2)


@torch.inference_mode()
def evaluate(args, split, device, weights, fixed=None):
    contexts, manifest = exp.pilot.load_cache(args.cache, split)
    operators = exp.Operators(device)
    rng = random.Random(90801)
    candidates = torch.tensor(GRID, device=device)
    forward_grid = operators.forward_blur(candidates)
    inverse_grid = operators.inverse(forward_grid)
    rows = []
    with TemporaryDirectory() as directory:
        for start in range(0, len(contexts), 8):
            low, high, pre, center, step, sigmas, crops, cases = exp.make_batch(
                contexts, start, min(start + 8, len(contexts)), rng, Path(directory) / 'observation.jpg', split == 'test')
            low, high, center, step, sigmas = (x.to(device) for x in (low, high, center, step, sigmas))
            radius = step[:, None, None] / 2 + exp.BIN_SLACK
            radius_grid = radius[None, ...]
            offsets = torch.zeros((len(low), 2), dtype=torch.long, device=device)
            reference = exp.crop_batch(high, crops)[..., 2:-2, 2:-2].mul(255).round().div(255).double()
            true_forward = operators.forward_blur(sigmas)
            true_inverse = operators.inverse(true_forward)
            for seed, model in weights.items():
                estimate = model(low[:, None], offsets)[:, 0].clamp(0, 1)
                degraded = exp.reimage(forward_grid[:, None], estimate[None])
                coefficients = operators.coefficients(degraded)
                grid_error = exp.clip_residual(coefficients, center, radius_grid)
                scaled = grid_error / radius_grid * ~operators.dc
                mismatch = scaled[:, :, 1:-1, 1:-1].square().mean(dim=(2, 3, 4, 5))
                winner = mismatch.argmin(dim=0)
                # pixels flattens leading dimensions, then reshape the projection inputs back.
                error_lr = operators.pixels(grid_error).reshape(len(GRID), len(low), 64, 64)
                projected_grid = estimate[None] + exp.reimage(inverse_grid[:, None], error_lr)
                true_coeff = operators.coefficients(exp.reimage(true_forward, estimate))
                true_error = exp.clip_residual(true_coeff, center, radius)
                oracle = estimate + exp.update(operators, true_inverse, true_error)
                outputs = {'base': estimate, 'inferred': projected_grid[winner, torch.arange(len(low), device=device)],
                           'true_sigma': oracle}
                if fixed is None:
                    outputs.update({f'fixed_{s:g}': v for s, v in zip(GRID, projected_grid, strict=True)})
                else:
                    outputs['fixed'] = projected_grid[GRID.index(fixed)]
                scores = {}
                for name, prediction in outputs.items():
                    image = exp.crop_batch(prediction, crops)[..., 2:-2, 2:-2].clamp(0, 1).mul(255).round().div(255).double()
                    mse = (reference - image).square().mean((1, 2))
                    scores[name + '_psnr_y'] = (-10 * mse.clamp_min(1e-12).log10()).tolist()
                inferred = candidates[winner].tolist()
                for i, (index, group, q, blur) in enumerate(cases):
                    source = manifest['records'][index]
                    row = {'seed': seed, 'image': source['image'], 'context_index': index,
                           'context_left': source['left'], 'context_top': source['top'], 'crop_x': crops[i][0],
                           'crop_y': crops[i][1], 'group': group, 'q': q, 'sigma': blur, 'sigma_inferred': inferred[i]}
                    row.update({name: values[i] for name, values in scores.items()})
                    rows.append(row)
    return rows


def save_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(dev, test):
    audit_design(dev, 801, 820, exp.GROUPS[:2])
    audit_design(test, 821, 900, exp.GROUPS)
    fixed_gains = {s: mean_key(dev, f'fixed_{s:g}_psnr_y') - mean_key(dev, 'base_psnr_y') for s in GRID}
    conditions = {}
    for group in exp.GROUPS:
        rows = [r for r in test if r['group'] == group]
        conditions[group] = {arm: paired(rows, 'psnr_y', arm) for arm in ('fixed', 'inferred', 'true_sigma')}
        conditions[group]['sigma_mae'] = float(np.mean([abs(r['sigma'] - r['sigma_inferred']) for r in rows]))
        conditions[group]['sigma_histogram'] = {str(s): sum(abs(r['sigma_inferred'] - s) < 1e-5 for r in rows) for s in GRID}
        conditions[group]['fixed_vs_inferred'] = paired(rows, 'psnr_y', 'fixed', 'inferred')
    return {'fixed_dev_gains': fixed_gains, 'fixed_sigma': max(fixed_gains, key=fixed_gains.get), 'test': conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = exp.pilot.cli_device('cuda')
    models, weights = exp.load_models(args.weights, device)
    args.output.mkdir(exist_ok=True)
    started = perf_counter()
    dev = evaluate(args, 'dev', device, models)
    fixed = max(GRID, key=lambda s: mean_key(dev, f'fixed_{s:g}_psnr_y'))
    save_rows(args.output / 'blur_dev.csv', dev)
    test = evaluate(args, 'test', device, models, fixed)
    save_rows(args.output / 'blur_test.csv', test)
    report = summarize(dev, test)
    report.update(weights=weights, seconds=round(perf_counter() - started, 2), code=exp.pilot.read_hash(Path(__file__)))
    exp.pilot.atomic_json(args.output / 'blur_diagnostic.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
