"""Test whether a phase-aligned seam prior can use space inside a wide JPEG bin."""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from analyze import audit_design, mean_key, paired
from diagnose import save_rows
import experiment as exp


STRENGTHS = (0.25, 0.5, 1.0)
NEIGHBOR_SCALE = 6 / 255
MAX_EXCESS = 8 / 255


def horizontal_correction(image, phase):
    boundary = torch.arange(8 if phase == 0 else 4, 64, 8, device=image.device)
    before = image[..., boundary - 1] - image[..., boundary - 2]
    after = image[..., boundary + 1] - image[..., boundary]
    jump = image[..., boundary] - image[..., boundary - 1]
    excess = (jump - (before + after) / 2).clamp(-MAX_EXCESS, MAX_EXCESS)
    support = 1 / (1 + torch.maximum(before.abs(), after.abs()) / NEIGHBOR_SCALE)
    correction = excess * support / 3
    delta = torch.zeros_like(image)
    delta[..., boundary - 1] = correction
    delta[..., boundary] = -correction
    return delta


def seam_correction(image, phase):
    return horizontal_correction(image, phase) + horizontal_correction(image.transpose(-1, -2), phase).transpose(-1, -2)


@torch.inference_mode()
def run(args, split, device, models, assumed_sigma, strength):
    contexts, manifest = exp.pilot.load_cache(args.cache, split)
    operators = exp.Operators(device)
    rng = random.Random(90801)
    forward = operators.forward_blur(torch.tensor([assumed_sigma], device=device))
    inverse = operators.inverse(forward)
    rows = []
    with TemporaryDirectory() as directory:
        for start in range(0, len(contexts), 8):
            low, high, _, center, steps, _, crops, cases = exp.make_batch(
                contexts, start, min(start + 8, len(contexts)), rng, Path(directory) / 'observation.jpg', True)
            low, high, center, steps = (t.to(device) for t in (low, high, center, steps))
            offsets = torch.zeros((len(low), 2), dtype=torch.long, device=device)
            grid = torch.tensor(crops, device=device).div(2, rounding_mode='floor')
            reference = exp.crop_batch(high, crops)
            reference_inner = reference[..., 2:-2, 2:-2].mul(255).round().div(255).double()
            radius = steps[:, None, None] / 2 + exp.BIN_SLACK
            for seed, model in models.items():
                estimate = model(low[:, None], offsets)[:, 0].clamp(0, 1)
                simulated = exp.reimage(forward, estimate)
                correct_seam = seam_correction(simulated, 0)
                shifted_seam = seam_correction(simulated, 4)

                def repair(seam_update, enforce_band):
                    if enforce_band:
                        adjustment = exp.clip_residual(operators.coefficients(simulated + seam_update), center, radius)
                        seam_update = seam_update + operators.pixels(adjustment)
                    return estimate + exp.reimage(inverse, seam_update)

                outputs = {'base': estimate, 'band': repair(torch.zeros_like(simulated), True)}
                for beta in STRENGTHS if strength is None else (strength,):
                    suffix = f'_{beta:g}' if strength is None else ''
                    outputs['seam_band' + suffix] = repair(beta * correct_seam, True)
                    if strength is not None:
                        outputs['seam'] = repair(beta * correct_seam, False)
                        outputs['shifted_band'] = repair(beta * shifted_seam, True)
                scores = {}
                for name, prediction in outputs.items():
                    cropped = exp.crop_batch(prediction, crops).clamp(0, 1).mul(255).round().div(255)
                    mse = (cropped[..., 2:-2, 2:-2].double() - reference_inner).square().mean((1, 2))
                    scores[f'{name}_psnr_y'] = (-10 * mse.clamp_min(1e-12).log10()).tolist()
                    boundary, non_boundary = exp.pilot.edge_error((cropped - reference)[:, None], grid, 2)
                    scores[f'{name}_edge_on'] = boundary
                    scores[f'{name}_edge_off'] = non_boundary
                for i, (index, group, q, blur) in enumerate(cases):
                    source = manifest['records'][index]
                    row = {'seed': seed, 'image': source['image'], 'context_index': index,
                           'context_left': source['left'], 'context_top': source['top'], 'crop_x': crops[i][0],
                           'crop_y': crops[i][1], 'group': group, 'q': q, 'sigma': blur}
                    row.update({name: values[i] for name, values in scores.items()})
                    rows.append(row)
    return rows


def summarize(dev, test):
    audit_design(dev, 801, 820, exp.GROUPS)
    audit_design(test, 821, 900, exp.GROUPS)
    dev_stress = [row for row in dev if row['group'].endswith('q25')]
    dev_gains = {s: mean_key(dev_stress, f'seam_band_{s:g}_psnr_y') - mean_key(dev_stress, 'band_psnr_y')
                 for s in STRENGTHS}
    groups = {}
    for group in exp.GROUPS:
        rows = [row for row in test if row['group'] == group]
        comparisons = (('seam_band', 'base'), ('seam_band', 'band'), ('seam_band', 'shifted_band'),
                       ('band', 'base'), ('seam', 'base'))
        groups[group] = {f'{arm}_vs_{other}': {metric: paired(rows, metric, arm, other)
                                             for metric in ('psnr_y', 'edge_on', 'edge_off')}
                         for arm, other in comparisons}
    return {'dev_gains': dev_gains, 'strength': max(dev_gains, key=dev_gains.get), 'test': groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = exp.pilot.cli_device('cuda')
    models, fingerprints = exp.load_models(args.weights, device)
    previous = json.loads((args.output / 'blur_diagnostic.json').read_text(encoding='utf-8'))
    sigma = previous['fixed_sigma']
    started = perf_counter()
    dev = run(args, 'dev', device, models, sigma, None)
    dev_stress = [row for row in dev if row['group'].endswith('q25')]
    strength = max(STRENGTHS, key=lambda v: mean_key(dev_stress, f'seam_band_{v:g}_psnr_y'))
    save_rows(args.output / 'seam_dev.csv', dev)
    test = run(args, 'test', device, models, sigma, strength)
    save_rows(args.output / 'seam_test.csv', test)
    report = summarize(dev, test)
    report.update(seconds=round(perf_counter() - started, 2), fixed_sigma=sigma, weights=fingerprints,
                  code=exp.pilot.read_hash(Path(__file__)))
    exp.pilot.atomic_json(args.output / 'seam_diagnostic.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
