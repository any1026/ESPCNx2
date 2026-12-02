"""Frozen-parameter confirmation on the 200 original BSDS500 test photographs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from analyze import audit_design, mean_key, paired
from diagnose import save_rows
import experiment as exp
from seam import MAX_EXCESS, NEIGHBOR_SCALE, seam_correction


GROUPS = exp.GROUPS
PLAIN_STRENGTHS = (.25, .5, 1.)


def load_bsds(archive):
    contexts, records = [], []
    rng = random.Random(8121)
    with tarfile.open(archive, 'r:gz') as tar:
        members = [m for m in tar.getmembers() if m.isfile() and '/images/test/' in m.name and m.name.endswith('.jpg')]
        for index, member in enumerate(sorted(members, key=lambda m: m.name), start=1):
            raw = tar.extractfile(member).read()
            fingerprint = sha256(raw).hexdigest()
            with Image.open(BytesIO(raw)) as image:
                width, height = image.size
                positions = rng.sample(range((width - 128 + 1) * (height - 128 + 1)), 4)
                for position in positions:
                    top, left = divmod(position, width - 128 + 1)
                    contexts.append(np.array(image.crop((left, top, left + 128, top + 128)).convert('RGB')))
                    records.append({'image': index, 'file': PurePosixPath(member.name).name, 'left': left, 'top': top,
                                    'source_sha256': fingerprint})
    if len(contexts) != 800 or len({r['source_sha256'] for r in records}) != 200:
        raise ValueError('Expected 200 distinct BSDS500 test images')
    return contexts, records


def plain_smoothing(image):
    def rows(value):
        boundary = torch.arange(8, 64, 8, device=value.device)
        side = torch.maximum((value[..., boundary - 1] - value[..., boundary - 2]).abs(),
                             (value[..., boundary + 1] - value[..., boundary]).abs())
        change = (value[..., boundary] - value[..., boundary - 1]).clamp(-MAX_EXCESS, MAX_EXCESS)
        change = change / (3 * (1 + side / NEIGHBOR_SCALE))
        delta = torch.zeros_like(value)
        delta[..., boundary - 1] = change
        delta[..., boundary] = -change
        return delta

    return rows(image) + rows(image.transpose(-1, -2)).transpose(-1, -2)


@torch.inference_mode()
def evaluate(data, models, device, sigma, beta, plain_strength):
    contexts, records = data
    operators = exp.Operators(device)
    rng = random.Random(90801)
    forward = operators.forward_blur(torch.tensor([sigma], device=device))
    inverse = operators.inverse(forward)
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = torch.exp(-axis.square() / (2 * 1.5**2))
    axis /= axis.sum()
    kernel = (axis[:, None] * axis[None, :])[None, None]
    rows = []
    with TemporaryDirectory() as directory:
        for start in range(0, len(contexts), 8):
            low, high, _, center, steps, _, crops, cases = exp.make_batch(
                contexts, start, min(start + 8, len(contexts)), rng, Path(directory) / 'observed.jpg', True)
            low, high, center, steps = (x.to(device) for x in (low, high, center, steps))
            radius = steps[:, None, None] / 2 + exp.BIN_SLACK
            reference = exp.crop_batch(high, crops)[:, None]
            offsets = torch.zeros((len(low), 2), dtype=torch.long, device=device)
            grid = torch.tensor(crops, device=device).div(2, rounding_mode='floor')
            for seed, model in models.items():
                estimate = model(low[:, None], offsets)[:, 0].clamp(0, 1)
                simulated = exp.reimage(forward, estimate)

                def replay(delta, use_band):
                    if use_band:
                        correction = exp.clip_residual(operators.coefficients(simulated + delta), center, radius)
                        delta = delta + operators.pixels(correction)
                    return estimate + exp.reimage(inverse, delta)

                plain = plain_smoothing(simulated)
                predictions = {'base': estimate}
                if plain_strength is None:
                    predictions.update({f'plain_{alpha:g}': replay(alpha * plain, True) for alpha in PLAIN_STRENGTHS})
                else:
                    seam = beta * seam_correction(simulated, 0)
                    shifted = beta * seam_correction(simulated, 4)
                    front = (low + beta * seam_correction(low, 0)).clamp(0, 1)
                    predictions.update(band=replay(torch.zeros_like(simulated), True), seam=replay(seam, False),
                                       seam_band=replay(seam, True), shifted_band=replay(shifted, True),
                                       plain_band=replay(plain_strength * plain, True), prefilter=model(front[:, None], offsets)[:, 0])
                scores = {}
                for name, prediction in predictions.items():
                    cropped = exp.crop_batch(prediction, crops)[:, None].clamp(0, 1)
                    psnr, ssim = exp.pilot.image_scores(cropped, reference, kernel)
                    on, off = exp.pilot.edge_error(cropped.mul(255).round().div(255) - reference, grid, 2)
                    scores.update({f'{name}_psnr_y': [min(exp.PERFECT_PSNR, s) for s in psnr], f'{name}_ssim_y': ssim,
                                   f'{name}_edge_on': on, f'{name}_edge_off': off})
                for i, (index, group, q, blur) in enumerate(cases):
                    records_i = records[index]
                    row = {'seed': seed, 'image': records_i['image'], 'context_index': index,
                           'context_left': records_i['left'], 'context_top': records_i['top'],
                           'crop_x': crops[i][0], 'crop_y': crops[i][1], 'group': group, 'q': q, 'sigma': blur}
                    row.update({name: values[i] for name, values in scores.items()})
                    rows.append(row)
    return rows


def summarize(rows):
    audit_design(rows, 1, 200, GROUPS)
    comparisons = (('band', 'base'), ('seam', 'base'), ('seam_band', 'base'), ('shifted_band', 'base'),
                   ('plain_band', 'base'), ('prefilter', 'base'), ('seam_band', 'band'), ('seam_band', 'seam'),
                   ('seam_band', 'shifted_band'), ('seam_band', 'plain_band'), ('seam_band', 'prefilter'))
    conditions = {}
    for group in GROUPS:
        relevant = [r for r in rows if r['group'] == group]
        result = {f'{arm}_vs_{control}': {m: paired(relevant, m, arm, control) for m in ('psnr_y', 'ssim_y', 'edge_on', 'edge_off')}
                  for arm, control in comparisons}
        result['base'] = {key: mean_key(relevant, f'base_{key}') for key in ('psnr_y', 'ssim_y', 'edge_on', 'edge_off')}
        result['seam_band_vs_base_per_seed'] = {str(seed): paired([r for r in relevant if r['seed'] == seed], 'psnr_y', 'seam_band')
                                              for seed in exp.SEEDS}
        conditions[group] = result
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = exp.pilot.cli_device('cuda')
    models, weights = exp.load_models(args.weights, device)
    frozen = json.loads((args.output / 'seam_diagnostic.json').read_text(encoding='utf-8'))
    sigma, beta = frozen['fixed_sigma'], frozen['strength']
    started = perf_counter()
    dev_contexts, dev_meta = exp.pilot.load_cache(args.cache, 'dev')
    dev = evaluate((dev_contexts, dev_meta['records']), models, device, sigma, beta, None)
    dev_stress = [row for row in dev if row['group'].endswith('q25')]
    plain_gains = {s: mean_key(dev_stress, f'plain_{s:g}_psnr_y') - mean_key(dev_stress, 'base_psnr_y') for s in PLAIN_STRENGTHS}
    plain = max(plain_gains, key=plain_gains.get)
    save_rows(args.output / 'bsds_plain_dev.csv', dev)
    test = load_bsds(args.archive)
    rows = evaluate(test, models, device, sigma, beta, plain)
    save_rows(args.output / 'bsds_test.csv', rows)
    exp.pilot.atomic_json(args.output / 'bsds_manifest.json', test[1])
    output = {'rows': len(rows), 'sources': 200, 'crops_per_source': 4, 'fixed_sigma': sigma, 'seam_strength': beta,
              'plain_strength': plain, 'plain_dev_gains': plain_gains, 'test': summarize(rows),
              'archive_sha256': exp.pilot.read_hash(args.archive), 'weights': weights,
              'code': exp.pilot.read_hash(Path(__file__)), 'seconds': round(perf_counter() - started, 2)}
    exp.pilot.atomic_json(args.output / 'bsds_summary.json', output)
    print(json.dumps({k: v for k, v in output.items() if k != 'test'}), flush=True)


if __name__ == '__main__':
    main()
