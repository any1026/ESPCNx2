"""Evaluate a JPEG quantization-bin consistency step on frozen ESPCN ×2."""

import argparse
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import jpeglib
import numpy as np
from PIL import Image, ImageFilter, __version__ as pillow_version
import torch
from torch.nn import functional as F


REFERENCE = Path(__file__).resolve().parent / 'reference'
if not REFERENCE.is_dir():
    REFERENCE = Path(__file__).resolve().parent.parent / 'espcn_server_20261201' / 'src'
sys.path.insert(0, str(REFERENCE))
import pilot


SEEDS = (100, 101, 102)
GROUPS = ('jpeg', 'mixed', 'jpeg_q25', 'mixed_q25')
STEPS = (0.25, 0.5, 1.0)
RIDGE = 0.02
BIN_SLACK = 0.5  # absolute, in JPEG's 8-bit DCT units
PERFECT_PSNR = 120.0


def extended_box(sigma, device):
    variance = sigma.square() / 3
    integer = ((torch.sqrt(1 + 12 * variance) - 1) / 2).floor()
    fraction = (2 * integer + 1) * (integer * (integer + 1) - 3 * variance)
    fraction = fraction / (6 * (variance - (integer + 1).square()))
    radius = (integer + fraction).view(-1, 1, 1)
    offsets = torch.arange(-2, 3, device=device)
    index = torch.arange(128, device=device)[:, None] + offsets
    weights = (radius + 1 - offsets.abs()).clamp(0, 1)
    weights = weights.expand(-1, 128, -1)
    matrix = torch.zeros((len(sigma), 128, 128), device=device)
    matrix.scatter_add_(2, index.clamp(0, 127).expand(len(sigma), -1, -1), weights)
    return matrix / matrix.sum(-1, keepdim=True)


class Operators:
    def __init__(self, device):
        axis = torch.arange(8, device=device, dtype=torch.float64)
        cosine = torch.cos(math.pi / 8 * axis[:, None] * (axis[None, :] + 0.5)) / 2
        cosine[0] /= math.sqrt(2)
        self.dct = cosine.float()
        torch.testing.assert_close(self.dct @ self.dct.T, torch.eye(8, device=device))
        self.dc = axis[:, None] + axis[None, :] == 0
        self.low_frequency = axis[:, None] + axis[None, :] <= 2
        eye = torch.eye(128, device=device)
        self.bicubic = F.interpolate(eye[:, None, None, :], size=(1, 64), mode='bicubic',
                                    align_corners=False, antialias=True)[:, 0, 0, :].T.contiguous()
        self.ridge = RIDGE * torch.eye(64, device=device)
        self.device = device

    def forward_blur(self, sigma):
        box = extended_box(sigma, self.device)
        return self.bicubic @ box @ box @ box

    def inverse(self, matrix):
        transpose = matrix.transpose(-1, -2)
        return torch.linalg.solve(matrix @ transpose + self.ridge, matrix).transpose(-1, -2)

    def coefficients(self, spatial, level_shift=128):
        blocks = spatial.unfold(-2, 8, 8).unfold(-2, 8, 8)
        return self.dct @ (blocks * 255 - level_shift) @ self.dct.T

    def pixels(self, coefficients):
        blocks = self.dct.T @ coefficients @ self.dct
        return blocks.transpose(-3, -2).reshape(-1, 64, 64) / 255


def encode(image, quality, path):
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=quality, subsampling=pilot.RECIPE['subsampling'])
    payload = buffer.getvalue()
    path.write_bytes(payload)
    jpeg = jpeglib.read_dct(str(path))
    quant = np.asarray(jpeg.qt[0], dtype=np.float32)
    center = np.asarray(jpeg.Y, dtype=np.float32) * quant
    with Image.open(BytesIO(payload)) as decoded:
        observed = pilot.y_tensor(decoded.convert('RGB'))[0]
    return observed, torch.from_numpy(center), torch.from_numpy(quant)


def make_batch(contexts, start, stop, rng, path, stress):
    low, high, pre, center, steps, scales, crops, cases = [], [], [], [], [], [], [], []
    for index in range(start, stop):
        sigma = rng.uniform(*pilot.RECIPE['sigma'])
        quality = rng.randint(*pilot.RECIPE['jpeg_q'])
        left, top = [rng.randrange(4, 12) for _ in range(2)]
        hr = Image.fromarray(contexts[index])
        hr_y = pilot.y_tensor(hr)[0]
        clean = hr.resize((64, 64), Image.Resampling.BICUBIC)
        blurred = hr.filter(ImageFilter.GaussianBlur(sigma)).resize((64, 64), Image.Resampling.BICUBIC)
        variants = [('jpeg', clean, 0., quality), ('mixed', blurred, sigma, quality)]
        if stress:
            variants.extend([('jpeg_q25', clean, 0., 25), ('mixed_q25', blurred, sigma, 25)])
        for group, lr, blur, q in variants:
            obs, obs_center, step = encode(lr, q, path)
            low.append(obs)
            high.append(hr_y)
            pre.append(pilot.y_tensor(lr)[0])
            center.append(obs_center)
            steps.append(step)
            scales.append(blur)
            crops.append((left * 2, top * 2))
            cases.append((index, group, q, blur))
    tensors = [torch.stack(values) for values in (low, high, pre, center, steps)]
    return (*tensors, torch.tensor(scales), crops, cases)


def reimage(operator, estimate):
    return operator @ estimate @ operator.transpose(-1, -2)


def clip_residual(coefficients, center, radius):
    error = center - coefficients
    return error.sign() * (error.abs() - radius).clamp_min(0)


def update(operators, inverse, residual):
    return reimage(inverse, operators.pixels(residual))


def crop_batch(images, crops):
    return torch.stack([image[top:top + 96, left:left + 96] for image, (left, top) in zip(images, crops, strict=True)])


def correction_metrics(operators, forward, image, target, center, radius):
    predicted = reimage(forward, image)
    overflow = clip_residual(operators.coefficients(predicted), center, radius)
    interior = overflow[:, 1:-1, 1:-1]
    return {'violation_fraction': (interior.abs() > 1e-4).float().mean((1, 2, 3, 4)),
            'overflow_rms': interior.square().mean((1, 2, 3, 4)).sqrt(),
            'pre_lr_rmse': (predicted[:, 8:-8, 8:-8] - target[:, 8:-8, 8:-8]).square().mean((1, 2)).sqrt()}


def predict(operators, estimate, forward, inverse, center, radius, pre, settings):
    predicted = reimage(forward, estimate)
    coeff = operators.coefficients(predicted)
    band = clip_residual(coeff, center, radius)
    delta_band = update(operators, inverse, band)
    delta_center = update(operators, inverse, center - coeff)
    output = {'base': estimate}
    if settings is None:
        for alpha in STEPS:
            output[f'band_{alpha:g}'] = estimate + alpha * delta_band
            output[f'center_{alpha:g}'] = estimate + alpha * delta_center
        return output

    alpha = settings['band']
    wrong_forward = operators.bicubic
    wrong_inverse = operators.inverse(wrong_forward)
    wrong_coeff = operators.coefficients(reimage(wrong_forward, estimate))
    wrong_band = clip_residual(wrong_coeff, center, radius)
    output.update(band=estimate + alpha * delta_band,
                  center=estimate + settings['center'] * delta_center,
                  dc=estimate + alpha * update(operators, inverse, band * operators.dc),
                  low=estimate + alpha * update(operators, inverse, band * operators.low_frequency),
                  no_blur=estimate + alpha * update(operators, wrong_inverse, wrong_band),
                  oracle_pre=estimate + alpha * reimage(inverse, pre - predicted))
    return output


def validate_codec(operators, directory):
    path = directory / 'probe.jpg'
    generator = np.random.default_rng(20261201)
    image = Image.fromarray(generator.integers(0, 256, (64, 64), dtype=np.uint8))
    _, center, step = encode(image, 60, path)
    y = pilot.y_tensor(image).to(operators.device)
    center, step = center.to(operators.device), step.to(operators.device)
    coeff = operators.coefficients(y)
    violation = clip_residual(coeff, center, step / 2 + BIN_SLACK)
    if violation.abs().max() > 1.0:
        raise ValueError(f'Unexpected JPEG coefficient mismatch: {violation.abs().max().item()}')
    y_centered = y - 128 / 255
    torch.testing.assert_close(operators.pixels(coeff), y_centered, atol=2e-7, rtol=0)
    torch.testing.assert_close(operators.bicubic.sum(1), torch.ones(64, device=operators.device))
    box = extended_box(torch.tensor([0., .4, 1.2], device=operators.device), operators.device)
    torch.testing.assert_close(box.sum(2), torch.ones((3, 128), device=operators.device))
    torch.testing.assert_close(box[0], torch.eye(128, device=operators.device))


def pick_settings(rows):
    result = {}
    for name in ('band', 'center'):
        gains = {alpha: np.mean([row[f'{name}_{alpha:g}_psnr_y'] - row['base_psnr_y'] for row in rows])
                 for alpha in STEPS}
        result[name] = max(gains, key=gains.get)
    return result


def load_models(weights, device):
    models, fingerprints = {}, {}
    for seed in SEEDS:
        path = weights / str(seed) / 'weights.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['images_seen'] != 800 or state['config']['seed'] != seed or state['step'] != 10000:
            raise ValueError(f'Unexpected baseline checkpoint: {path}')
        model = pilot.GridESPCN(conditioned=False).to(device).eval()
        model.load_state_dict(state['models']['base'])
        models[seed] = model
        fingerprints[seed] = pilot.read_hash(path)
    return models, fingerprints


@torch.inference_mode()
def run(args, cache, models, settings, device):
    contexts, manifest = cache
    rng = random.Random(90801)
    operators = Operators(device)
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = torch.exp(-axis.square() / (2 * 1.5**2))
    axis /= axis.sum()
    ssim_kernel = (axis[:, None] * axis[None, :])[None, None]
    rows = []
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        validate_codec(operators, directory)
        limit = min(args.max_crops, len(contexts))
        for start in range(0, limit, 8):
            low, high, pre, center, step, sigma, crops, cases = make_batch(
                contexts, start, min(start + 8, limit), rng, directory / 'observation.jpg', stress=args.split == 'test')
            low, high, pre, center, step, sigma = (item.to(device) for item in (low, high, pre, center, step, sigma))
            radius = step[:, None, None] / 2 + BIN_SLACK
            forward = operators.forward_blur(sigma)
            inverse = operators.inverse(forward)
            reference = crop_batch(high, crops)[:, None]
            offsets = torch.zeros((len(low), 2), device=device, dtype=torch.long)
            full_grid = torch.zeros_like(offsets)
            full_grid[:, 0] = torch.tensor([left // 2 for left, top in crops], device=device)
            full_grid[:, 1] = torch.tensor([top // 2 for left, top in crops], device=device)
            codec_check = correction_metrics(operators, forward, high, pre, center, radius)
            exact_inverse = None
            if settings is not None:
                transpose = forward.transpose(-1, -2)
                exact_inverse = torch.linalg.solve(forward @ transpose, forward).transpose(-1, -2)
            for seed, model in models.items():
                estimate = model(low[:, None], offsets)[:, 0].clamp(0, 1)
                outputs = predict(operators, estimate, forward, inverse, center, radius, pre, settings)
                measurements = {f'truth_{key}': value for key, value in codec_check.items()}
                cropped_estimate = crop_batch(estimate, crops)[:, None]
                hr_error = reference - cropped_estimate
                if exact_inverse is not None:
                    error = high - estimate
                    row_part = reimage(exact_inverse, reimage(forward, error))
                    energy = error.square().sum((1, 2)).clamp_min(1e-12)
                    measurements['observation_space_error_fraction'] = row_part.square().sum((1, 2)) / energy
                for name, output in outputs.items():
                    output = output.clamp(0, 1)
                    cropped = crop_batch(output, crops)[:, None]
                    psnr, ssim = pilot.image_scores(cropped, reference, ssim_kernel)
                    on, off = pilot.edge_error(cropped.mul(255).round().div(255) - reference, full_grid, scale=2)
                    exact = [value == math.inf for value in psnr]
                    psnr = [PERFECT_PSNR if match else value for value, match in zip(psnr, exact, strict=True)]
                    measurements.update({f'{name}_psnr_y': psnr, f'{name}_ssim_y': ssim, f'{name}_exact': exact,
                                         f'{name}_edge_on': on, f'{name}_edge_off': off})
                    if name != 'base':
                        delta = cropped[..., 2:-2, 2:-2] - cropped_estimate[..., 2:-2, 2:-2]
                        measurements[f'{name}_delta_energy'] = delta.square().mean((1, 2, 3))
                        measurements[f'{name}_twice_alignment'] = (2 * delta * hr_error[..., 2:-2, 2:-2]).mean((1, 2, 3))
                    for key, value in correction_metrics(operators, forward, output, pre, center, radius).items():
                        measurements[f'{name}_{key}'] = value
                for i, (index, group, q, blur) in enumerate(cases):
                    case = manifest['records'][index]
                    row = {'seed': seed, 'image': case['image'], 'context_index': index,
                           'context_left': case['left'], 'context_top': case['top'],
                           'crop_x': crops[i][0], 'crop_y': crops[i][1], 'group': group, 'q': q, 'sigma': blur}
                    row.update({key: float(value[i]) for key, value in measurements.items()})
                    invalid = [k for k, v in row.items() if k != 'group' and not math.isfinite(v)]
                    if invalid:
                        raise FloatingPointError(f'Non-finite metrics for seed {seed}, crop {index}, group {group}: {invalid}')
                    rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('dev', 'test'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--max-crops', type=int, default=10000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = pilot.cli_device(args.device)
    models, fingerprints = load_models(args.weights, device)
    dev = pilot.load_cache(args.cache, 'dev')
    settings = None
    cache = dev
    if args.split == 'test':
        cache = pilot.load_cache(args.cache, 'test')
        pilot.guard_splits(dev[1], cache[1])
        frozen = json.loads((args.output / 'dev.json').read_text(encoding='utf-8'))
        if (frozen['rows'] != len(SEEDS) * len(dev[0]) * 2
                or frozen['dev_sha256'] != dev[1]['contexts_sha256']
                or frozen['weights'] != {str(k): v for k, v in fingerprints.items()}
                or frozen['code'] != pilot.read_hash(Path(__file__))):
            raise ValueError('Test requires a complete development run with matching code, weights and data')
        settings = frozen['settings']
    started = perf_counter()
    rows = run(args, cache, models, settings, device)
    with (args.output / f'{args.split}.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {'split': args.split, 'rows': len(rows), 'sources': cache[1]['sources'], 'weights': fingerprints,
                'dev_sha256': dev[1]['contexts_sha256'], 'cache_sha256': cache[1]['contexts_sha256'],
                'code': pilot.read_hash(Path(__file__)), 'settings': pick_settings(rows) if settings is None else settings,
                'ridge': RIDGE, 'bin_slack': BIN_SLACK, 'perfect_psnr': PERFECT_PSNR,
                'seconds': round(perf_counter() - started, 2),
                'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
                'pillow': pillow_version, 'torch': str(torch.__version__)}
    pilot.atomic_json(args.output / f'{args.split}.json', metadata)
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
