"""Measure GPU-only latency of the frozen baseline and a single consistency update."""

import argparse
import json
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory

import torch

import experiment as exp
from seam import seam_correction


def cuda_ms(func):
    for _ in range(20):
        func()
    torch.cuda.synchronize()
    times = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            func()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) / 100)
    return {'median_ms_per_batch': median(times), 'repeats_ms': times}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = exp.pilot.cli_device('cuda')
    operators = exp.Operators(device)
    models, _ = exp.load_models(args.weights, device)
    contexts, _ = exp.pilot.load_cache(args.cache, 'dev')
    report = {'device': torch.cuda.get_device_name(device), 'input_size': [64, 64],
              'code': exp.pilot.read_hash(Path(__file__)), 'measurements': {}}
    with TemporaryDirectory() as directory:
        low, _, _, center, step, actual, _, _ = exp.make_batch(contexts, 0, 8, random.Random(90801),
                                                                Path(directory) / 'observed.jpg', False)
    for n in (1, 16):
        image, mid, radius, sigma = (x[:n].to(device) for x in (low, center, step / 2 + exp.BIN_SLACK, actual))
        radius = radius[:, None, None]
        offsets = torch.zeros((n, 2), dtype=torch.long, device=device)
        fixed = operators.forward_blur(torch.tensor([.4], device=device))
        fixed_inverse = operators.inverse(fixed)

        def baseline():
            return models[100](image[:, None], offsets)[:, 0].clamp(0, 1)

        def correct(forward, inverse):
            predicted = baseline()
            coeff = operators.coefficients(exp.reimage(forward, predicted))
            residual = exp.clip_residual(coeff, mid, radius)
            return (predicted + exp.update(operators, inverse, residual)).clamp(0, 1)

        def exact_sigma():
            forward = operators.forward_blur(sigma)
            return correct(forward, operators.inverse(forward))

        def seam_backprojection(use_band):
            predicted = baseline()
            low_predicted = exp.reimage(fixed, predicted)
            residual = seam_correction(low_predicted, 0)
            if use_band:
                coeff = operators.coefficients(low_predicted + residual)
                residual = residual + operators.pixels(exp.clip_residual(coeff, mid, radius))
            return (predicted + exp.reimage(fixed_inverse, residual)).clamp(0, 1)

        def prefilter():
            filtered = (image + seam_correction(image, 0)).clamp(0, 1)
            return models[100](filtered[:, None], offsets)[:, 0].clamp(0, 1)

        report['measurements'][n] = {'espcn': cuda_ms(baseline),
                                     'cached_operator': cuda_ms(lambda: correct(fixed, fixed_inverse)),
                                     'new_operator': cuda_ms(exact_sigma),
                                     'seam': cuda_ms(lambda: seam_backprojection(False)),
                                     'seam_band': cuda_ms(lambda: seam_backprojection(True)),
                                     'prefilter': cuda_ms(prefilter)}
    exp.pilot.atomic_json(args.output, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
