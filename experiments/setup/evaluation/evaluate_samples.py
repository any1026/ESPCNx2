"""Check pairing and PSNR-Y/SSIM-Y on the bundled golden cases and Bicubic pairs."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
SIZE, CROP = 255.0, 2


def window_mean(image):
    positions = np.arange(-5.0, 6.0)
    weights = np.exp(-(positions ** 2) / (2 * 1.5 ** 2))
    weights /= weights.sum()
    kernel = np.outer(weights, weights)
    windows = np.lib.stride_tricks.sliding_window_view(image, (11, 11))
    return np.einsum('ijab,ab->ij', windows, kernel)


def scores(reference, prediction):
    ref = np.asarray(reference.convert('YCbCr').getchannel(0), dtype=np.float64)
    out = np.asarray(prediction.convert('YCbCr').getchannel(0), dtype=np.float64)
    if ref.shape != out.shape:
        raise ValueError('shape_mismatch')
    x, y = ref[CROP:-CROP, CROP:-CROP], out[CROP:-CROP, CROP:-CROP]
    if min(x.shape) < 11:
        raise ValueError('too_small_after_crop')
    mse = np.square(x-y).mean()
    psnr = math.inf if mse == 0 else 10 * math.log10(SIZE ** 2 / mse)
    ux, uy = window_mean(x), window_mean(y)
    vx, vy = window_mean(x*x) - ux*ux, window_mean(y*y) - uy*uy
    cov = window_mean(x*y) - ux*uy
    c1, c2 = (0.01 * SIZE) ** 2, (0.03 * SIZE) ** 2
    ssim = np.mean((2*ux*uy+c1)*(2*cov+c2) / ((ux*ux+uy*uy+c1)*(vx+vy+c2)))
    return psnr, float(ssim)


def evaluate(case):
    if case['reference_id'] != case['prediction_id']:
        raise ValueError('id_mismatch')
    with Image.open(ROOT / '输入' / case['reference']) as reference:
        with Image.open(ROOT / '输入' / case['prediction']) as prediction:
            if case['input_kind'] == 'lr':
                if (prediction.width*2, prediction.height*2) != reference.size:
                    raise ValueError('invalid_x2_pair')
                luminance = prediction.convert('YCbCr').getchannel(0)
                return scores(reference, luminance.resize(reference.size, Image.Resampling.BICUBIC))
            if case['input_kind'] != 'hr':
                raise ValueError('unknown_input_kind')
            return scores(reference, prediction)


def run(output):
    with (ROOT / 'cases.csv').open(newline='', encoding='utf-8') as handle:
        cases = list(csv.DictReader(handle))
    rows = []
    for case in cases:
        row = dict(case_id=case['case_id'], group=case['group'], source_id=case['reference_id'],
                   status='ok', psnr_y='', ssim_y='')
        try:
            row['psnr_y'], row['ssim_y'] = evaluate(case)
        except ValueError as error:
            row['status'] = str(error)
        rows.append(row)

    indexed = {row['case_id']: row for row in rows}
    identical, one_pixel = indexed['identical'], indexed['one_pixel']
    expected = 10 * math.log10(255 ** 2 * 28 ** 2 / 10 ** 2)
    if not (math.isinf(identical['psnr_y']) and math.isclose(identical['ssim_y'], 1.0)
            and math.isclose(one_pixel['psnr_y'], expected, abs_tol=1e-8)
            and indexed['wrong_id']['status'] == 'id_mismatch'
            and indexed['wrong_size']['status'] == 'shape_mismatch'):
        raise ValueError('The golden metrics or pairing guards did not match')
    for name in ('bicubic_clean', 'bicubic_mixed'):
        row = indexed[name]
        if row['status'] != 'ok' or not math.isfinite(row['psnr_y']) or not -1 <= row['ssim_y'] <= 1:
            raise ValueError(f'Invalid Bicubic output: {name}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} cases passed; intentional pair errors were rejected. CSV: {output.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '输出' / 'metrics.csv')
    run(parser.parse_args().output)
