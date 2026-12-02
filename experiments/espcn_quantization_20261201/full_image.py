"""Check the selected prefilter on full BSDS500 images and odd input boundaries."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile
from time import perf_counter

from PIL import Image, ImageFilter
import torch

from analyze import mean_key, paired
from diagnose import save_rows
import experiment as exp
from seam import seam_correction
from seam_filter import correct_jpeg_seams


def jpeg_roundtrip(image, quality):
    stream = BytesIO()
    image.save(stream, format='JPEG', quality=quality, subsampling=exp.pilot.RECIPE['subsampling'])
    stream.seek(0)
    with Image.open(stream) as decoded:
        return exp.pilot.y_tensor(decoded.convert('RGB'))


def validate_filter(device):
    random_patch = torch.rand((3, 64, 64), device=device)
    for phase in (0, 4):
        expected = (random_patch + seam_correction(random_patch, phase)).clamp(0, 1)
        torch.testing.assert_close(correct_jpeg_seams(random_patch, (phase, phase)), expected, atol=0, rtol=0)
    ramp = (torch.arange(21, device=device) / 255)[None, :].expand(19, -1)
    torch.testing.assert_close(correct_jpeg_seams(ramp, (1, 7)), ramp)
    tiny = torch.rand((1, 2), device=device)
    torch.testing.assert_close(correct_jpeg_seams(tiny), tiny, atol=0, rtol=0)


@torch.inference_mode()
def evaluate(archive, models, device, prior_manifest):
    validate_filter(device)
    rows = []
    sources = {r['file']: r['source_sha256'] for r in prior_manifest}
    rng = random.Random(947971)
    axis = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = torch.exp(-axis.square() / (2 * 1.5**2))
    axis /= axis.sum()
    window = (axis[:, None] * axis[None, :])[None, None]
    with tarfile.open(archive, 'r:gz') as tar:
        members = [m for m in tar.getmembers() if m.isfile() and '/images/test/' in m.name and m.name.endswith('.jpg')]
        for index, entry in enumerate(sorted(members, key=lambda m: m.name), start=1):
            payload = tar.extractfile(entry).read()
            if sha256(payload).hexdigest() != sources[Path(entry.name).name]:
                raise ValueError('Source image differs from the prior BSDS500 evaluation')
            with Image.open(BytesIO(payload)) as source:
                width, height = (value - value % 2 for value in source.size)
                hr = source.crop((0, 0, width, height)).convert('RGB')
            sigma = rng.uniform(*exp.pilot.RECIPE['sigma'])
            quality = rng.randint(*exp.pilot.RECIPE['jpeg_q'])
            lr_size = (width // 2, height // 2)
            bicubic = hr.resize(lr_size, Image.Resampling.BICUBIC)
            blurred = hr.filter(ImageFilter.GaussianBlur(sigma)).resize(lr_size, Image.Resampling.BICUBIC)
            lr = torch.stack([jpeg_roundtrip(source, q) for source, q in
                              ((bicubic, quality), (blurred, quality), (bicubic, 25), (blurred, 25))]).to(device)
            fixed = correct_jpeg_seams(lr)
            truth = exp.pilot.y_tensor(hr).to(device)[None].expand(4, -1, -1, -1)
            offsets = torch.zeros((4, 2), dtype=torch.long, device=device)
            for seed, model in models.items():
                base_score, base_ssim = exp.pilot.image_scores(model(lr, offsets), truth, window)
                filtered_score, filtered_ssim = exp.pilot.image_scores(model(fixed, offsets), truth, window)
                for i, group in enumerate(exp.GROUPS):
                    rows.append({'image': index, 'seed': seed, 'group': group, 'width': width, 'height': height,
                                 'q': quality if i < 2 else 25, 'sigma': sigma if i % 2 else 0.,
                                 'base_psnr_y': base_score[i], 'base_ssim_y': base_ssim[i],
                                 'prefilter_psnr_y': filtered_score[i], 'prefilter_ssim_y': filtered_ssim[i]})
    if len(rows) != 2400 or len({(r['image'], r['seed'], r['group']) for r in rows}) != 2400:
        raise ValueError('Expected 200 images, 3 checkpoints and 4 degradation conditions')
    return rows


def summarize(rows):
    report = {}
    for group in exp.GROUPS:
        selected = [r for r in rows if r['group'] == group]
        report[group] = {metric: {'base': mean_key(selected, f'base_{metric}'), **paired(selected, metric, 'prefilter')}
                         for metric in ('psnr_y', 'ssim_y')}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = exp.pilot.cli_device('cuda')
    models, fingerprints = exp.load_models(args.weights, device)
    prior = json.loads((args.output / 'bsds_manifest.json').read_text(encoding='utf-8'))
    started = perf_counter()
    rows = evaluate(args.archive, models, device, prior)
    save_rows(args.output / 'full_image.csv', rows)
    report = {'rows': len(rows), 'test': summarize(rows), 'seconds': round(perf_counter() - started, 2),
              'code': exp.pilot.read_hash(Path(__file__)), 'weights': fingerprints,
              'filter_code': exp.pilot.read_hash(Path(__file__).with_name('seam_filter.py'))}
    exp.pilot.atomic_json(args.output / 'full_image.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
