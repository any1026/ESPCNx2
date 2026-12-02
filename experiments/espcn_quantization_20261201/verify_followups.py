"""Recompute follow-up metrics on the returned crop records, without Torch or JPEG decoding."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze import GROUPS, SEEDS, audit_design, mean_key, paired, read_rows


def numeric_match(left, right):
    if left.keys() != right.keys():
        raise ValueError('Mismatched summary keys')
    for key in left:
        if isinstance(left[key], dict):
            numeric_match(left[key], right[key])
        else:
            np.testing.assert_allclose(left[key], right[key], atol=1e-12, rtol=0)


def reload(results, stage, script, stem=None):
    stem = stem or stage
    dev = read_rows(results / f'{stem}_dev.csv')
    test = read_rows(results / f'{stage}_test.csv')
    file = results / f'{stage}_diagnostic.json'
    if stage == 'bsds':
        file = results / 'bsds_summary.json'
    report = json.loads(file.read_text(encoding='utf-8'))
    if report['code'] != sha256(Path(__file__).with_name(script).read_bytes()).hexdigest():
        raise ValueError(f'Code mismatch for {stage}')
    audit_design(dev, 801, 820, GROUPS[:2] if stage == 'blur' else GROUPS)
    audit_design(test, 1 if stage == 'bsds' else 821, 200 if stage == 'bsds' else 900, GROUPS)
    core = json.loads((results / 'test.json').read_text(encoding='utf-8'))
    if report['weights'] != core['weights']:
        raise ValueError(f'Weight hash mismatch for {stage}')
    return dev, test, report


def validate_blur(results):
    dev, test, report = reload(results, 'blur', 'diagnose.py')
    grid = (0., .4, .6, .8, 1., 1.2)
    gains = {str(s): mean_key(dev, f'fixed_{s:g}_psnr_y') - mean_key(dev, 'base_psnr_y') for s in grid}
    numeric_match(gains, report['fixed_dev_gains'])
    assert float(max(gains, key=gains.get)) == report['fixed_sigma']
    for group in GROUPS:
        rows = [r for r in test if r['group'] == group]
        for arm in ('fixed', 'inferred', 'true_sigma'):
            numeric_match(paired(rows, 'psnr_y', arm), report['test'][group][arm])
    return report


def validate_seam(results, blur):
    dev, test, report = reload(results, 'seam', 'seam.py')
    assert report['fixed_sigma'] == blur['fixed_sigma']
    stress = [r for r in dev if r['group'].endswith('q25')]
    gains = {str(beta): mean_key(stress, f'seam_band_{beta:g}_psnr_y') - mean_key(stress, 'band_psnr_y')
             for beta in (.25, .5, 1.)}
    numeric_match(gains, report['dev_gains'])
    assert float(max(gains, key=gains.get)) == report['strength']
    for group in GROUPS:
        rows = [r for r in test if r['group'] == group]
        for label, measurements in report['test'][group].items():
            arm, control = label.split('_vs_')
            numeric_match({m: paired(rows, m, arm, control) for m in measurements}, measurements)
    return report


def validate_bsds(results, seam, manifests):
    dev, test, report = reload(results, 'bsds', 'external.py', 'bsds_plain')
    assert report['fixed_sigma'] == seam['fixed_sigma'] and report['seam_strength'] == seam['strength']
    stress = [r for r in dev if r['group'].endswith('q25')]
    gains = {str(beta): mean_key(stress, f'plain_{beta:g}_psnr_y') - mean_key(stress, 'base_psnr_y')
             for beta in (.25, .5, 1.)}
    numeric_match(gains, report['plain_dev_gains'])
    assert float(max(gains, key=gains.get)) == report['plain_strength']
    records = json.loads((results / 'bsds_manifest.json').read_text(encoding='utf-8'))
    counts = Counter(row['source_sha256'] for row in records)
    if len(counts) != 200 or set(counts.values()) != {4}:
        raise ValueError('BSDS source manifest has duplicate sources or missing crops')
    for manifest in manifests:
        other = json.loads(manifest.read_text(encoding='utf-8'))
        if counts.keys() & {r['source_sha256'] for r in other['records']}:
            raise ValueError(f'Duplicate source bytes across BSDS and {manifest}')
    for group in GROUPS:
        rows = [r for r in test if r['group'] == group]
        for label, measurements in report['test'][group].items():
            if label == 'base':
                numeric_match({m: mean_key(rows, f'base_{m}') for m in measurements}, measurements)
            elif label.endswith('_per_seed'):
                numeric_match({str(seed): paired([r for r in rows if r['seed'] == seed], 'psnr_y', 'seam_band')
                               for seed in SEEDS}, measurements)
            else:
                arm, control = label.split('_vs_')
                numeric_match({m: paired(rows, m, arm, control) for m in measurements}, measurements)
    return report


def validate_full_image(results, bsds):
    rows = read_rows(results / 'full_image.csv')
    report = json.loads((results / 'full_image.json').read_text(encoding='utf-8'))
    expected = {(image, seed, condition) for image in range(1, 201) for seed in SEEDS for condition in GROUPS}
    if len(rows) != report['rows'] or len(rows) != len(expected) or set(
            (r['image'], r['seed'], r['group']) for r in rows) != expected:
        raise ValueError('Full image records must cover all BSDS500 image, seed and condition pairs')
    for key, filename in (('code', 'full_image.py'), ('filter_code', 'seam_filter.py')):
        if report[key] != sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest():
            raise ValueError(f'Unexpected source hash for {filename}')
    assert report['weights'] == bsds['weights']
    for group in GROUPS:
        selected = [r for r in rows if r['group'] == group]
        numeric_match({metric: {'base': mean_key(selected, f'base_{metric}'), **paired(selected, metric, 'prefilter')}
                       for metric in ('psnr_y', 'ssim_y')}, report['test'][group])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('manifests', nargs='+', type=Path)
    args = parser.parse_args()
    blur = validate_blur(args.results)
    seam = validate_seam(args.results, blur)
    bsds = validate_bsds(args.results, seam, args.manifests)
    full = validate_full_image(args.results, bsds)
    print(f'Verified blur, DIV2K seams, {bsds["rows"]} BSDS500 crop records, and {full["rows"]} full image records.')


if __name__ == '__main__':
    main()
