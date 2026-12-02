"""Independently recompute paired image-level statistics from server crop rows."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


SEEDS = (100, 101, 102)
GROUPS = ('jpeg', 'mixed', 'jpeg_q25', 'mixed_q25')
ARMS = ('base', 'band', 'center', 'dc', 'low', 'no_blur', 'oracle_pre')
MEASUREMENTS = ('psnr_y', 'ssim_y', 'edge_on', 'edge_off', 'violation_fraction', 'overflow_rms', 'pre_lr_rmse')


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        rows = [{k: v if k == 'group' else float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    if not rows or not all(np.isfinite(value) for row in rows for key, value in row.items() if key != 'group'):
        raise ValueError(f'Missing or invalid metrics in {path}')
    return rows


def audit_design(rows, first, last, groups):
    cells = defaultdict(list)
    for row in rows:
        cells[int(row['image']), row['group']].append(row)
    expected = {(image, group) for image in range(first, last + 1) for group in groups}
    if set(cells) != expected:
        raise ValueError('Unexpected image IDs or condition groups')
    for v in cells.values():
        if len(v) != 12 or len({(r['seed'], r['context_index']) for r in v}) != 12:
            raise ValueError('Expected four paired crops for each of three seeds')
        sampling = ('context_index', 'context_left', 'context_top', 'crop_x', 'crop_y', 'q', 'sigma')
        schedules = [[tuple(r[key] for key in sampling) for r in v if r['seed'] == seed] for seed in SEEDS]
        if schedules[0] != schedules[1] or schedules[0] != schedules[2]:
            raise ValueError('Non-matching cases across seeds')


def paired(rows, measure, arm, base='base'):
    by_image = defaultdict(list)
    for row in rows:
        by_image[row['image']].append(row[f'{arm}_{measure}'] - row[f'{base}_{measure}'])
    image_means = np.array([np.mean(v) for v in by_image.values()])
    rng = np.random.default_rng(20261201)
    draws = rng.integers(0, len(image_means), (10000, len(image_means)))
    ci = np.quantile(image_means[draws].mean(axis=1), (0.025, 0.975))
    return {'delta': float(image_means.mean()), 'ci95': ci.tolist(), 'positive_images': int((image_means > 0).sum()),
            'images': len(image_means)}


def mean_key(rows, key):
    return float(np.mean([r[key] for r in rows]))


def summarize(rows):
    result = {arm: {key: mean_key(rows, f'{arm}_{key}') for key in MEASUREMENTS} for arm in ARMS}
    for arm, record in result.items():
        record['vs_base'] = {key: paired(rows, key, arm) for key in ('psnr_y', 'ssim_y', 'edge_on')}
        record['psnr_by_seed'] = {str(seed): mean_key([r for r in rows if r['seed'] == seed], f'{arm}_psnr_y')
                                  for seed in SEEDS}
        if arm != 'base':
            for key in ('delta_energy', 'twice_alignment'):
                record[key] = mean_key(rows, f'{arm}_{key}')
    result['band_vs_center'] = paired(rows, 'psnr_y', 'band', 'center')
    result['band_vs_no_blur'] = paired(rows, 'psnr_y', 'band', 'no_blur')
    ordinary = [row for row in rows if not any(row[f'{arm}_exact'] for arm in ARMS)]
    result['perfect_match'] = {'rows_excluded': len(rows) - len(ordinary),
                               'by_arm': {arm: sum(row[f'{arm}_exact'] for row in rows) for arm in ARMS},
                               'band_vs_base_without_exact': paired(ordinary, 'psnr_y', 'band'),
                               'band_vs_center_without_exact': paired(ordinary, 'psnr_y', 'band', 'center')}
    result['diagnostics'] = {key: mean_key(rows, key) for key in ('truth_violation_fraction', 'truth_overflow_rms',
                                                                 'truth_pre_lr_rmse', 'observation_space_error_fraction')}
    return result


def audit(results, code):
    dev = read_rows(results / 'dev.csv')
    test = read_rows(results / 'test.csv')
    audit_design(dev, 801, 820, GROUPS[:2])
    audit_design(test, 821, 900, GROUPS)
    config = {s: json.loads((results / f'{s}.json').read_text(encoding='utf-8')) for s in ('dev', 'test')}
    for split, rows in [('dev', dev), ('test', test)]:
        if config[split]['rows'] != len(rows) or config[split]['code'] != sha256(code.read_bytes()).hexdigest():
            raise ValueError(f'Result row count or protocol code changed after {split} run')
    if config['dev']['weights'] != config['test']['weights']:
        raise ValueError('Development and test model weights differ')
    gains = {arm: {alpha: mean_key(dev, f'{arm}_{alpha}_psnr_y') - mean_key(dev, 'base_psnr_y')
                   for alpha in ('0.25', '0.5', '1')} for arm in ('band', 'center')}
    for arm in gains:
        alpha = max(gains[arm], key=gains[arm].get)
        if float(alpha) != config['test']['settings'][arm]:
            raise ValueError('Released test configuration did not match independent development selection')
    conditions = {group: summarize([r for r in test if r['group'] == group]) for group in GROUPS}
    paired_band = np.array([r['band_psnr_y'] for r in test if r['sigma'] == 0.0])
    paired_wrong = np.array([r['no_blur_psnr_y'] for r in test if r['sigma'] == 0.0])
    np.testing.assert_allclose(paired_band, paired_wrong, atol=1e-3, rtol=0)
    subgroup = {}
    for group in GROUPS[:2]:
        quality = {}
        for left, right in ((45, 58), (59, 71), (72, 85)):
            rows = [r for r in test if r['group'] == group and left <= r['q'] <= right]
            quality[f'{left}–{right}'] = {arm: paired(rows, 'psnr_y', arm) for arm in ('band', 'center')}
        subgroup[group] = quality
    return {'runs': config, 'dev_psnr_gains': gains, 'test': conditions, 'quality_subgroups': subgroup}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    result = audit(args.results, Path(__file__).with_name('experiment.py'))
    (args.results / 'verified_metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n',
                                                       encoding='utf-8')
    print('Development PSNR gains:', result['dev_psnr_gains'])
    for group, arms in result['test'].items():
        print(group, 'base', round(arms['base']['psnr_y'], 4), 'deltas:',
              {arm: round(arms[arm]['vs_base']['psnr_y']['delta'], 4) for arm in ARMS if arm != 'base'})


if __name__ == '__main__':
    main()
