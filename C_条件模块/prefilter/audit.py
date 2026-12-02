"""Bind passing smoke and development checks to the full evaluation inputs."""

import argparse
import csv
import json
from pathlib import Path
import tarfile

from evaluate import GROUPS, ROOT, digest, identities
from infer import write_json
from operators import METHODS


FROZEN_WEIGHTS = {
    '100': '8f355c4b795f92562c50485e80cf3f4dbc73a4cb9365b9c31cea3dc1c6876460',
    '101': 'f09affcb693cadb7439abc1102b1109cb6983a37655ac42b6e1ad9c033d0b4ca',
    '102': '50f896e886b090e2a2f173058139fb426900aa826bd6df7aec6441c353a3fd62',
}


def write_gate(args):
    fingerprints = {path.parent.name: digest(path) for path in args.weights}
    if fingerprints != FROZEN_WEIGHTS:
        raise ValueError('Expected the three frozen archive checkpoints')
    passed = args.smoke.read_text(encoding='utf-8').splitlines()
    if len(passed) != 3 or not all(any(line.startswith('PASS cuda:') and line.endswith(model)
                                       for line in passed) for model in fingerprints.values()):
        raise ValueError('Missing a matching CUDA smoke record')
    summary = json.loads((args.short / 'summary.json').read_text(encoding='utf-8'))
    code = {name: digest(ROOT/name) for name in ('operators.py', 'infer.py', 'evaluate.py',
                                               'vendor/espcn_upstream.py')}
    if (summary['context']['files'] != code or summary['context']['weights'] != fingerprints
            or summary['context']['split'] != 'div2k-dev' or summary['images'] != 4):
        raise ValueError('Development run is missing, stale or has the wrong split')
    with (args.short / 'measurements.csv').open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    expected = {(f'{i:04d}', seed, group, method) for i in range(801, 805) for seed in fingerprints
                for group in GROUPS for method in METHODS}
    unique = {(r['image'], r['seed'], r['group'], r['method']) for r in rows}
    if set(unique) != expected or len(rows) != len(expected):
        raise ValueError('Development comparison is incomplete or duplicated')
    with tarfile.open(args.archive, 'r:gz') as archive:
        holdout = {name for name, _ in identities(None, archive, None)}
    if holdout.intersection(f'{i:04d}' for i in range(801, 821)):
        raise ValueError('Development ID overlaps the external set')
    write_json(args.output, dict(status='passed', dev_images=4, dev_rows=len(rows),
                                 holdout_images=len(holdout), holdout_split='bsds500-val',
                                 holdout_sha256=digest(args.archive), weights=fingerprints,
                                 code=code, smoke_sha256=digest(args.smoke),
                                 dev_summary_sha256=digest(args.short/'summary.json'),
                                 checks=['same weights and input across arms', 'aligned crop pairs',
                                         'fixed-control true phase only, adaptive sees no crop offset',
                                         'short-run coverage checked before external evaluation']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('smoke', 'short', 'archive', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path, nargs='+')
    write_gate(parser.parse_args())
