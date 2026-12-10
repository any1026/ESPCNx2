"""Recheck the archived paired measurements without model weights or CUDA."""

import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


def main():
    results = Path(__file__).resolve().parent/'results'
    reference = json.loads((results/'summary.json').read_bytes())
    by_group = defaultdict(list)
    with (results/'paired_psnr_y.csv').open(newline='',encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            by_group[row['model'],row['group']].append(row)
    expected = {(model,group) for model, groups in reference['groups'].items() for group in groups}
    assert set(by_group)==expected
    assert sum(map(len,by_group.values()))==reference['rows']==360
    for (model, group), rows in by_group.items():
        assert len(rows)==len({r['image'] for r in rows})==24
        want = reference['groups'][model][group]
        base = [float(r['base_psnr_y']) for r in rows]
        delta = [float(r['plugin_psnr_y'])-b for r,b in zip(rows,base,strict=True)]
        draws = np.random.default_rng(100).choice(delta,size=(5000,24)).mean(axis=1)
        edge = [float(r['plugin_edge64_y255'])-float(r['base_edge64_y255'])
                for r in rows if r['base_edge64_y255']]
        assert math.isclose(mean(base),want['base'],abs_tol=1e-10)
        assert math.isclose(mean(delta),want['delta'],abs_tol=1e-10)
        assert sum(d>0 for d in delta)==want['positive']
        assert np.allclose(np.quantile(draws,(.025,.975)),want['interval'],rtol=0,atol=1e-10)
        assert math.isclose(mean(float(r['jpeg_confidence']) for r in rows),want['confidence'],abs_tol=1e-10)
        if edge:
            assert math.isclose(mean(edge),want['edge64_delta'],abs_tol=1e-10)
        else:
            assert want['edge64_delta'] is None
        print(f'{model:7} {group:15} {mean(delta):+.4f} dB  {want["positive"]}/24 improved')
    print('PASS: 360 paired measurements match the archived summaries')


if __name__=='__main__':
    main()
