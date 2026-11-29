"""Run 01C checks on synthetic features or the A/B startup artifacts."""

import argparse
import csv
from hashlib import sha256
import importlib.util
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from condition import LABEL_ORDER, ConditionBlock, forward_espcn


ROOT = Path(__file__).resolve().parent
PARAMETERS = 2210
EXPECTED_LABELS = {'clean': [0, 0], 'blur': [1, 0], 'jpeg': [0, 1], 'mixed': [1, 1]}


def verify_block(modes):
    feature2 = torch.randn(4, 64, 48, 48)
    feature3 = torch.randn(4, 32, 48, 48)
    labels = torch.tensor(list(EXPECTED_LABELS.values()), dtype=torch.float32)
    block = ConditionBlock()
    parameters = sum(parameter.numel() for parameter in block.parameters())
    if parameters != PARAMETERS:
        raise ValueError(f'Expected {PARAMETERS} added parameters, observed {parameters}')

    stats = {}
    for name, mode in modes.items():
        output = block(feature2, feature3, mode)
        torch.testing.assert_close(output.modulated, feature3, rtol=0, atol=0)
        expected = torch.full_like(labels, 0.5) if name == 'B2' else output.probabilities
        torch.testing.assert_close(output.condition, expected, rtol=0, atol=0)
        loss = F.binary_cross_entropy_with_logits(output.logits, labels)
        gradient = torch.autograd.grad(loss, block.head[-1].weight)[0].abs().sum().item()
        if not torch.isfinite(loss) or not gradient > 0:
            raise ValueError(f'{name}: auxiliary loss did not produce a usable head gradient')
        stats[name] = {'bce': loss.item(), 'head_gradient_l1': gradient}

    # Open one path deterministically to test conditioning away from zero initialization.
    with torch.no_grad():
        block.affine[0].weight.zero_()
        block.affine[0].bias.zero_()
        block.affine[0].weight[0, 0] = 1
        block.affine[-1].weight[32, 0] = 1

    constant = block(feature2, feature3, modes['B2'])
    predicted = block(feature2, feature3, modes['B3'])
    difference = (predicted.modulated - constant.modulated).abs().max().item()
    recon = predicted.modulated.square().mean()
    head_gradient, affine_gradient = torch.autograd.grad(
        recon, (block.head[-1].weight, block.affine[-1].weight), allow_unused=True,
    )
    if difference <= 1e-6 or head_gradient is not None or not affine_gradient.abs().sum().item() > 0:
        raise ValueError('Expected condition influence, a detached head and usable affine gradients')

    buffer = BytesIO()
    torch.save(block.state_dict(), buffer)
    buffer.seek(0)
    restored = ConditionBlock()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(feature2, feature3, modes['B3']).modulated,
                                   predicted.modulated, rtol=0, atol=0)
    return dict(added_parameters=parameters, initial_identity=True, modes=stats,
                controlled_max_difference=difference, reconstruction_head_detached=True,
                reconstruction_affine_gradient_present=True, state_dict_roundtrip=True)


def load_batch(samples):
    import numpy as np
    from PIL import Image

    def read_y(bundle, name):
        with bundle.open(name) as source, Image.open(source) as image:
            plane = np.asarray(image.convert('YCbCr').getchannel(0), dtype=np.float32) / 255
        return torch.from_numpy(plane)[None]

    with ZipFile(samples) as bundle:
        with TextIOWrapper(bundle.open('samples.csv'), encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        labels = [[int(row[key]) for key in LABEL_ORDER] for row in rows]
        if not rows or {row['group'] for row in rows} != set(EXPECTED_LABELS) or any(
            row['split'] != 'startup' or label != EXPECTED_LABELS[row['group']]
            for row, label in zip(rows, labels)
        ):
            raise ValueError('Expected the B startup split and four matching [blur, jpeg] label pairs')
        lr = torch.stack([read_y(bundle, row['lr_path']) for row in rows])
        hr = torch.stack([read_y(bundle, row['hr_path']) for row in rows])
    return lr, hr, torch.tensor(labels, dtype=torch.float32)


def verify_startup(baseline, samples, config, modes):
    spec = importlib.util.spec_from_file_location('espcn_from_a', baseline)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lr, hr, labels = load_batch(samples)
    model = module.Net(config['scale'])
    block = ConditionBlock()
    with torch.no_grad():
        base_sr = model(lr)
    if base_sr.shape != hr.shape:
        raise ValueError('Baseline output does not match the B targets')
    results = {}
    for name, mode in modes.items():
        model.zero_grad(set_to_none=True)
        block.zero_grad(set_to_none=True)
        sr, auxiliary = forward_espcn(model, block, lr, mode)
        torch.testing.assert_close(sr, base_sr, rtol=0, atol=0)
        l1 = F.l1_loss(sr, hr)
        bce = F.binary_cross_entropy_with_logits(auxiliary.logits, labels)
        total = l1 + config['auxiliary_weight'] * bce
        if not torch.isfinite(total):
            raise ValueError(f'{name}: nonfinite joint loss')
        total.backward()
        gradients = (model.conv4.weight.grad, block.affine[-1].weight.grad, block.head[-1].weight.grad)
        if any(grad is None or not torch.isfinite(grad).all() or not grad.abs().sum().item() > 0
               for grad in gradients):
            raise ValueError(f'{name}: missing usable gradient in the backbone, affine or prediction head')
        results[name] = dict(l1=l1.item(), bce=bce.item(), combined=total.item())
    return dict(pairs=len(lr), lr_shape=list(lr.shape), sr_shape=list(base_sr.shape),
                backbone_parameters=sum(p.numel() for p in model.parameters()),
                conditioned_parameters=sum(p.numel() for p in model.parameters()) + PARAMETERS,
                baseline_sha256=sha256(baseline.read_bytes()).hexdigest(),
                samples_sha256=sha256(samples.read_bytes()).hexdigest(),
                both_modes_match_unmodulated_sr_initially=True, modes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-model', type=Path, help="A branch's trusted pinned model.py")
    parser.add_argument('--samples', type=Path, help="B branch's B_first_round_samples.zip")
    parser.add_argument('--output', type=Path, help='Optional path for JSON evidence')
    args = parser.parse_args()
    if (args.baseline_model is None) != (args.samples is None):
        parser.error('--baseline-model and --samples must be provided together')
    config = json.loads((ROOT / 'variants.json').read_text(encoding='utf-8'))
    modes = {name: entry['condition_mode'] for name, entry in config['variants'].items()}
    if config['label_order'] != list(LABEL_ORDER) or modes != {'B2': 'constant', 'B3': 'predicted'}:
        raise ValueError('The configurations disagree with the conditioning contract')

    torch.set_num_threads(2)
    torch.manual_seed(100)
    report = dict(status='passed', scope='01C smoke', seed=100, device='cpu',
                  python=sys.version.split()[0], torch=str(torch.__version__),
                  label_order=list(LABEL_ORDER), checks=verify_block(modes))
    if args.baseline_model:
        report['startup_ab'] = verify_startup(args.baseline_model, args.samples, config, modes)
    rendered = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')


if __name__ == '__main__':
    main()
