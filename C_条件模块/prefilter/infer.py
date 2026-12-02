"""Run the same frozen ESPCN x2 with five JPEG prefilter treatments."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from operators import METHODS, apply_filter, select_routing
from vendor.espcn_upstream import Net


def load_model(path, device):
    payload = path.read_bytes()
    checkpoint = torch.load(BytesIO(payload), map_location='cpu', weights_only=True)
    if 'models' in checkpoint:
        state = {name.removeprefix('base.'): value for name, value in checkpoint['models']['base'].items()}
    else:
        state = checkpoint.get('model', checkpoint)
    model = Net(2)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.to(device).eval(), sha256(payload).hexdigest()


def luminance(image, device):
    plane = np.asarray(image.convert('YCbCr').getchannel(0), dtype=np.float32) / 255
    return torch.from_numpy(plane)[None, None].to(device)


def input_info(image, device, phase=None):
    jpeg = image.format == 'JPEG'
    quantization = getattr(image, 'quantization', {})
    components = getattr(image, 'layer', [])
    table = quantization.get(components[0][3] if components else 0) if jpeg else None
    plane = luminance(image, device)
    return plane, select_routing(plane, jpeg, tuple(table) if table else None, phase)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run_method(model, low, method, routing):
    synchronize(low.device)
    start = perf_counter()
    adjusted = apply_filter(low, method, routing)
    output = model(adjusted)
    synchronize(low.device)
    return output, 1000 * (perf_counter() - start)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def phase_arg(raw):
    try:
        values = tuple(int(x) for x in raw.split(','))
    except ValueError:
        values = ()
    if len(values) != 2 or any(not 0 <= x < 8 for x in values):
        raise argparse.ArgumentTypeError('Phase must be X,Y with each value between 0 and 7')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=('all', *METHODS), default='all')
    parser.add_argument('--phase', type=phase_arg, help='Local x,y position of the JPEG block boundary modulo 8')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model, weight_hash = load_model(args.weights, device)
    payload = args.input.read_bytes()
    started = perf_counter()
    with Image.open(BytesIO(payload)) as image:
        low, routing = input_info(image, device, args.phase)
    synchronize(device)
    input_ms = 1000 * (perf_counter() - started)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for method in METHODS if args.method == 'all' else (args.method,):
        sr, elapsed = run_method(model, low, method, routing)
        if not torch.isfinite(sr).all():
            raise ValueError(f'{method}: nonfinite output')
        pixels = sr[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
        Image.fromarray(pixels).save(args.output / f'{method}_y.png')
        reports[method] = {'file': f'{method}_y.png', 'prefilter_and_model_ms': elapsed}

    write_json(args.output / 'inference.json', dict(
        input_sha256=sha256(payload).hexdigest(), weights_sha256=weight_hash, lr_shape=list(low.shape),
        sr_shape=list(sr.shape), device=args.device, input_decode_and_routing_ms=input_ms,
        fixed_phase=routing.fixed_phase, adaptive_phase=routing.adaptive_grid.phase,
        confidence=routing.adaptive_grid.confidence, phase_source=routing.phase_source,
        strength=routing.strength, results=reports,
    ))


if __name__ == '__main__':
    main()
