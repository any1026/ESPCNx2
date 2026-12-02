"""Verify filter invariants, archived weights, x2 inference and equal controls."""

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image
import torch

from infer import input_info, load_model, run_method
from operators import METHODS, apply_filter, estimate_axis, select_routing


def old_axis(image, phase):
    result = torch.zeros_like(image)
    for j in range(2 + (phase - 2) % 8, image.shape[-1] - 1, 8):
        a, b, c, d = (image[..., k] for k in range(j-2, j+2))
        left, right = b-a, d-c
        excess = ((c-b) - (left+right)/2).clamp(-8/255, 8/255)
        shift = excess * (1 / (1 + torch.maximum(left.abs(), right.abs()) / (6/255))) / 3
        result[..., j-1], result[..., j] = shift, -shift
    return result


def check(device, path, image_path=None):
    torch.manual_seed(100)
    pixels = torch.rand((1, 1, 39, 55), device=device)
    for p in ((0, 0), (5, 3), (1, 7)):
        route = select_routing(pixels, True, None, p)
        for method, shift in (('slope', 0), ('shifted', 4)):
            x, y = ((v+shift) % 8 for v in p)
            expected = (pixels + (old_axis(pixels, x) + old_axis(pixels.transpose(-1, -2), y)
                                  .transpose(-1, -2))).clamp(0, 1)
            torch.testing.assert_close(apply_filter(pixels, method, route), expected, rtol=0, atol=0)
    ramp = (torch.arange(55, device=device) / 255).expand(39, -1)
    route = select_routing(ramp, True, None, None)
    torch.testing.assert_close(apply_filter(ramp, 'slope', route), ramp)
    assert not torch.equal(apply_filter(ramp, 'jump', route), ramp)
    stair = ((torch.arange(83, device=device) + 3) // 8 * (12 / 255)).expand(47, -1)
    assert estimate_axis(stair) == (5, 1.0)
    flat = torch.full((1, 1, 53, 63), 0.5, device=device)
    torch.testing.assert_close(apply_filter(flat, 'adaptive', select_routing(flat, False, None, None)), flat)

    model, fingerprint = load_model(path, device)
    strong, weak = [], []
    if image_path is not None:
        with Image.open(image_path) as image:
            fixture = image.convert('RGB')
    else:
        fixture = Image.fromarray((pixels[0, 0] * 255).byte().cpu().numpy()).convert('RGB')
    for quality, result in ((25, strong), (95, weak)):
        buffer = BytesIO()
        fixture.save(buffer, format='JPEG', quality=quality)
        with Image.open(buffer) as jpeg:
            low, routing = input_info(jpeg, device)
        result.append(routing.strength)
        for method in METHODS:
            sr, ms = run_method(model, low, method, routing)
            assert sr.shape[-2:] == tuple(2*x for x in low.shape[-2:])
            assert torch.isfinite(sr).all() and ms >= 0
            if method == 'base':
                with torch.inference_mode():
                    torch.testing.assert_close(sr, model(low), rtol=0, atol=0)
    assert strong[0] > weak[0] == 0.0
    print(f'PASS {device}: five methods, archived slope parity, phase scoring, JPEG gate, x2; {fingerprint}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    check(torch.device(args.device), args.weights, args.input)
