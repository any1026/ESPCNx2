"""Native-resolution, grid-aligned JPEG restoration and optional ESPCN B1 inference."""

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


WEIGHTS = Path(__file__).resolve().parent / 'weights'
BLOCK_WEIGHTS = WEIGHTS / 'block_1000.pt'
CROSS_WEIGHTS = WEIGHTS / 'cross_block_9000.pt'


class BlockNet(nn.Sequential):
    """Restore each 8x8 tile independently with a tapered, zero-mean residual."""

    def __init__(self):
        super().__init__(nn.Conv2d(2, 16, 3, padding=1, padding_mode='replicate'), nn.LeakyReLU(0.1),
                         nn.Conv2d(16, 16, 3, padding=1, padding_mode='replicate'), nn.LeakyReLU(0.1),
                         nn.Conv2d(16, 1, 3, padding=1, padding_mode='replicate'))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def forward(self, patches, severity):
        features = torch.cat((2 * patches - 1, severity.expand_as(patches)), dim=1)
        residual = super().forward(features) / 8
        ramp = patches.new_tensor([0.35, 0.75, 1, 1, 1, 1, 0.75, 0.35])
        weight = torch.minimum(ramp[None, :], ramp[:, None])
        center = (residual * weight).sum(dim=(-2, -1), keepdim=True) / weight.sum()
        return (patches + weight * (residual - center)).clamp(0, 1)


def restore_blocks(image, quality, model):
    batch, channels, height, width = image.shape
    padded = F.pad(image, (0, -width % 8, 0, -height % 8), mode='replicate')
    rows, cols = padded.shape[-2] // 8, padded.shape[-1] // 8
    grid = padded.reshape(batch, channels, rows, 8, cols, 8).permute(0, 2, 4, 1, 3, 5)
    blocks = grid.reshape(-1, channels, 8, 8)
    severity = image.new_tensor((100 - quality) / 100)
    restored = model(blocks, severity).reshape(batch, rows, cols, channels, 8, 8)
    arranged = restored.permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, rows * 8, cols * 8)
    return arranged[..., :height, :width].contiguous()


def seam_updates(image, strength):
    positions = torch.arange(8, max(8, image.shape[-1] - 1), 8, device=image.device)
    left = image[..., positions - 1] - image[..., positions - 2]
    right = image[..., positions + 1] - image[..., positions]
    jump = image[..., positions] - image[..., positions - 1]
    excess = jump - (left + right) / 2
    gradient = torch.maximum(left.abs(), right.abs())
    shift = excess.clamp(-8 / 255, 8 / 255) * (1 / (1 + gradient / (6 / 255))) / 3
    update = torch.zeros_like(image)
    update[..., positions - 1] = shift * strength
    update[..., positions] = -shift * strength
    return update


def deblock(image, table):
    # The aligned variant of the project's adaptive luminance prefilter.
    average = sum(table[i] for i in (0, 1, 2, 8, 9, 16)) / 6
    strength = max(0.0, min(1.0, (average - 6) / 18))
    if strength == 0:
        return image
    horizontal = seam_updates(image, strength)
    vertical = seam_updates(image.transpose(-1, -2), strength).transpose(-1, -2)
    return (image + (horizontal + vertical)).clamp(0, 1)


def seam_mask(pixels):
    def axis(length):
        position = torch.arange(length, device=pixels.device)
        phase = position % 8
        left = (position >= 8) & (phase < 2)
        right = (position - phase + 8 < length) & (phase >= 6)
        return (left | right).to(pixels.dtype) * torch.where((phase == 0) | (phase == 7), 1., .5)

    height, width = pixels.shape[-2:]
    return torch.maximum(axis(height)[:, None], axis(width)[None, :])[None, None]


class CrossBlock(nn.Module):
    """Correct the remaining transitions using context across the grid."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(5, 16, 5, padding=2), nn.LeakyReLU(0.1),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.LeakyReLU(0.1),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.LeakyReLU(0.1),
                                    nn.Conv2d(16, 1, 3, padding=1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, stages, quality):
        jpeg, blocks, deblocked = stages.split(1, dim=1)
        mask = seam_mask(deblocked).expand_as(deblocked)
        severity = ((100 - quality) / 100).expand_as(deblocked)
        features = torch.cat((2 * deblocked - 1, 8 * (blocks - jpeg), 8 * (deblocked - blocks),
                              mask, severity), dim=1)
        residual = (self.layers(features) / 8).clamp(-20 / 255, 20 / 255)
        return (deblocked + mask * residual).clamp(0, 1)


def before_cross(image, quality, table, block):
    restored = restore_blocks(image, quality, block)
    return torch.cat((image, restored, deblock(restored, table)), dim=1)


def tiled(model, pixels, scale, halo, tile=512):
    height, width = pixels.shape[-2:]
    output = pixels.new_empty(1, 1, height * scale, width * scale)
    for y in range(0, height, tile):
        end_y, top, bottom = min(y + tile, height), max(0, y - halo), min(height, y + tile + halo)
        for x in range(0, width, tile):
            end_x, left, right = min(x + tile, width), max(0, x - halo), min(width, x + tile + halo)
            prediction = model(pixels[..., top:bottom, left:right].contiguous())
            output[..., y*scale:end_y*scale, x*scale:end_x*scale] = prediction[
                ..., (y-top)*scale:(end_y-top)*scale, (x-left)*scale:(end_x-left)*scale]
    return output


def load_weights(model, path, device):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval().requires_grad_(False)


class JPEGRestorer:
    def __init__(self, device='cpu', block_weights=BLOCK_WEIGHTS, cross_weights=CROSS_WEIGHTS):
        self.block = load_weights(BlockNet(), block_weights, device)
        self.cross = load_weights(CrossBlock(), cross_weights, device)

    @torch.inference_mode()
    def __call__(self, pixels, quality, table):
        """Process a complete JPEG luminance image, shape (1, 1, H, W), in [0, 1]."""
        if pixels.shape[:2] != (1, 1) or pixels.ndim != 4 or not pixels.is_floating_point():
            raise ValueError('Expected a floating-point single-image BCHW luminance tensor')
        if not 1 <= quality <= 100 or len(table) != 64:
            raise ValueError('Provide a JPEG quality in 1..100 and a 64-entry luminance quantization table')
        stages = before_cross(pixels, quality, table, self.block)
        factor = pixels.new_tensor(quality)
        # The tile and halo are multiples of eight, preserving the grid phase inside each tile.
        return tiled(lambda chunk: self.cross(chunk, factor), stages, 1, 16)


def luminance(rgb):
    values = np.asarray(rgb.convert('YCbCr').getchannel(0), dtype=np.float32) / 255
    return torch.from_numpy(values)[None]


def compose_rgb(rgb, y):
    old_y = np.asarray(rgb.convert('YCbCr').getchannel(0), dtype=np.int16)
    new_y = y[0, 0].clamp(0, 1).mul(255).round().short().cpu().numpy()
    output = np.asarray(rgb, dtype=np.int16) + (new_y - old_y)[..., None]
    return Image.fromarray(output.clip(0, 255).astype(np.uint8))


def load_b1(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['models']['base'] if 'models' in checkpoint else checkpoint.get('model', checkpoint)
    model = nn.Sequential(OrderedDict([
        ('conv1', nn.Conv2d(1, 64, 5, padding=2)), ('relu1', nn.ReLU()),
        ('conv2', nn.Conv2d(64, 64, 3, padding=1)), ('relu2', nn.ReLU()),
        ('conv3', nn.Conv2d(64, 32, 3, padding=1)), ('relu3', nn.ReLU()),
        ('conv4', nn.Conv2d(32, 4, 3, padding=1)), ('pixel_shuffle', nn.PixelShuffle(2)),
    ]))
    model.load_state_dict({key.removeprefix('base.'): value for key, value in state.items()})
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def run(args):
    with Image.open(args.jpeg) as source:
        if source.format != 'JPEG' or 0 not in (getattr(source, 'quantization', None) or {}):
            raise ValueError('Use a JPEG file with a luminance quantization table')
        table = tuple(source.quantization[0])
        rgb = source.convert('RGB')
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    restorer = JPEGRestorer(device, args.block_weights, args.cross_weights)
    restored = restorer(luminance(rgb)[None].to(device), args.quality, table)
    args.output.mkdir(parents=True, exist_ok=True)
    compose_rgb(rgb, restored).save(args.output / 'restored.png')
    if args.b1_weights:
        doubled = tiled(load_b1(args.b1_weights, device), restored, 2, 5)
        color = rgb.resize((rgb.width * 2, rgb.height * 2), Image.Resampling.BICUBIC)
        large = compose_rgb(color, doubled)
        large.save(args.output / 'b1_x2.png')
        large.resize(rgb.size, Image.Resampling.BICUBIC).save(args.output / 'b1_returned.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jpeg', type=Path)
    parser.add_argument('--quality', type=int, required=True, help='JPEG encoding quality used to condition both networks')
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--block-weights', type=Path, default=BLOCK_WEIGHTS)
    parser.add_argument('--cross-weights', type=Path, default=CROSS_WEIGHTS)
    parser.add_argument('--b1-weights', type=Path, help='Optional trained ESPCN B1 checkpoint')
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    if not 1 <= args.quality <= 100:
        parser.error('--quality must be in 1..100')
    run(args)
