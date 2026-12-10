"""Train only the cross-block network from native RGB crops and a frozen block model."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from restore import BLOCK_WEIGHTS, BlockNet, CrossBlock, before_cross, load_weights, luminance, seam_mask


QUALITIES = (15, 25, 45, 65, 85)


def jpeg_luminance(rgb, quality):
    stream = BytesIO()
    rgb.save(stream, format='JPEG', quality=quality, subsampling=2)
    stream.seek(0)
    with Image.open(stream) as jpeg:
        return luminance(jpeg), tuple(jpeg.quantization[0])


@torch.no_grad()
def training_pairs(crops, block, device):
    patches = np.load(crops, mmap_mode='r', allow_pickle=False)
    if patches.dtype != np.uint8 or patches.ndim != 4 or patches.shape[1:] != (64, 64, 3):
        raise ValueError('Training input must be a uint8 N×64×64×3 RGB NumPy array')
    truth = torch.empty(len(patches), 1, 64, 64, device=device)
    stages = torch.empty(len(QUALITIES), len(patches), 3, 64, 64, device=device)
    for start in range(0, len(patches), 64):
        images = [Image.fromarray(patch) for patch in patches[start:start + 64]]
        end = start + len(images)
        truth[start:end] = torch.stack([luminance(image) for image in images]).to(device)
        for slot, quality in enumerate(QUALITIES):
            views = [jpeg_luminance(image, quality) for image in images]
            decoded = torch.stack([view[0] for view in views]).to(device)
            stages[slot, start:end] = before_cross(decoded, quality, views[0][1], block)
    return stages, truth


def boundary_gradients(pixels):
    return (pixels[..., 8::8] - pixels[..., 7:-1:8], pixels[..., 8::8, :] - pixels[..., 7:-1:8, :])


def loss(pred, truth):
    mask = seam_mask(truth)
    pixel = ((pred - truth).abs() * mask).sum() / (mask.sum() * len(truth))
    gradient = sum(((actual - target).abs() * (1 + 1.5 * (target.abs() >= 32 / 255))).mean()
                   for actual, target in zip(boundary_gradients(pred), boundary_gradients(truth))) / 2
    return pixel + 0.35 * gradient


def batches(total, size, steps, seed):
    if total < size:
        raise ValueError('The number of degraded crops must be at least the batch size')
    rng = torch.Generator().manual_seed(seed)
    order = torch.empty(0, dtype=torch.int64)
    for _ in range(steps):
        if len(order) < size:
            order = torch.cat((order, torch.randperm(total, generator=rng)))
        yield order[:size]
        order = order[size:]


def train(args):
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    block = load_weights(BlockNet(), args.block_weights, device)
    stages, truth = training_pairs(args.rgb_crops, block, device)
    torch.manual_seed(args.seed)
    model = CrossBlock().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    qualities = torch.tensor(QUALITIES, dtype=torch.float32, device=device)
    total = len(QUALITIES) * len(truth)
    args.output.mkdir(parents=True, exist_ok=True)
    for step, index in enumerate(batches(total, args.batch, args.steps, args.seed), 1):
        index = index.to(device)
        slot, image = index // len(truth), index % len(truth)
        prediction = model(stages[slot, image], qualities[slot, None, None, None])
        objective = loss(prediction, truth[image])
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step % args.save_every == 0 or step == args.steps:
            torch.save(model.state_dict(), args.output / f'cross_block_{step:04d}.pt')
            print(f'{step}/{args.steps}: loss={float(objective.detach()):.6f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rgb_crops', type=Path, help='Native RGB crops as a uint8 N×64×64×3 .npy array')
    parser.add_argument('--block-weights', type=Path, default=BLOCK_WEIGHTS)
    parser.add_argument('--output', type=Path, default=Path('checkpoints'))
    parser.add_argument('--steps', type=int, default=9000)
    parser.add_argument('--save-every', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seed', type=int, default=102)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    if min(args.steps, args.save_every, args.batch) < 1:
        parser.error('--steps, --save-every and --batch must be positive')
    train(args)
