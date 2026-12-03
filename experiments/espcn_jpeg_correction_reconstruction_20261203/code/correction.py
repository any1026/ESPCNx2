"""Reconstructed JPEG luminance corrector for a frozen ESPCN ×2.

The public experiment specifies signed LR residuals and 10,873 trainable
parameters. The four convolution layers, initialization and edge-loss weights
below are choices for this reconstruction. Inputs are floating-point Y planes
in [0, 1], with shape (batch, 1, height, width).
"""

from collections import OrderedDict

import torch
from torch import Tensor, nn


class Corrector(nn.Module):
    """Predict a signed LR correction. Initial predictions are exactly zero."""

    def __init__(self, variant="relu"):
        super().__init__()
        if variant not in ("relu", "scaled_leaky"):
            raise ValueError(f"Unknown corrector variant: {variant}")
        self.variant = variant
        activation = nn.ReLU if variant == "relu" else lambda: nn.LeakyReLU(0.1)
        self.layers = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            activation(),
            nn.Conv2d(24, 24, 3, padding=1),
            activation(),
            nn.Conv2d(24, 24, 3, padding=1),
            activation(),
            nn.Conv2d(24, 1, 3, padding=1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, lr: Tensor) -> Tensor:
        if self.variant == "scaled_leaky":
            # Keep gradients for negative features and predict small luminance residuals.
            return self.layers(2 * lr - 1) / 32
        return self.layers(lr)


def load_backbone(path, device) -> nn.Module:
    """Load a formal B1 or published multi-model checkpoint into a frozen ESPCN.

    This matches the conv1..conv4 layers of the project's PyTorch Examples
    ESPCN. Its inputs can still receive gradients while training the corrector.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "models" in checkpoint:
        state = checkpoint["models"]["base"]
    else:
        state = checkpoint.get("model", checkpoint)
    state = {key.removeprefix("base."): value for key, value in state.items()}
    model = nn.Sequential(OrderedDict([
        ("conv1", nn.Conv2d(1, 64, 5, padding=2)),
        ("relu1", nn.ReLU()),
        ("conv2", nn.Conv2d(64, 64, 3, padding=1)),
        ("relu2", nn.ReLU()),
        ("conv3", nn.Conv2d(64, 32, 3, padding=1)),
        ("relu3", nn.ReLU()),
        ("conv4", nn.Conv2d(32, 4, 3, padding=1)),
        ("pixel_shuffle", nn.PixelShuffle(2)),
    ]))
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).to(device).eval()


def _axis_confidence(image: Tensor) -> Tensor:
    """Batched version of estimate_axis in C_预处理_20261203/code/operators.py."""
    if image.size(-1) < 35:
        return image.new_zeros(image.size(0))
    left = image[..., 1:-2] - image[..., :-3]
    jump = image[..., 2:-1] - image[..., 1:-2]
    right = image[..., 3:] - image[..., 2:-1]
    excess = (jump - (left + right) / 2).abs().clamp_max(16 / 255)
    width = excess.size(-1) // 8 * 8
    scores = excess[..., :width].reshape(image.size(0), -1, 8).mean(dim=1)
    ordered = scores.sort(dim=1).values
    separation = (ordered[:, -1] - ordered[:, -2]) * 255
    # The published rule uses the lower median of the eight phase scores.
    contrast = (ordered[:, -1] - ordered[:, 3]) * 255
    return ((separation - 0.25) / 0.75).clamp(0, 1) * ((contrast - 0.5) / 2).clamp(0, 1)


@torch.no_grad()
def pixel_confidence(x: Tensor) -> Tensor:
    """Return the larger x/y score (B, 1, 1, 1) from decoded LR pixels alone."""
    if x.ndim != 4 or x.size(1) != 1 or not x.is_floating_point():
        raise ValueError("pixel_confidence expects a floating BCHW luminance tensor")
    pixels = x.float()
    horizontal = _axis_confidence(pixels)
    vertical = _axis_confidence(pixels.transpose(-2, -1))
    return torch.maximum(horizontal, vertical)[:, None, None, None]


def apply_correction(lr: Tensor, residual: Tensor, confidence=1.0) -> Tensor:
    """Add the gated signed residual to normalized decoded LR luminance."""
    return (lr + confidence * residual).clamp(0, 1)


EDGE_WEIGHTS = {"lt16": 0, "16_31": 1, "32_63": 2, "64_plus": 4}


def edge_error_bins(sr: Tensor, hr: Tensor, phase: Tensor) -> dict:
    """Sum gradient errors and count true block boundaries in four contrast bins.

    The dictionary maps lt16, 16_31, 32_63 and 64_plus to (sum, count)
    scalar tensors pooled across the batch. Sums use normalized-Y units.
    Phase is (B, 2), ordered [y, x]. Each entry is the local LR position of
    the first row/column of a JPEG block, modulo 8. Thus in ×2 HR, a right
    or lower neighbor at coordinate 2*phase modulo 16 starts a new block.
    Both gradient endpoints must lie inside the 2-pixel evaluation border.
    Supply unrounded SR to train, or quantized SR to match 8-bit evaluation.
    """
    if sr.shape != hr.shape or hr.ndim != 4 or hr.size(1) != 1:
        raise ValueError("sr and hr must be same-shape BCHW luminance tensors")
    if min(hr.shape[-2:]) < 6:
        raise ValueError("at least 6 HR pixels per axis are needed for the 2-pixel border")
    phase = torch.as_tensor(phase, device=hr.device)
    if phase.shape != (hr.size(0), 2) or phase.is_floating_point():
        raise ValueError("phase must be a (B, 2) integer array of LR block positions [y, x]")

    errors, contrasts, valid_positions = [], [], []
    for axis, origin in ((-1, phase[:, 1]), (-2, phase[:, 0])):
        target = hr[..., 2:-2, 2:-2].transpose(axis, -1)
        output = sr[..., 2:-2, 2:-2].transpose(axis, -1)
        length = target.size(-1) - 1
        # Index 0 in the cropped forward difference has right neighbor at HR coordinate 3.
        first = (2 * origin.long() - 3) % 16
        positions = first[:, None] + torch.arange(0, length, 16, device=hr.device)
        valid = positions < length
        index = positions.clamp_max(length - 1)[:, None, None, :].expand(-1, 1, target.size(-2), -1)
        hr_jump = target.gather(-1, index + 1) - target.gather(-1, index)
        sr_jump = output.gather(-1, index + 1) - output.gather(-1, index)
        errors.append((sr_jump - hr_jump).abs().flatten())
        # HR is 8-bit-normalized. Round the jump to recover its exact gray-level bin.
        contrasts.append((hr_jump.abs() * 255).round().flatten())
        valid_positions.append(valid[:, None, None, :].expand_as(hr_jump).reshape(-1))

    error = torch.cat(errors)
    contrast = torch.cat(contrasts)
    valid = torch.cat(valid_positions)
    result = {}
    for name, low, high in (("lt16", 0, 16), ("16_31", 16, 32),
                            ("32_63", 32, 64), ("64_plus", 64, 256)):
        mask = valid & (contrast >= low) & (contrast < high)
        result[name] = ((error * mask).sum(), mask.sum())
    return result


def edge_protection(sr: Tensor, hr: Tensor, phase: Tensor) -> Tensor:
    """Weighted HR cross-block gradient MAE, returning differentiable zero on flat patches."""
    bins = edge_error_bins(sr, hr, phase)
    total = sum(weight * bins[name][0] for name, weight in EDGE_WEIGHTS.items())
    count = sum(weight * bins[name][1] for name, weight in EDGE_WEIGHTS.items())
    return total / count.clamp_min(1)
