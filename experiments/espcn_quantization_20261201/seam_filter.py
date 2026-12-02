"""Zero-parameter preprocessing for a decoded JPEG luminance plane."""

import torch


def _column_updates(luminance: torch.Tensor, phase: int) -> torch.Tensor:
    first = 2 + (phase - 2) % 8
    columns = torch.arange(first, max(first, luminance.shape[-1] - 1), 8, device=luminance.device)
    left_gradient = luminance[..., columns - 1] - luminance[..., columns - 2]
    right_gradient = luminance[..., columns + 1] - luminance[..., columns]
    jump = luminance[..., columns] - luminance[..., columns - 1]
    excess = (jump - (left_gradient + right_gradient) / 2).clamp(-8 / 255, 8 / 255)
    local_gradient = torch.maximum(left_gradient.abs(), right_gradient.abs())
    shift = excess * (1 / (1 + local_gradient / (6 / 255))) / 3
    update = torch.zeros_like(luminance)
    update[..., columns - 1] = shift
    update[..., columns] = -shift
    return update


def correct_jpeg_seams(luminance: torch.Tensor, phase: tuple[int, int] = (0, 0)) -> torch.Tensor:
    """Correct an H×W float luminance plane or a batch of planes in [0, 1].

    Each phase is the local column or row index of the first pixel in a JPEG block,
    modulo 8. Set phase to (0, 0) for a complete, uncropped decoded JPEG.
    """
    phase_x, phase_y = phase
    columns = _column_updates(luminance, phase_x)
    rows = _column_updates(luminance.transpose(-1, -2), phase_y).transpose(-1, -2)
    return (luminance + (columns + rows)).clamp(0, 1)
