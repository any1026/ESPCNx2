"""JPEG grid-aligned controls and an adaptive luminance prefilter."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor


METHODS = ('base', 'jump', 'slope', 'shifted', 'adaptive')


class Grid(NamedTuple):
    phase: tuple[int, int]
    confidence: tuple[float, float]


@dataclass(frozen=True)
class Routing:
    fixed_phase: tuple[int, int]
    adaptive_grid: Grid
    strength: float
    phase_source: str


def slope_excess(image: Tensor) -> Tensor:
    left = image[..., 1:-2] - image[..., :-3]
    jump = image[..., 2:-1] - image[..., 1:-2]
    right = image[..., 3:] - image[..., 2:-1]
    return jump - (left + right) / 2


def estimate_axis(image: Tensor) -> tuple[int, float]:
    if image.shape[-1] < 35:
        return 0, 0.0
    # Use an equal number of columns per phase. Cap the contribution of strong edges.
    excess = slope_excess(image).abs().clamp_max(16 / 255)
    width = excess.shape[-1] - excess.shape[-1] % 8
    scores = excess[..., :width].reshape(-1, 8).mean(dim=0)
    top, indices = scores.topk(2)
    separation, contrast = ((top[0] - top[1]) * 255, (top[0] - scores.median()) * 255)
    confidence = ((separation - 0.25) / 0.75).clamp(0, 1) * ((contrast - 0.5) / 2).clamp(0, 1)
    return (int(indices[0]) + 2) % 8, float(confidence)


def quality_strength(table: tuple[int, ...] | None) -> float:
    if table is None:
        return 0.5
    # Low-order luminance coefficients in the natural 8x8 table order.
    average = sum(table[i] for i in (0, 1, 2, 8, 9, 16)) / 6
    return max(0.0, min(1.0, (average - 6) / 18))


def select_routing(image: Tensor, jpeg: bool, table: tuple[int, ...] | None,
                   phase: tuple[int, int] | None) -> Routing:
    if phase is not None or jpeg:
        known = phase if phase is not None else (0, 0)
        return Routing(known, Grid(known, (1.0, 1.0)), quality_strength(table),
                       'explicit' if phase is not None else 'jpeg')

    px, cx = estimate_axis(image)
    py, cy = estimate_axis(image.transpose(-1, -2))
    return Routing((0, 0), Grid((px, py), (cx, cy)), quality_strength(table), 'estimated')


def column_updates(image: Tensor, phase: int, remove_slope: bool, strength: float) -> Tensor:
    first = 2 + (phase - 2) % 8
    columns = torch.arange(first, max(first, image.shape[-1] - 1), 8, device=image.device)
    left = image[..., columns - 1] - image[..., columns - 2]
    right = image[..., columns + 1] - image[..., columns]
    jump = image[..., columns] - image[..., columns - 1]
    error = jump - (left + right) / 2 if remove_slope else jump
    gradient = torch.maximum(left.abs(), right.abs())
    shift = error.clamp(-8 / 255, 8 / 255) * (1 / (1 + gradient / (6 / 255))) / 3
    update = torch.zeros_like(image)
    update[..., columns - 1] = shift * strength
    update[..., columns] = -shift * strength
    return update


def apply_filter(image: Tensor, method: str, routing: Routing) -> Tensor:
    if method == 'base':
        return image
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    phase, strength = routing.fixed_phase, (1.0, 1.0)
    if method == 'shifted':
        phase = tuple((p + 4) % 8 for p in phase)
    elif method == 'adaptive':
        phase = routing.adaptive_grid.phase
        strength = tuple(routing.strength * c for c in routing.adaptive_grid.confidence)
        if strength == (0.0, 0.0):
            return image

    dx = column_updates(image, phase[0], method != 'jump', strength[0])
    dy = column_updates(image.transpose(-1, -2), phase[1], method != 'jump', strength[1])
    return (image + (dx + dy.transpose(-1, -2))).clamp(0, 1)
