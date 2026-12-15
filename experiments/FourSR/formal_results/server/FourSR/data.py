"""Deterministic CPU input pipeline for single-frame x2 super-resolution."""
from __future__ import annotations

import hashlib
import random
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch


def _exists(paths: list[Path]) -> list[Path]:
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing source image: {p}")
    return paths


def _div(root: Path, start: int, count: int) -> list[Path]:
    folder = "DIV2K_train_HR" if start <= 800 else "DIV2K_valid_HR"
    base = Path(root)
    if base.name != folder:
        base = base / folder
    return _exists([base / f"{i:04d}.png" for i in range(start, start + count)])


def _ids(file: Path) -> set[str]:
    data = set()
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        seq = line.strip().replace(chr(92), "/").strip("/")
        if not seq:
            continue
        parts = seq.split("/")
        if len(parts) != 2 or any(x in {"", ".", ".."} or ":" in x for x in parts):
            raise ValueError(f"Expected folder/clip in {file}, got {line!r}")
        data.add(seq)
    if not data:
        raise ValueError(f"Empty Vimeo split: {file}")
    return data


def _vimeo(root: Path, train: bool, limit: int) -> list[Path]:
    base = Path(root)
    # Do not pool the two editions. The same video may appear in both.
    prefix, middle = ("sep", "im4.png") if (base / "sep_trainlist.txt").is_file() else ("tri", "im2.png")
    train_ids = _ids(base / f"{prefix}_trainlist.txt")
    test_ids = _ids(base / f"{prefix}_testlist.txt")
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Vimeo train/test overlap: {len(overlap)} sequences, e.g. {min(overlap)}")
    ids = train_ids if train else test_ids
    if train and len(ids) < limit:
        raise ValueError(f"Expected {limit} distinct Vimeo training sequences, found {len(ids)}")
    # Stable relative IDs make selections independent of machine paths and line order.
    key = lambda s: hashlib.sha256(s.encode("utf-8")).digest()
    chosen = sorted(ids, key=key)[:limit or None]
    return _exists([base / "sequences" / seq / middle for seq in chosen])


def train_paths(div: Path, vimeo: Path | None, smoke=False) -> list[Path]:
    """DIV2K first, then the same number of optional Vimeo middle frames."""
    count = 4 if smoke else 800
    paths = _div(div, 1, count)
    if vimeo is not None:
        paths += _vimeo(vimeo, True, count)
    return paths


def test_paths(div: Path | None, vimeo: Path | None, split="dev", limit=0) -> list[Path]:
    """The 80-image 'test' split is the reused DIV2K validation subset."""
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if split == "vimeo":
        if vimeo is None:
            raise ValueError("Vimeo evaluation needs a Vimeo root")
        return _vimeo(vimeo, False, limit)
    if split not in ("dev", "test") or div is None:
        raise ValueError("Expected DIV2K root with split 'dev' or 'test', or split 'vimeo'")
    start, count = (801, 20) if split == "dev" else (821, 80)
    return _div(div, start, min(count, limit) if limit else count)


def _label(p: Path) -> str:
    if p.stem in ("im4", "im2"):
        return "/".join(p.parts[-3:])
    return p.stem


def _y8(image: Image.Image) -> torch.Tensor:
    y = image.convert("YCbCr").getchannel(0)
    return torch.from_numpy(np.array(y, dtype=np.uint8))[None]


def _degrade(rgb: Image.Image, sigma: float, q: int) -> Image.Image:
    if sigma:
        rgb = rgb.filter(ImageFilter.GaussianBlur(sigma))
    low = rgb.resize((rgb.width // 2, rgb.height // 2), Image.Resampling.BICUBIC)
    if not q:
        return low
    with BytesIO() as stream:
        low.save(stream, format="JPEG", quality=q, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.convert("RGB")


def full(path: Path, group: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return x, t as float32 CPU 1x1xHxW luminance, plus JPEG quality (0 = off)."""
    path = Path(path)
    label = _label(path)
    rng = random.Random(f"c-prefilter-100:{label}")
    sigma = rng.uniform(.4, 1.2)
    mixed_quality = rng.randint(45, 85)
    if label == "camera":
        sigma = .8
    if group in ("clean", "blur"):
        q = 0
    elif group == "mixed":
        q = mixed_quality
    elif group == "jpeg25":
        q = 25
    elif group in ("q15", "q25", "q45", "q65", "q80", "q85"):
        q = int(group[1:])
    else:
        raise ValueError(f"Unknown degradation group: {group!r}")
    if group in ("clean", "jpeg25"):
        sigma = 0.
    with Image.open(path) as im:
        target = im.crop((0, 0, im.width // 2 * 2, im.height // 2 * 2)).convert("RGB")
    low = _degrade(target, sigma, q)
    return _y8(low)[None].float() / 255, _y8(target)[None].float() / 255, q


def patches(path: Path, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Paired uint8 luminance crops: n x 1 x 64 x 64 and n x 1 x 128 x 128."""
    if n < 1:
        raise ValueError("n must be positive")
    path = Path(path)
    rng = random.Random(f"FourSR:{seed}:{_label(path)}")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    if min(rgb.size) < 128:
        raise ValueError(f"Image too small for a 128x128 crop: {path} {rgb.size}")
    low = torch.empty((n, 1, 64, 64), dtype=torch.uint8, device="cpu")
    high = torch.empty((n, 1, 128, 128), dtype=torch.uint8, device="cpu")
    qualities = []
    phase = rng.randrange(2)
    for i in range(n):
        x = rng.randint(0, rgb.width - 128)
        y = rng.randint(0, rgb.height - 128)
        crop = rgb.crop((x, y, x + 128, y + 128))
        q = 25 if (i + phase) % 2 == 0 else rng.randint(45, 85)
        low[i] = _y8(_degrade(crop, rng.uniform(.4, 1.2), q))
        high[i] = _y8(crop)
        qualities.append(q)
    return low, high, qualities
