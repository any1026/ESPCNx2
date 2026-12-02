"""Aligned DIV2K four-view crops and synthetic degradation recipes."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter
import torch

from baseline_common import y_tensor


SPLITS = {"train": (1, 800), "dev": (801, 820), "test": (821, 900)}
GROUPS = ("clean", "blur", "jpeg", "mixed")
LABELS = torch.tensor(((0, 0), (1, 0), (0, 1), (1, 1)), dtype=torch.float32)
RECIPE = {"sigma": [0.4, 1.2], "jpeg_q": [45, 85], "subsampling": 2}


def read_hash(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, record):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def source_images(root, split, subset):
    first, last = SPLITS[split]
    folder = "DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR"
    nested = root / folder
    paths = [nested / f"{index:04d}.png" for index in range(first, last + 1)]
    paths = [p if p.is_file() else root / p.name for p in paths]
    missing = [p.name for p in paths if not p.is_file()]
    if missing and not subset:
        raise ValueError(f"{split}: missing {len(missing)} expected images, starting at {missing[:5]}")
    found = [p for p in paths if p.is_file()]
    if not found:
        raise ValueError(f"{split}: no source images in the expected range")
    return found


def prepare(root, cache, split, crops, subset):
    chosen = source_images(root, split, subset)
    cache.mkdir(parents=True, exist_ok=True)
    prefix = cache / split
    path = prefix.with_suffix(".npy")
    staging = prefix.with_suffix(".npy.part")
    array = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8,
                                      shape=(len(chosen) * crops, 128, 128, 3))
    records = []
    seen = set()
    for source in chosen:
        raw = source.read_bytes()
        fingerprint = sha256(raw).hexdigest()
        if fingerprint in seen:
            raise ValueError(f"Duplicate source bytes: {source.name}")
        seen.add(fingerprint)
        image_id = int(source.stem)
        rng = random.Random(21987 + image_id)
        with Image.open(BytesIO(raw)) as image:
            if min(image.size) < 128:
                raise ValueError(f"Source smaller than 128×128: {source}")
            positions = set()
            while len(positions) < crops:
                if crops > (image.width - 127) * (image.height - 127):
                    raise ValueError(f"Too many unique crops requested from {source.name}")
                left = rng.randrange(image.width - 127)
                top = rng.randrange(image.height - 127)
                if (left, top) in positions:
                    continue
                positions.add((left, top))
                context = image.crop((left, top, left + 128, top + 128)).convert("RGB")
                array[len(records)] = np.asarray(context)
                records.append({"image": image_id, "source_sha256": fingerprint,
                                "left": left, "top": top})
    array.flush()
    del array
    context_sha = read_hash(staging)
    staging.replace(path)
    manifest = {"split": split, "sources": len(chosen), "crops_per_source": crops,
                "complete_split": len(chosen) == (SPLITS[split][1] - SPLITS[split][0] + 1),
                "contexts_sha256": context_sha, "records": records}
    atomic_json(prefix.with_suffix(".json"), manifest)
    return manifest


def load_cache(root, split):
    path = root / f"{split}.npy"
    meta = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if meta["split"] != split or array.shape != (len(meta["records"]), 128, 128, 3):
        raise ValueError(f"Prepared {split} cache does not match its manifest")
    if array.dtype != np.uint8 or read_hash(path) != meta["contexts_sha256"]:
        raise ValueError(f"Prepared {split} image cache failed integrity checks")
    source_ids = {r["image"] for r in meta["records"]}
    if len(source_ids) != meta["sources"] or not all(SPLITS[split][0] <= s <= SPLITS[split][1] for s in source_ids):
        raise ValueError(f"Prepared {split} cache contains unexpected image IDs")
    return array, meta


def guard_splits(*manifests):
    already_seen = set()
    for meta in manifests:
        hashes = {r["source_sha256"] for r in meta["records"]}
        if already_seen.intersection(hashes):
            raise ValueError("Identical original PNG bytes appear in different splits")
        already_seen.update(hashes)


def jpeg_roundtrip(rgb, quality):
    with BytesIO() as stream:
        rgb.save(stream, format="JPEG", quality=quality, subsampling=RECIPE["subsampling"])
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.convert("RGB")


def paired_views(pixels, sigma, quality):
    context = Image.fromarray(pixels)
    clean = context.resize((64, 64), Image.Resampling.BICUBIC)
    blurred = context.filter(ImageFilter.GaussianBlur(sigma)).resize((64, 64), Image.Resampling.BICUBIC)
    views = (clean, blurred, jpeg_roundtrip(clean, quality), jpeg_roundtrip(blurred, quality))
    low = torch.stack([y_tensor(im.crop((8, 8, 56, 56))) for im in views])
    high = y_tensor(context.crop((16, 16, 112, 112)))
    # The JPEG-only target is its exact encoder input. The mixed target preserves the same blur.
    without_jpeg = low[[0, 1, 0, 1]]
    return low, high, without_jpeg


def paired_batch(contexts, indices, rng):
    settings = [(rng.uniform(*RECIPE["sigma"]), rng.randint(*RECIPE["jpeg_q"])) for _ in indices]
    patches = [paired_views(contexts[index], *recipe) for index, recipe in zip(indices, settings)]
    low, high, without_jpeg = zip(*patches)
    return (torch.cat(low), torch.stack(high).repeat_interleave(len(GROUPS), dim=0),
            torch.cat(without_jpeg), LABELS.repeat(len(indices), 1), settings)
