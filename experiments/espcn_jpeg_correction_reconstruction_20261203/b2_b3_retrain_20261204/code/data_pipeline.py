"""DIV2K patch data for the reconstructed JPEG corrector.

Prepare each split once, e.g. python data_pipeline.py prepare --images data
--cache cache --split train --reference train_fingerprints.json. For dev,
use dev_manifest.json as the reference. Older paired_data.py caches work too.
"""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset


SPLITS = {"train": range(1, 801), "dev": range(801, 821)}
TRAIN_GROUPS = ("clean", "blur", "jpeg", "mixed")
DEV_GROUPS = ("clean", "blur", "jpeg_q45_85", "jpeg_q25",
              "mixed_q45_85", "mixed_q25", "cropped_q25")
CONTEXT = 128
PATCH = 48
DEV_SEED = 90801


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(images, cache, split, crops=None, reference=None, allow_subset=False):
    """Build a read-only RGB context array. Publish its manifest only after validation."""
    images, cache = Path(images), Path(cache)
    crops = (16 if split == "train" else 4) if crops is None else crops
    if crops < 1:
        raise ValueError("crops per image must be positive")
    nested = images / ("DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR")
    directory = nested if nested.is_dir() else images
    paths = [directory / f"{i:04d}.png" for i in SPLITS[split]]
    missing = [p.name for p in paths if not p.is_file()]
    if missing and not allow_subset:
        raise FileNotFoundError(f"Missing {len(missing)} {split} originals, starting with {missing[:4]}")
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise FileNotFoundError(f"No DIV2K {split} originals in {directory}")
    pinned = json.loads(Path(reference).read_bytes()) if reference else None
    expected = {}
    if pinned is not None:
        if "images_sha256" in pinned:
            expected = pinned["images_sha256"]
        else:
            expected = {f"{r['image']:04d}.png": r["source_sha256"] for r in pinned["records"]}
        if set(expected) != {f"{i:04d}.png" for i in SPLITS[split]}:
            raise ValueError("Reference does not match the requested split")
    cache.mkdir(parents=True, exist_ok=True)
    records, digests = [], set()
    with TemporaryDirectory(dir=cache) as staging:
        staging = Path(staging)
        pixels_path = staging / "contexts.npy"
        pixels = np.lib.format.open_memmap(pixels_path, mode="w+", dtype="uint8",
                                           shape=(len(paths) * crops, CONTEXT, CONTEXT, 3))
        for path in paths:
            raw = path.read_bytes()
            fingerprint = sha256(raw).hexdigest()
            if fingerprint in digests or (expected and fingerprint != expected[path.name]):
                raise ValueError(f"Duplicate or mismatched source: {path}")
            digests.add(fingerprint)
            image_id = int(path.stem)
            # Match the existing project's DIV2K context origins, including their ordering.
            rng = random.Random(21987 + image_id)
            with Image.open(BytesIO(raw)) as image:
                nx, ny = image.width - CONTEXT + 1, image.height - CONTEXT + 1
                if min(nx, ny) < 1 or crops > nx * ny:
                    raise ValueError(f"Insufficient unique 128x128 contexts in {path}")
                used = set()
                while len(used) < crops:
                    left, top = rng.randrange(nx), rng.randrange(ny)
                    if (left, top) in used:
                        continue
                    used.add((left, top))
                    rgb = image.crop((left, top, left + CONTEXT, top + CONTEXT)).convert("RGB")
                    pixels[len(records)] = np.asarray(rgb)
                    records.append(dict(image=image_id, source_sha256=fingerprint, left=left, top=top))
        pixels.flush()
        del pixels
        digest = file_hash(pixels_path)
        if pinned and "contexts_sha256" in pinned and not missing:
            if records != pinned["records"] or digest != pinned["contexts_sha256"]:
                raise ValueError("Development coordinates or context bytes differ from reference")
        name = f"{split}.{digest}.npy"
        target = cache / name
        if not target.exists() or file_hash(target) != digest:
            pixels_path.replace(target)
        manifest = dict(split=split, sources=len(paths), crops_per_source=crops,
                        complete_split=not missing, contexts_sha256=digest,
                        contexts_file=name, records=records)
        staged = staging / "manifest.json"
        staged.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.replace(cache / f"{split}.json")
    return manifest


def luminance(rgb):
    values = np.asarray(rgb.convert("YCbCr").getchannel(0), dtype=np.float32) / 255.0
    return torch.from_numpy(values).unsqueeze(0)


class PatchDataset(Dataset):
    """Index-only randomness makes sample order insensitive to loader workers and restarts.

    Train indices in quartets share the source patch, blur radius and JPEG recipe.
    Pass an explicit training length for a multi-step run. Dev always enumerates
    the same seven views of every cached context for all training seeds.
    """

    def __init__(self, cache, split, seed=100, length=None):
        if split not in SPLITS:
            raise ValueError(f"Expected train or dev, got {split}")
        root = Path(cache)
        manifest = json.loads((root / f"{split}.json").read_bytes())
        self.records = manifest["records"]
        counts = Counter(row["image"] for row in self.records)
        if (manifest["split"] != split or not counts or len(counts) != manifest["sources"]
                or set(counts.values()) != {manifest["crops_per_source"]}
                or not set(counts).issubset(SPLITS[split])
                or (manifest["complete_split"] and set(counts) != set(SPLITS[split]))):
            raise ValueError(f"Invalid {split} cache manifest")
        self.path = root / manifest.get("contexts_file", f"{split}.npy")
        self.contexts_sha256 = manifest["contexts_sha256"]
        if file_hash(self.path) != self.contexts_sha256:
            raise ValueError(f"Context checksum mismatch: {self.path}")
        array = np.load(self.path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.uint8 or array.shape != (len(self.records), CONTEXT, CONTEXT, 3):
            raise ValueError(f"Invalid DIV2K context array shape or dtype in {self.path}")
        self._array = array
        self.split, self.seed = split, int(seed)
        self.crops_per_source = manifest["crops_per_source"]
        views = len(TRAIN_GROUPS) if split == "train" else len(DEV_GROUPS)
        self.length = len(self.records) * views
        if length is not None:
            if length < 1 or (split == "dev" and length != self.length):
                raise ValueError("Use a positive training length and the complete frozen dev set")
            self.length = int(length)

    def __len__(self):
        return self.length

    def __getstate__(self):
        # Spawn-based loaders reopen the local memory map instead of pickling its pixels.
        return {**self.__dict__, "_array": None}

    def __getitem__(self, index):
        if index < 0 or index >= self.length:
            raise IndexError(index)
        if self.split == "train":
            quartet, slot = divmod(index, len(TRAIN_GROUPS))
            rng = random.Random(f"jpeg-rebuild-train:{self.seed}:{quartet}")
            context_id = rng.randrange(len(self.records))
            group = TRAIN_GROUPS[slot]
            strong, jitter = quartet % 4 < 2, quartet % 2 == 1
            sigma, variable_quality = rng.uniform(0.4, 1.2), rng.randint(45, 85)
            left, top = (rng.randrange(4, 12), rng.randrange(4, 12)) if jitter else (8, 8)
            quality = 25 if strong else variable_quality
        else:
            context_id, slot = divmod(index, len(DEV_GROUPS))
            group = DEV_GROUPS[slot]
            row = self.records[context_id]
            rng = random.Random(f"jpeg-rebuild-dev:{DEV_SEED}:{row['image']}:{row['left']}:{row['top']}")
            sigma, variable_quality = rng.uniform(0.4, 1.2), rng.randint(45, 85)
            quality = 25 if group.endswith("q25") else variable_quality
            left, top = (11, 13) if group == "cropped_q25" else (8, 8)
        jpeg = group not in ("clean", "blur")
        blur = group.startswith(("blur", "mixed", "cropped"))
        if self._array is None:
            self._array = np.load(self.path, mmap_mode="r", allow_pickle=False)
        hr_rgb = Image.fromarray(self._array[context_id])
        source = hr_rgb.filter(ImageFilter.GaussianBlur(sigma)) if blur else hr_rgb
        lr_rgb = source.resize((CONTEXT // 2, CONTEXT // 2), Image.Resampling.BICUBIC)
        box = (left, top, left + PATCH, top + PATCH)
        pre = luminance(lr_rgb.crop(box))
        if jpeg:
            # Encode the whole context before cropping so the known grid stays physically correct.
            with BytesIO() as buffer:
                lr_rgb.save(buffer, format="JPEG", quality=quality, subsampling=2)
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    x = luminance(decoded.convert("RGB").crop(box))
        else:
            x, quality = pre.clone(), 100
        hr = luminance(hr_rgb.crop(tuple(2 * n for n in box)))
        phase = ((-top) % 8, (-left) % 8) if jpeg else (0, 0)
        return dict(x=x, pre=pre, hr=hr, jpeg=jpeg, phase=torch.tensor(phase, dtype=torch.long),
                    quality=quality, group=group, image_id=self.records[context_id]["image"],
                    crop_id=context_id % self.crops_per_source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--crops", type=int, help="contexts per original (train 16, dev 4)")
    parser.add_argument("--reference", type=Path, help="source fingerprint list or pinned development manifest")
    parser.add_argument("--allow-subset", action="store_true", help="prepare available IDs for a smoke test")
    args = parser.parse_args()
    result = prepare(args.images, args.cache, args.split, args.crops, args.reference, args.allow_subset)
    print(f"{args.split}: {result['sources']} originals, {len(result['records'])} contexts, "
          f"SHA-256 {result['contexts_sha256']}", flush=True)
