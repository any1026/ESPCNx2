"""Restore only verified DIV2K training and development images on AutoDL."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
from time import sleep
from zipfile import ZipFile


ARCHIVES = {
    "train": ("train.zip", 4456015685, 4455844715, "DIV2K_train_HR"),
    "dev": ("val.zip", 566759429, None, "DIV2K_valid_HR"),
}
HOST = "https://www.modelscope.cn"
CHUNK = 32 * 1024**2


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(folder, filename, size, start, end):
    target = folder / f"{start}-{end}"
    if target.is_file() and target.stat().st_size == end - start + 1:
        return target
    partial = target.with_suffix(".part")
    headers = target.with_suffix(".headers")
    urls = (
        f"{HOST}/datasets/modelscope/DIV2K/resolve/master/{filename}",
        f"{HOST}/api/v1/datasets/modelscope/DIV2K/repo?Revision=master&FilePath={filename}",
    )
    expected = f"content-range: bytes {start}-{end}/{size}"
    for attempt in range(8):
        try:
            subprocess.run([
                "curl", "-fsSL", "--connect-timeout", "12", "--max-time", "100",
                "--range", f"{start}-{end}", "--dump-header", str(headers),
                "--output", str(partial), urls[attempt % len(urls)],
            ], check=True, capture_output=True, text=True)
            response = headers.read_text(encoding="iso-8859-1").lower().splitlines()
            if expected not in response or partial.stat().st_size != end - start + 1:
                raise ValueError(f"Incorrect Content-Range or size for {start}-{end}")
            partial.replace(target)
            headers.unlink(missing_ok=True)
            return target
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            if attempt == 7:
                raise RuntimeError(f"Download failed for {filename} bytes {start}-{end}") from error
            if attempt == 1:
                print(f"Retrying {filename} bytes {start}-{end}: {error}", flush=True)
            sleep(min(attempt + 1, 5))


def write_piece(archive, path, offset):
    with archive.open("r+b") as output, path.open("rb") as source:
        output.seek(offset)
        shutil.copyfileobj(source, output)


def expected_hashes(root, split):
    if split == "train":
        train = json.loads((root / "train_fingerprints.json").read_bytes())
        result = train["images_sha256"]
        expected = range(1, 801)
    else:
        dev = json.loads((root / "dev_manifest.json").read_bytes())
        result = {}
        for record in dev["records"]:
            name = f'{record["image"]:04d}.png'
            digest = record["source_sha256"]
            if result.setdefault(name, digest) != digest:
                raise ValueError(f"Development manifest has conflicting hashes for {name}")
        expected = range(801, 821)
    if set(result) != {f"{i:04d}.png" for i in expected}:
        raise ValueError(f"Unexpected ids in {split} manifest")
    if len(set(result.values())) != len(result):
        raise ValueError(f"Duplicate source files in {split} manifest")
    return result


def restore(root, data, split, workers):
    filename, size, tail_start, image_folder = ARCHIVES[split]
    hashes = expected_hashes(root, split)
    output = data / image_folder
    pieces = data / f"{split}-pieces"
    output.mkdir(parents=True, exist_ok=True)
    if any(p.suffix == ".png" and p.name not in hashes for p in output.iterdir()):
        raise ValueError(f"Unexpected PNGs in {output}")
    missing = {n for n, h in hashes.items() if not (output / n).is_file() or sha256(output / n) != h}
    if missing:
        pieces.mkdir(exist_ok=True)
        archive = data / filename
        with archive.open("a+b") as stream:
            stream.truncate(size)
        if tail_start is None:
            trailer = download(pieces, filename, size, size - 22, size - 1).read_bytes()
            signature, _, _, _, _, length, tail_start, comment = struct.unpack("<4s4H2LH", trailer)
            if signature != b"PK\x05\x06" or comment or tail_start + length != size - 22:
                raise ValueError("Unexpected DIV2K validation archive directory")
        tail = download(pieces, filename, size, tail_start, size - 1)
        write_piece(archive, tail, tail_start)
        with ZipFile(archive) as zf:
            members = {}
            for info in zf.infolist():
                path = Path(info.filename)
                if path.name in missing and path.parent.name in {image_folder, image_folder.replace("valid", "val")}:
                    if path.name in members:
                        raise ValueError(f"Duplicate HR member for {path.name}")
                    members[path.name] = info
            if members.keys() != missing:
                raise ValueError(f"Missing original HR members for {sorted(missing - members.keys())[:10]}")
            offsets = sorted({info.header_offset for info in zf.infolist()} | {zf.start_dir})
            spans = []
            for start in sorted(info.header_offset for info in members.values()):
                end = offsets[bisect_right(offsets, start)]
                if spans and spans[-1][1] == start:
                    spans[-1] = (spans[-1][0], end)
                else:
                    spans.append((start, end))
            ranges = [(part, min(part + CHUNK, end) - 1)
                      for start, end in spans for part in range(start, end, CHUNK)]
            total = sum(end - start + 1 for start, end in ranges)
            print(f"{split}: {len(missing)} originals, {total / 1024**2:.1f} MiB in {len(ranges)} ranges", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(download, pieces, filename, size, a, b): (a, b) for a, b in ranges}
                received = 0
                for index, job in enumerate(as_completed(jobs), 1):
                    start, end = jobs[job]
                    write_piece(archive, job.result(), start)
                    received += end - start + 1
                    if index == 1 or index % 5 == 0 or index == len(jobs):
                        print(f"{split}: {index}/{len(jobs)} ranges, {received / 1024**2:.1f} MiB", flush=True)
            for name, info in sorted(members.items()):
                target = output / name
                temporary = target.with_suffix(".part")
                with zf.open(info) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                if sha256(temporary) != hashes[name]:
                    raise ValueError(f"SHA-256 mismatch for {name}")
                temporary.replace(target)
    receipt = data / f"{split}_verified.json"
    receipt.write_text(json.dumps({"split": split, "source": filename, "images_sha256": hashes}, indent=2) + "\n")
    print(f"{split}: SHA-256 verified for all {len(hashes)} originals", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("split", choices=ARCHIVES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    restore(Path(__file__).resolve().parent, args.data, args.split, args.workers)
