#!/usr/bin/env python3
"""Extract the selected Vimeo middle frames without expanding the whole archive.

    python extract_vimeo.py --archive /data/vimeo_septuplet.zip --out /data/vimeo_subset
    python extract_vimeo.py --remote septuplet --out /data/vimeo_subset

MIT TOFlow, http://toflow.csail.mit.edu/ (original training + test archives).
Only the two lists and selected PNGs are installed. Retry by running the identical
command. Files already matching the ZIP size and CRC are reused. No PyTorch or
Pillow installation is required. Install into a private, non-symlink directory.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import zipfile
import zlib


HOST = "data.csail.mit.edu"
EDITIONS = {"septuplet": ("sep", "im4.png"), "triplet": ("tri", "im2.png")}
MIB = 1024 ** 2
MAX_MEMBER = 4 * MIB


class RangeZIP(io.RawIOBase):
    """Seekable, read-only HTTP range source. Never accepts a full-file response."""

    def __init__(self, edition: str):
        super().__init__()
        if edition not in EDITIONS:
            raise ValueError("Unknown Vimeo edition")
        self.uri = "/tofu/dataset/vimeo_" + edition + ".zip"
        self.conn = http.client.HTTPSConnection(HOST, timeout=90)
        self.position = self.size = self.transferred = 0
        self.headers = {"Accept-Encoding": "identity", "User-Agent": "FourSR/1"}
        self.cache = b""
        self.start = 0
        try:
            if self._fetch(0, 3) != b"PK\x03\x04":
                raise ValueError("The official endpoint did not return a ZIP header")
        except BaseException:
            self.close()
            raise

    def close(self):
        if hasattr(self, "conn"):
            self.conn.close()
        super().close()

    def _fetch(self, first, last):
        length = last - first + 1
        if first < 0 or not 0 < length <= 8 * MIB or self.transferred + length > 4096 * MIB:
            raise ValueError("Remote request exceeds the bounded ZIP read budget")
        req = {**self.headers, "Range": f"bytes={first}-{last}"}
        self.conn.request("GET", self.uri, headers=req)
        with self.conn.getresponse() as res:
            value = res.getheader("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
            if res.status != 206 or not match:
                raise OSError(f"Range refused (HTTP {res.status}, Content-Range {value!r}); stopping")
            a, b, total = map(int, match.groups())
            if ((a, b) != (first, last) or b >= total or (self.size and self.size != total)
                    or res.getheader("Content-Encoding", "identity").lower() != "identity"
                    or int(res.getheader("Content-Length", str(length))) != length):
                raise OSError("Range boundaries, encoding or archive length changed; stopping")
            if not self.size:
                tag = res.getheader("ETag")
                if tag and not tag.startswith("W/"):
                    self.headers["If-Match"] = tag
                elif res.getheader("Last-Modified"):
                    self.headers["If-Unmodified-Since"] = res.getheader("Last-Modified")
                self.size = total
            block = res.read(length + 1)
            if len(block) != length:
                raise OSError("Incomplete or oversized range response")
            self.transferred += length
            return block

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        where = (0, self.position, self.size)[whence] + offset
        if where < 0:
            raise OSError("Invalid ZIP seek")
        self.position = where
        return where

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(start + size, self.size)
        if stop <= start:
            return b""
        if stop - start > 256 * MIB:
            raise ValueError("Unexpectedly large ZIP directory read")
        if self.start <= start and stop <= self.start + len(self.cache):
            data = self.cache[start - self.start:stop - self.start]
        else:
            step = 8 * MIB
            data = b"".join(self._fetch(k, min(k + step, stop) - 1) for k in range(start, stop, step))
        self.position = stop
        return data

    def prefetch(self, info):
        # ZipFile otherwise reads a local header, name and payload separately.
        # Only assume a zero-length local extra field. zipfile handles the rest.
        self.start = info.header_offset
        last = self.start + 30 + len(info.filename.encode("utf-8")) + info.compress_size - 1
        self.cache = self._fetch(self.start, last)


def _read(z, info):
    if isinstance(z.fp, RangeZIP):
        z.fp.prefetch(info)
    return z.read(info)  # zipfile verifies the decompressed data against its CRC.


def _valid(info):
    if (stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1
            or not 0 < info.file_size <= MAX_MEMBER or not 0 < info.compress_size <= MAX_MEMBER
            or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or info.orig_filename != info.filename):
        raise ValueError(f"Unexpected ZIP entry: {info.filename!r}")
    return info


def _parse(raw):
    ids = set()
    for line in raw.decode("utf-8-sig").splitlines():
        seq = line.strip().replace("\\", "/")
        if not seq:
            continue
        if not re.fullmatch(r"[0-9]+/[0-9]+", seq):
            raise ValueError(f"Invalid Vimeo sequence ID: {seq!r}")
        ids.add(seq)
    if not ids:
        raise ValueError("Empty Vimeo split")
    return ids


def _publish(dest, data):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".foursr-", delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        # Windows rename refuses an existing destination. POSIX rename does
        # not, so publish a hard link there instead. Neither route overwrites.
        if os.name == "nt":
            os.rename(tmp, dest)
        else:
            os.link(tmp, dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _check_path(root, relative, entry):
    # Only generated numeric paths and constant filenames can reach this point.
    dest = root / relative
    p = root
    for part in Path(relative).parts[:-1]:
        p = p / part
        if p.is_symlink() or (p.exists() and not p.is_dir()):
            raise ValueError(f"Unsafe output directory: {p}")
    if dest.is_symlink() or (dest.exists() and not dest.is_file()):
        raise ValueError(f"Unsafe destination: {dest}")
    if dest.exists():
        if dest.stat().st_size != entry.file_size or zlib.crc32(dest.read_bytes()) != entry.CRC:
            raise FileExistsError(f"Conflicting file, refusing to replace: {dest}")
        return True
    return False


def extract(z, out, test_limit=1000, smoke=False, edition=None):
    if test_limit < 0:
        raise ValueError("--test-limit cannot be negative")
    found = []
    for info in z.infolist():
        for name, (tag, frame) in EDITIONS.items():
            if info.filename.rsplit("/", 1)[-1] == tag + "_trainlist.txt":
                found.append((name, tag, frame, info.filename[:-len(tag + "_trainlist.txt")]))
    if len(found) != 1 or (edition and found[0][0] != edition):
        raise ValueError("Expected exactly one official Vimeo train list for the requested edition")
    name, tag, frame, folder = found[0]
    if folder and not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)+", folder):
        raise ValueError(f"Unexpected ZIP root {folder!r}")
    out = Path(out).absolute()
    if out.is_symlink():
        raise ValueError("Do not use a symlink as the output directory")
    other = "tri" if tag == "sep" else "sep"
    if any((out / f"{other}_{s}list.txt").exists() for s in ("train", "test")):
        raise ValueError("Do not mix Vimeo editions in one output directory")
    lists = {}
    for split in ("train", "test"):
        rel = f"{tag}_{split}list.txt"
        lists[rel] = _read(z, _valid(z.getinfo(folder + rel)))
    train, test = map(_parse, lists.values())
    if train & test:
        raise ValueError("Official train and test lists contain overlapping sequence IDs")
    n = 4 if smoke else 800
    if len(train) < n:
        raise ValueError(f"Expected at least {n} train sequences")
    k = min(4, test_limit or 4) if smoke else test_limit or len(test)
    # Must match data._vimeo, including the order used by test_paths(limit=k).
    key = lambda s: hashlib.sha256(s.encode("utf-8")).digest()
    chosen = sorted(train, key=key)[:n] + sorted(test, key=key)[:k]
    names = list(lists) + [f"sequences/{seq}/{frame}" for seq in chosen]
    wanted = {folder + rel: rel for rel in names}
    entries = {}
    for entry in z.infolist():
        if entry.filename in wanted:
            rel = wanted[entry.filename]
            if rel in entries:
                raise ValueError(f"Duplicate ZIP member: {rel}")
            entries[rel] = _valid(entry)
    absent = set(names) - entries.keys()
    if absent:
        raise ValueError(f"Missing {len(absent)} selected files, e.g. {min(absent)}")
    todo = [rel for rel in names if not _check_path(out, rel, entries[rel])]
    print(f"{name}: {n} train, {len(chosen)-n} test, {len(todo)} files to install", flush=True)
    for i, rel in enumerate(todo, 1):
        data = lists[rel] if rel in lists else _read(z, entries[rel])
        if rel not in lists and not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Not PNG data: {rel}")
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        _publish(dest, data)
        if i % 100 == 0 or i == len(todo):
            print(f"Installed {i}/{len(todo)}", flush=True)
    return n, len(chosen) - n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Original full local ZIP")
    source.add_argument("--remote", choices=tuple(EDITIONS), help="HTTPS Range only, no full download")
    parser.add_argument("--out", type=Path, required=True, help="Vimeo directory to pass to FourSR")
    parser.add_argument("--test-limit", type=int, default=1000, help="Selected test frames, default 1000, 0 for all")
    parser.add_argument("--smoke", action="store_true", help="Four training frames and up to four test frames")
    args = parser.parse_args()
    if args.test_limit < 0:
        parser.error("--test-limit cannot be negative")
    handle = args.archive.expanduser().open("rb") if args.archive else RangeZIP(args.remote)
    with handle, zipfile.ZipFile(handle) as z:
        _, count = extract(z, args.out.expanduser(), args.test_limit, args.smoke, args.remote)
        if args.remote:
            print(f"Transferred {handle.transferred / MIB:.1f} MiB including ZIP metadata")
        print(f"Ready: {args.out}. When evaluating split vimeo use limit={count}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, http.client.HTTPException, zlib.error) as e:
        sys.exit(f"Vimeo extraction stopped: {e}\nFix the cause and rerun. No full download fallback.")
