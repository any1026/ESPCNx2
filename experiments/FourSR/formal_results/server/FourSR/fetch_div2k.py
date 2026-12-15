#!/usr/bin/env python3
"""Retrieve the official DIV2K high-resolution train and validation images.

    python fetch_div2k.py --div /path/to/DIV2K

The directory should contain DIV2K_train_HR/0001.png ... 0800.png and
DIV2K_valid_HR/0801.png ... 0900.png. Pre-existing originals are verified,
never replaced. Put official ZIPs directly under --div for offline installation.
On interruption rerun the same command; only .zip.foursr.part files are resumed.
The source page is https://data.vision.ee.ethz.ch/cvl/DIV2K/#data .

SHA-256 sources at https://github.com/any1026/ESPCNx2 :
  a14c24f99620e8846d9a8674f0cbde9de40bd329/对照与核验/data_fingerprints.json
  cc84fa1cf4ed0b03059717c38fed09440024f5b2/experiments/
    espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204/
    code/{dev_manifest,holdout_hashes}.json
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

BASE = 'https://data.vision.ee.ethz.ch/cvl/DIV2K/'
SETS = (('DIV2K_train_HR', 1, 800), ('DIV2K_valid_HR', 801, 900))
MANIFEST = Path(__file__).with_name('div2k_sha256.json')
CHUNK = 1024 * 1024
LIMIT = 64 * CHUNK  # upper bound on one PNG's decompressed byte count
ZIP_LIMIT = 6 * 1024 * CHUNK


def read_manifest():
    table = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if (set(table) != {f'{i:04d}' for i in range(1, 901)}
            or len(set(table.values())) != 900
            or not all(re.fullmatch(r'[0-9a-f]{64}', h) for h in table.values())):
        raise ValueError('Unexpected DIV2K SHA-256 manifest')
    return table


def verify_stream(src, expected, label, output=None):
    h = hashlib.sha256()
    n = 0
    while True:
        data = src.read(CHUNK)
        if not data:
            break
        n += len(data)
        if n > LIMIT:
            raise ValueError(f'{label}: exceeds the allowed PNG size')
        h.update(data)
        if output is not None:
            output.write(data)
    if h.hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {label}. Existing files are not overwritten.')


def regular(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f'Expected a regular, non-symlink file: {path}')
    return path.exists()


def publish(temp, dest):
    if os.name == 'nt':
        os.rename(temp, dest)
        return
    # link(2) is atomic and refuses to replace an existing name, even in a race.
    try:
        os.link(temp, dest)
    except OSError as exc:
        raise OSError(f'Cannot install {dest} without replacing it. '
                      'Check whether it already exists or the filesystem disallows hard links.') from exc
    temp.unlink()


def get_once(url, part):
    start = part.stat().st_size if regular(part) else 0
    if start > ZIP_LIMIT:
        raise ValueError(f'Oversized partial archive: {part}')
    headers = {'User-Agent': 'FourSR-DIV2K/1.0', 'Accept-Encoding': 'identity'}
    if start:
        headers['Range'] = f'bytes={start}-'
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if not response.geturl().startswith('https://'):
            raise ValueError('Refusing non-HTTPS download')
        length = int(response.headers.get('Content-Length', '-1'))
        if response.status == 206:
            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if not m or int(m[1]) != start:
                raise ValueError('Bad Content-Range. Refusing to append unrelated bytes.')
            end, total = int(m[2]), int(m[3])
            if end < start or end >= total or (length >= 0 and length != end - start + 1):
                raise ValueError('Inconsistent range length')
        elif response.status == 200:
            # Servers may ignore Range and respond with a fresh full archive.
            start, total = 0, length
        else:
            raise OSError(f'HTTP {response.status}')
        if total > ZIP_LIMIT or total == 0:
            raise ValueError('Unexpected archive size')
        data = response.read(CHUNK)
        if not data or (not start and not data.startswith(b'PK\x03\x04')):
            raise OSError('Response does not start with a ZIP file, or is empty')
        n = start
        print(f'{url} starting at {n // CHUNK} MiB', flush=True)
        with part.open('ab' if start else 'wb') as out:
            while data:
                n += len(data)
                if n > ZIP_LIMIT or (total > 0 and n > total):
                    raise ValueError('Download exceeded expected archive size')
                out.write(data)
                if n // (128 * CHUNK) > (n - len(data)) // (128 * CHUNK):
                    print(f'  {n // CHUNK} MiB', flush=True)
                data = response.read(CHUNK)
        if total >= 0 and n != total:
            raise OSError(f'Incomplete transfer ({n} of {total} bytes)')
    if not zipfile.is_zipfile(part):
        raise OSError(f'Incomplete or malformed ZIP: {part}')


def download(url, part, attempts):
    for i in range(attempts):
        if regular(part) and zipfile.is_zipfile(part):
            return
        try:
            get_once(url, part)
            return
        except (OSError, http.client.HTTPException) as exc:
            if i + 1 == attempts:
                raise
            print(f'Interrupted: {exc}. Retrying...', file=sys.stderr, flush=True)
            time.sleep(min(2 ** i, 12))


def lookup(z, folder, expected):
    # Member names never define write paths. Accept standard folders or flat ZIPs.
    members = {}
    for info in z.infolist():
        name = info.filename
        if name.startswith('/') or '\\' in name or '..' in name.split('/') or ':' in name:
            raise ValueError(f'Unsafe member name: {name!r}')
        if info.is_dir():
            continue
        png = name.rsplit('/', 1)[-1]
        if png not in expected or name not in (png, f'{folder}/{png}', f'DIV2K/{folder}/{png}'):
            continue
        if (png in members or stat.S_ISLNK(info.external_attr >> 16)
                or info.flag_bits & 1 or not 0 < info.file_size <= LIMIT):
            raise ValueError(f'Invalid or duplicate archive member: {name!r}')
        members[png] = info
    missing = set(expected) - set(members)
    if missing:
        raise ValueError(f'Incomplete ZIP. Missing {len(missing)} images, e.g. {min(missing)}')
    return members


def install(z, member, path, digest):
    # Stream only the single expected PNG to a unique temporary sibling. Verify
    # its hash and ZIP CRC before publishing. Interrupted runs preserve originals.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.foursr-', delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with z.open(member) as src, temp.open('wb') as out:
            verify_stream(src, digest, member.filename, out)
        publish(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def split(root, folder, first, last, hashes, args):
    folder_path = root / folder
    if folder_path.is_symlink():
        raise ValueError(f'Refusing a symlinked dataset folder: {folder_path}')
    expected = {f'{i:04d}.png': hashes[f'{i:04d}'] for i in range(first, last + 1)}
    need = []
    for name, expected_sha in expected.items():
        p = folder_path / name
        if regular(p):
            with p.open('rb') as src:
                verify_stream(src, expected_sha, p)
        else:
            need.append(name)
    print(f'{folder}: checked {len(expected)-len(need)} of {len(expected)} existing files.', flush=True)
    if not need:
        return
    if args.check_only:
        raise ValueError(f'{folder}: missing {len(need)} images, e.g. {need[0]}')
    archive = root / (folder + '.zip')
    part = root / (archive.name + '.foursr.part')
    use_existing = regular(archive)
    if not use_existing:
        if args.offline and not (regular(part) and zipfile.is_zipfile(part)):
            raise ValueError(f'Offline mode requires {archive}')
        download(BASE + archive.name, part, args.attempts)
    source = archive if use_existing else part
    folder_path.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z:
        mapping = lookup(z, folder, expected)
        for i, name in enumerate(need, 1):
            install(z, mapping[name], folder_path / name, expected[name])
            if i % 50 == 0 or i == len(need):
                print(f'{folder}: installed and verified {i}/{len(need)}', flush=True)
    if not use_existing:
        publish(part, archive)


def main():
    p = argparse.ArgumentParser(description='Verify or fetch the official DIV2K HR files.')
    p.add_argument('--div', type=Path, required=True, help='Parent of DIV2K_train_HR and DIV2K_valid_HR')
    p.add_argument('--attempts', type=int, default=5, help='HTTP attempts per ZIP, default 5')
    p.add_argument('--offline', action='store_true', help='Allow local ZIP extraction only')
    p.add_argument('--check-only', action='store_true', help='Only verify installed PNGs. Never download or write.')
    args = p.parse_args()
    if args.attempts < 1:
        p.error('--attempts must be positive')
    root = args.div.expanduser().resolve()
    if not args.check_only:
        root.mkdir(parents=True, exist_ok=True)
    hashes = read_manifest()
    for group in SETS:
        split(root, *group, hashes, args)
    print('Verified all 900 DIV2K HR images by SHA-256.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, http.client.HTTPException) as exc:
        sys.exit(f'DIV2K check failed: {exc}\nCorrect the reported issue, then rerun the same command.')

