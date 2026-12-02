"""Download selected original PNGs from the official DIV2K ZIP archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import threading
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile


SPLITS = {"train": (1, 800), "dev": (801, 820), "test": (821, 900)}
BASE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"


def read_range(url, start, end):
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                expected = f"bytes {start}-{end}/"
                actual = response.headers.get("Content-Range", "")
                if response.status != 206 or not actual.startswith(expected):
                    raise ValueError(f"Server returned {response.status} {actual!r} for {expected}")
                data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise ValueError("Incomplete byte-range response")
                return data, int(actual.rsplit("/", 1)[1])
        except (OSError, URLError, ValueError):
            if attempt == 2:
                raise


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        _, self.length = read_range(url, 0, 0)
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        if start + offset < 0:
            raise ValueError("Seek before the start of the archive")
        self.position = start + offset
        return self.position

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.position + size)
        if end <= self.position:
            return b""
        data, _ = read_range(self.url, self.position, end - 1)
        self.position = end
        return data


def fetch(root, split, count, workers):
    first, last = SPLITS[split]
    if count is None:
        count = last - first + 1
    if not 0 < count <= last - first + 1:
        raise ValueError("Count is outside the split")
    folder = "DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR"
    url = BASE_URL + folder + ".zip"
    destination = root / folder
    destination.mkdir(parents=True, exist_ok=True)
    members = [f"{i:04d}.png" for i in range(first, first + count)]
    worker = threading.local()

    def get(name):
        target = destination / name
        if target.exists():
            return
        if not hasattr(worker, "archive"):
            worker.archive = ZipFile(RangeFile(url))
        matches = [item for item in worker.archive.namelist() if item.rsplit("/", 1)[-1] == name]
        if len(matches) != 1:
            raise BadZipFile(f"Expected one archive member for {name}")
        staging = target.with_suffix(".png.part")
        staging.write_bytes(worker.archive.read(matches[0]))
        staging.replace(target)
        print(f"{split} {name}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, members))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=SPLITS, required=True)
    cli.add_argument("--count", type=int)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    fetch(args.root, args.split, args.count, args.workers)
