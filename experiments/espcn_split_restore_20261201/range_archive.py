"""Resume an official ZIP archive using validated byte ranges on parallel connections."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys


def finish(url, target, size):
    staging = target.with_suffix(target.suffix + ".part")
    if not staging.exists():
        staging.touch()
    offset = staging.stat().st_size
    if offset > size:
        raise ValueError("Partial archive exceeds official size")
    maximum = 128 * 1024 * 1024
    ranges = [(start, min(start + maximum, size) - 1) for start in range(offset, size, maximum)]
    pieces = target.with_suffix(".pieces")
    pieces.mkdir(exist_ok=True)

    def fetch(span):
        start, end = span
        name = pieces / f"{start}-{end}"
        if name.exists() and name.stat().st_size == end - start + 1:
            return name
        headers = name.with_suffix(".headers")
        partial = name.with_suffix(".part")
        for attempt in range(3):
            try:
                subprocess.run(["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "180",
                                "--range", f"{start}-{end}", "--dump-header", str(headers),
                                "--output", str(partial), url], check=True)
                expected = f"content-range: bytes {start}-{end}/{size}"
                response = headers.read_text(encoding="iso-8859-1").lower().splitlines()
                if expected not in response or partial.stat().st_size != end - start + 1:
                    raise ValueError(f"Unexpected response for range {start}-{end}")
                partial.replace(name)
                print(f"downloaded range {start}-{end}", flush=True)
                return name
            except (subprocess.CalledProcessError, OSError, ValueError):
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=8) as pool:
        with staging.open("ab") as output:
            for name in pool.map(fetch, ranges):
                with name.open("rb") as incoming:
                    shutil.copyfileobj(incoming, output, length=1024 * 1024)
                output.flush()
                name.unlink()
                name.with_suffix(".headers").unlink(missing_ok=True)
    if staging.stat().st_size != size:
        raise ValueError("Reassembled ZIP does not match the official size")
    staging.replace(target)
    try:
        pieces.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    finish(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
