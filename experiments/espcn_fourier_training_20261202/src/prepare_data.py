"""Materialize the 800-image training cache from the DIV2K distribution."""
import argparse
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import pilot
from paired_data import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("originals", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    if (args.cache / "train.json").is_file() and (args.cache / "train.npy").is_file():
        _, metadata = pilot.load_cache(args.cache, "train")
        if metadata["sources"] != 800 or metadata["crops_per_source"] != 12:
            raise ValueError("Existing training cache does not match the declared experiment")
        print(f"Existing cache: {metadata['contexts_sha256']}", flush=True)
        return
    args.originals.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        images = {}
        for member in archive.namelist():
            name = PurePosixPath(member).name
            if re.fullmatch(r"\d{4}\.png", name):
                if name in images:
                    raise ValueError(f"Duplicate archive image: {name}")
                images[name] = member
        expected = {f"{index:04d}.png" for index in range(1, 801)}
        if set(images) != expected:
            raise ValueError("The DIV2K archive does not contain exactly images 0001–0800")
        for name, member in sorted(images.items()):
            target = args.originals / name
            target.write_bytes(archive.read(member))
    manifest = prepare(args.originals, args.cache, "train", 12, subset=False)
    print(f"Prepared {manifest['sources']} original images: {manifest['contexts_sha256']}", flush=True)


if __name__ == "__main__":
    main()
