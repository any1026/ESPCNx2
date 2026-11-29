"""Recreate the paired x2 starfish samples from DIV2K image 0001."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageFilter


MANIFEST = Path(__file__).resolve().parent / "examples" / "starfish_manifest.json"


def render_lr(context, recipe, sample):
    sigma = sample["blur_sigma_hr_px"]
    if sigma is not None:
        context = context.filter(ImageFilter.GaussianBlur(sigma))

    scale = recipe["scale"]
    size = (context.width // scale, context.height // scale)
    low = context.resize(size, Image.Resampling.BICUBIC)

    quality = sample["jpeg_quality"]
    if quality is not None:
        with BytesIO() as buffer:
            low.save(
                buffer,
                format="JPEG",
                quality=quality,
                subsampling=recipe["generation"]["jpeg_subsampling"],
            )
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                low = compressed.convert("RGB")

    return low.crop(recipe["generation"]["lr_center_box_in_resized_context"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="DIV2K training HR 0001.png")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()

    recipe_text = MANIFEST.read_text(encoding="utf-8")
    recipe = json.loads(recipe_text)
    original = args.source.read_bytes()
    if sha256(original).hexdigest() != recipe["source"]["sha256"]:
        parser.error("--source must be the original DIV2K training HR 0001.png")

    generation = recipe["generation"]
    with Image.open(BytesIO(original)) as image:
        context = image.convert("RGB").crop(generation["hr_context_box_in_source"])

    hr = context.crop(generation["hr_center_box_in_context"])
    samples = [(sample["lr"], render_lr(context, recipe, sample)) for sample in recipe["samples"]]

    try:
        args.output.mkdir(parents=True)
    except FileExistsError:
        parser.error("the output path already exists; choose a new directory")

    hr.save(args.output / recipe["samples"][0]["hr"])
    for filename, image in samples:
        image.save(args.output / filename)
    (args.output / "manifest.json").write_text(recipe_text, encoding="utf-8")
    print(f"Wrote one HR reference and {len(samples)} LR samples to {args.output}")


if __name__ == "__main__":
    main()
