"""Inference adapter for the independently archived, known-Q JPEG front.

The input is one decoded, phase-zero luminance image (1,1,H,W), float32 in
[0,1]. H,W must be positive but need not be multiples of eight. restore.py
pads incomplete tiles by replication. There is no resizing or SR backbone.

apply_front() uses the default Pillow RGB JPEG luminance table for q and
subsampling=2, matching the synthetic data pipeline. It is bitwise the
unchanged restore.JPEGRestorer call for the same table and device. With
custom quantization tables, call obj(x, q, jpeg.quantization[0]) directly.
It cannot infer an unknown q or recover grid phase after an arbitrary crop.
"""
from functools import lru_cache
from io import BytesIO
import importlib.util
from pathlib import Path

from PIL import Image
import torch


_spec = importlib.util.spec_from_file_location(
    "_espcnx2_cross_block_restore", Path(__file__).with_name("restore.py"))
_source = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_source)


def load_front(device):
    """Load both frozen checkpoints on the requested device."""
    return _source.JPEGRestorer(device=device)


@lru_cache(maxsize=100)
def luminance_table(q):
    """Pillow's default table depends on quality, not pixel content."""
    with BytesIO() as stream:
        Image.new("RGB", (8, 8)).save(stream, "JPEG", quality=q, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as jpeg:
            return tuple(jpeg.quantization[0])


@torch.no_grad()
def apply_front(obj, x, q):
    """Return one float32 luminance tensor with the same shape and device."""
    if x.ndim != 4 or x.shape[:2] != (1, 1) or min(x.shape[2:]) < 1 or x.dtype != torch.float32:
        raise ValueError("Require (1,1,H,W) float32 with positive dimensions")
    if not (1 <= q <= 100) or int(q) != q:
        raise ValueError("Require known integer JPEG quality in [1,100]")
    # Clone after the upstream inference call so outputs may be used as
    # frozen inputs in downstream gradient-based experiments.
    return obj(x, int(q), luminance_table(int(q))).clone()


if __name__ == "__main__":
    import numpy as np
    torch.set_num_threads(2)
    rng = np.random.default_rng(403)
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        model = load_front(device)
        for h, w, q in [(1, 1, 25), (72, 80, 25), (73, 79, 80), (515, 519, 25)]:
            im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
            with BytesIO() as stream:
                im.save(stream, "JPEG", quality=q, subsampling=2)
                stream.seek(0)
                with Image.open(stream) as src:
                    x = _source.luminance(src.convert("RGB"))[None].to(device)
                    table = src.quantization[0]
            assert tuple(table) == luminance_table(q)
            direct = model(x, q, table)
            bridged = apply_front(model, x, q)
            assert torch.equal(direct, bridged)
            assert x.shape == bridged.shape and x.device == bridged.device
            assert bridged.dtype == torch.float32 and not bridged.is_inference()
            assert (bridged >= 0).all() and (bridged <= 1).all()
            print(device, (h, w), q, "exact", flush=True)
