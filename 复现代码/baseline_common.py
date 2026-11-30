"""Shared model, image conversions, and checkpoint helpers for the ×2 baselines."""

import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parent
COMMIT = "6f616144dffdc9cdee82d4690c9885070ea4e2e3"
MODEL_PATH = ROOT / "vendor" / "espcn_upstream.py"
MODEL_SHA256 = "02edbd87555c4a99136572cc03e27a3b73ecef09127fb00c8ac2e3ac1f6c289c"


def experiment_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    return device


def load_espcn_type():
    source = MODEL_PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Pinned ESPCN source hash did not match: {MODEL_PATH}")
    namespace = {"__name__": "espcn_upstream"}
    exec(compile(source, str(MODEL_PATH), "exec"), namespace)
    return namespace["Net"]


def y_image(image):
    if image.mode == "L":
        return image.copy()
    return image.convert("RGB").convert("YCbCr").getchannel(0)


def y_tensor(image):
    samples = np.asarray(y_image(image), dtype=np.float32) / 255.0
    return torch.from_numpy(samples).unsqueeze(0)


def tensor_image(tensor):
    samples = tensor.detach().cpu().squeeze(0).numpy()
    return Image.fromarray(np.rint(np.clip(samples, 0, 1) * 255).astype(np.uint8))


def bicubic_x2(image):
    width, height = image.size
    return y_image(image).resize((2 * width, 2 * height), Image.Resampling.BICUBIC)


def training_step(model, optimizer, low, high, loss_fn):
    optimizer.zero_grad(set_to_none=True)
    prediction = model(low)
    if prediction.shape != high.shape:
        raise ValueError(f"Expected output {tuple(high.shape)}, got {tuple(prediction.shape)}")
    loss = loss_fn(prediction, high)
    loss.backward()
    optimizer.step()
    return loss.detach()


def save_checkpoint(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
