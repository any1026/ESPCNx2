from pathlib import Path
import hashlib
import json
import os
import zipfile

root = Path(__file__).resolve().parent
data = root / "data"
old = Path("/root/autodl-tmp/espcn_jpeg_b2_b3_retrain20000_20261204/data")
archive = Path("/root/autodl-pub/DIV2K/HighResolution/DIV2K_valid_HR.zip")
manifest = json.loads((root / "FourSR/div2k_sha256.json").read_bytes())
with zipfile.ZipFile(archive) as z:
    entries = {Path(n).name: n for n in z.namelist() if n.endswith(".png")}
    for i in range(1, 901):
        key = f"{i:04d}"
        folder = "DIV2K_train_HR" if i <= 800 else "DIV2K_valid_HR"
        target = data / folder / (key + ".png")
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            src = old / folder / target.name
            if src.is_file():
                os.link(src, target)
            else:
                content = z.read(entries[target.name])
                assert hashlib.sha256(content).hexdigest() == manifest[key]
                tmp = target.with_suffix(".partial")
                tmp.write_bytes(content)
                tmp.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"DIV2K fingerprint mismatch: {target}")
print("900/900 DIV2K fingerprints verified", flush=True)
