"""Offline cross-check on the fixed local photographs in external/manifest.json."""
import json
import random
from pathlib import Path

import PIL
import skimage
import torch
from PIL import Image
from skimage import data

from dataset import whole
from evaluate import compute, csvout, device, img, load
from judge import paired, score
from models import ROOT, Team, pixel_confidence, sha


OUT = ROOT / "external"


@torch.inference_mode()
def main():
    path = OUT / "manifest.json"
    protocol = json.loads(path.read_bytes())
    for file, digest in protocol["assets"].items():
        if sha(ROOT / file) != digest:
            raise ValueError(f"Changed dependency: {file}")
    files = [Path(data.data_dir) / entry["file"] for entry in protocol["images"]]
    for entry, p in zip(protocol["images"], files, strict=True):
        if not p.is_file() or sha(p) != entry["sha256"]:
            raise ValueError(f"Missing or different local sample: {p.name}")

    team = Team().eval().to(device)
    net = load(protocol["seed"])
    rows = []
    for entry, p in zip(protocol["images"], files, strict=True):
        label = entry["label"]
        sigma = random.Random(f"c-prefilter-100:{label}").uniform(.4, 1.2)
        with Image.open(p) as original:
            truth, views = whole(original, label)
        truth = truth.to(device)
        for group in protocol["groups"]:
            low = views[group].to(device)
            c = pixel_confidence(low)
            z, b = team.feature(low, c)
            extra, *_ = compute(z, b, c, net, False)
            outputs = {"team": img(b), "plain": team.esp(low)}
            outputs.update({k: img(extra[k]) for k in ("one", "blend", "select")})
            for method in protocol["methods"]:
                rows.append(dict(image=p.name, group=group, method=method,
                                 confidence=float(c), sigma=sigma, **score(outputs[method], truth)))
    summary = paired(rows)
    # A second contrast isolates the dual head from the matched single head.
    matched = [dict(r, method="team" if r["method"] == "one" else "blend")
               for r in rows if r["method"] in ("one", "blend")]
    summary.extend(dict(s, reference="one") for s in paired(matched) if s["method"] == "blend")
    csvout(OUT / "per_image.csv", rows)
    csvout(OUT / "summary.csv", summary)
    meta = dict(manifest_sha256=sha(path), script_sha256=sha(Path(__file__)),
                torch=str(torch.__version__), pillow=PIL.__version__, skimage=skimage.__version__,
                device=device, measurements=len(rows), training_steps=0)
    (OUT / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for s in summary:
        print(s["group"], s["method"], s["reference"], s["n"], s["mean_psnr"],
              s["delta_psnr"], s["ci_lo"], s["ci_hi"], s["wins"], s["losses"],
              s["mean_ssim"], s["delta_edge64"], s["delta_weak_rate"])


if __name__ == "__main__":
    main()
