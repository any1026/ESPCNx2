"""Evaluate the two existing BSDS archives and export inference measurements and paired images."""
import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import sys
import tarfile
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parent
package = root / "FourSR"
sys.path.insert(0, str(package))
import numpy as np
import torch
from PIL import Image
import data
import evaluate
from merge import merge
from model import A, ARMS, Directional, FourSR, F, load_backbone, pixel_confidence, read, sx, sy

out = package / "runs/div"
seeds = [100, 101, 102]
div = root / "data"
extra = root / "supplement"

def external():
    folder = extra / "bsds_source"
    folder.mkdir(parents=True, exist_ok=True)
    sources = {}
    archives = ["espcn-c-attention-20261207/bsds-odd100.tgz", "espcn-c-upstream-20261207/bsds-train100.tgz"]
    for archive in archives:
        with tarfile.open(Path("/root/autodl-tmp") / archive) as t:
            for member in t:
                if not member.isfile() or not member.name.endswith(".jpg"):
                    continue
                path = folder / Path(member.name).name
                content = t.extractfile(member).read()
                if path.stem in sources:
                    raise ValueError(f"Duplicate BSDS source {path}")
                sources[path.stem] = dict(archive=archive, member=member.name, sha256=hashlib.sha256(content).hexdigest())
                if not path.exists() or path.read_bytes() != content:
                    path.write_bytes(content)
    assert len(sources) == 200
    (extra / "bsds_manifest.json").write_text(json.dumps(sources, indent=2))
    paths = [folder / (k + ".jpg") for k in sorted(sources)]
    # Keep the same evaluator and scoring, substituting only the external source inventory.
    orig_paths, orig_check = data.test_paths, evaluate.check_data
    def paths_for_split(_div, _vimeo, split, limit):
        assert split == "bsds200" and not limit
        return paths
    def fingerprints(selected, count):
        result = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
        assert all(result[k] == sources[k]["sha256"] for k in result)
        return result
    data.test_paths, evaluate.check_data = paths_for_split, fingerprints
    try:
        evaluate.evaluate(argparse.Namespace(groups=["mixed", "q25", "q80", "q15", "q85", "clean"],
            arms=["full", "q_only"], div=None, vimeo=None, split="bsds200", limit=0, device="cuda",
            out=out, seeds=seeds, tag="bsds200", compact=True, ssim="all"))
        merge(out, seeds, "bsds200")
    finally:
        data.test_paths, evaluate.check_data = orig_paths, orig_check

def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def y_image(t):
    return Image.fromarray(t.detach().clamp(0, 1).mul(255).round().byte().squeeze().cpu().numpy())

def benchmark(model, heads, direct, x):
    # Batch 1, top-left grid-aligned 256x256 patch of dev 0801, known Q25.
    x = x[..., :256, :256].contiguous()
    assert x.shape[-2:] == (256, 256)
    methods = ["direct", "adaptive", "base", *ARMS, "fixed_condition", "no_front", "no_x", "no_y", "mean_only", "detail_only"]
    def predict(method):
        if method == "direct":
            return direct(x)
        c = pixel_confidence(x)
        if method in ("adaptive", "base"):
            return F.pixel_shuffle(model.features(x, c, correction=method == "base")[1], 2)
        arm = method if method in ARMS else "full"
        # Mirrors model.encode, with per-method feature and hint costs included.
        z, b = model.features(x, c, correction=method != "no_front", adaptive=method != "fixed_condition")
        hint = model.cross_delta(x, 25) if arm in ("full", "hint") else torch.zeros_like(x)
        features = torch.cat((z, torch.full_like(x, .75), hint), dim=1)
        value, m, dx, dy = heads[arm](features, b, c, arm)
        if method == "no_x": value = b + m + sy(dy)
        if method == "no_y": value = b + m + sx(dx)
        if method == "mean_only": value = b + m
        if method == "detail_only": value = b + sx(dx) + sy(dy)
        return F.pixel_shuffle(value, 2)
    reference = {name: value.clone() for name, value in evaluate.predict_all(model, heads, direct, x, 25)}
    for method in methods:
        torch.testing.assert_close(predict(method), reference[method])
    del reference
    rows = []
    for method in methods:
        for _ in range(5):
            predict(method)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for _ in range(25):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            predict(method)
            stop.record()
            stop.synchronize()
            elapsed.append(start.elapsed_time(stop))
        active = [direct] if method == "direct" else [model.backbone, model.block]
        if method not in ("direct", "adaptive", "no_front"): active.append(model.front)
        if method not in ("direct", "adaptive", "base"):
            active.append(heads[method if method in ARMS else "full"])
            if method not in ("q_only", "neither"): active.extend([model.tile_net, model.cross_net])
        rows.append(dict(method=method, input_lr="1x1x256x256", q=25, trials=25,
                         forward_parameters=sum(p.numel() for part in active for p in part.parameters()),
                         median_ms=statistics.median(elapsed), mean_ms=statistics.mean(elapsed),
                         peak_extra_allocated_bytes=torch.cuda.max_memory_allocated()-baseline,
                         process_baseline_allocated_bytes=baseline, all_times_ms=json.dumps(elapsed)))
    with (extra / "benchmark.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def cases(model, heads, direct):
    scores = defaultdict(dict)
    for row in read_csv(out / "mean_100_101_102/test/metrics.csv"):
        if row["group"] == "q25":
            scores[row["image"]][row["method"]] = float(row["psnr"])
    order = sorted(scores, key=lambda k: (scores[k]["full"] - scores[k]["base"], k))
    for rank, key in [("lowest", order[0]), ("median", order[len(order)//2]), ("highest", order[-1])]:
        folder = extra / "cases" / (rank + "_" + key + "_q25_seed100")
        folder.mkdir(parents=True, exist_ok=True)
        path = div / "DIV2K_valid_HR" / (key + ".png")
        x, t, q = data.full(path, "q25")
        with Image.open(path) as inp:
            orig = inp.crop((0, 0, inp.width//2*2, inp.height//2*2)).convert("RGB")
        rng = random.Random("c-prefilter-100:" + key)
        low = data._degrade(orig, rng.uniform(.4, 1.2), q)
        assert torch.equal(x, data._y8(low)[None].float()/255)
        orig.save(folder / "HR_RGB.png")
        low.save(folder / "LR_decoded_RGB.png")
        ref = y_image(t)
        # Snap the strongest HR edge-energy window to an even coordinate for LR correspondence.
        arr = np.asarray(ref).astype(np.float32)
        boxes = [(float(np.abs(np.diff(arr[y:y+128,x0:x0+128],axis=0)).mean()+
                            np.abs(np.diff(arr[y:y+128,x0:x0+128],axis=1)).mean()), x0, y)
                 for y in range(0, ref.height-127, 64) for x0 in range(0, ref.width-127, 64)]
        _, x0, y = max(boxes)
        box = (x0, y, x0+128, y+128)
        def save(name, image):
            image.save(folder / (name + ".png"))
            image.crop(box).resize((512,512), Image.Resampling.NEAREST).save(folder / (name + "_crop4x.png"))
        save("HR_Y", ref)
        save("LR_Y_nearest", y_image(x).resize(ref.size, Image.Resampling.NEAREST))
        for method, pred in evaluate.predict_all(model, heads, direct, x.cuda(), q):
            save(method, y_image(pred))
        (folder / "selection.json").write_text(json.dumps(dict(image=key, q=q, seed_rendered=100,
            three_seed_mean_full_minus_base=scores[key]["full"]-scores[key]["base"],
            rank=rank, crop_hr_xyxy=box), indent=2))

if __name__ == "__main__":
    extra.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    external()
    with torch.inference_mode():
        model = FourSR(out / "100/full.pt").cuda()
        heads = {arm: Directional().eval().cuda() for arm in ARMS}
        for arm, head in heads.items():
            head.load_state_dict(read(out / "100" / (arm + ".pt")))
        direct = load_backbone(A / "esp.pt", "cuda")
        x = data.full(div / "DIV2K_valid_HR/0801.png", "q25")[0].cuda()
        benchmark(model, heads, direct, x)
        cases(model, heads, direct)
