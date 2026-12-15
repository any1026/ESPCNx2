"""Q25 step and line test on five actual seed-100 outputs. No training.
 
Run with python -B geometry_test.py. Requires the local models, checkpoints,
NumPy, Pillow and PyTorch only. No image downloads or original audit bundle
are needed. Source for the analytic scenes, degradation, and locator:
../ESPCNx2_review_1216/audit/geometry.py (see also model.py and probe.py).
"""
import os
import sys
if __name__ == "__main__":
    for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True

import ast
import csv
import json
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, __version__ as PIL_VERSION
from torch.nn import functional as F

from models import Team, restore, pixel_confidence, soft, sha

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "geometry"
CKPT = ROOT / "runs" / "100"
AUDIT = ROOT.parent / "ESPCNx2_review_1216" / "audit"
LABELS = ("team", "single", "hard", "blend_single", "blend")


# Source-identical copies avoid train.py's CUDA probe and thread changes.
# Check function bodies against blend.py before each run.
def controlled(d):
    # Bound every residual to eight intensity levels.
    return (8/255)*torch.tanh(d*(255/8))
def mixed(net,z,b,c):
    h,l,r=net.generate(z,c)
    l,r=controlled(l),controlled(r)
    s=net.scores(h,b,l,r)
    return soft(b,l,r,s),l,r,s

# Source: ../ESPCNx2_review_1216/audit/{probe,model,geometry}.py.
def u8(a):
    return np.clip(np.rint(a),0,255).astype(np.float64)

def y(im):
    return np.asarray(im.convert('YCbCr').getchannel(0),dtype=np.float32)
def jpeg(im,q):
    buf=BytesIO()
    im.save(buf,format='JPEG',subsampling=2,quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded: return decoded.convert('RGB')

N=96
Y,X=np.indices((N,N),dtype=np.float64)-47.5
ROWS=np.arange(12,84)
def scenes():
    for kind,slope,offset in product(['step_up','step_down','line_light','line_dark'],[-.375,-.125,0,.125,.375],[-1.5,-.5,-.2,.2,.5,1.5]):
        truth=offset+slope*Y[:,0]
        dist=X-truth[:,None]
        # integrate a binary step or a 2-HR-pixel strip over each row's pixel width
        ramp=lambda x:np.clip(x+.5,0,1)
        alpha=ramp(dist) if kind.startswith('step') else ramp(dist+1)-ramp(dist-1)
        if kind in ('step_down','line_dark'): alpha=1-alpha
        hr=40+175*alpha
        yield kind,slope,offset,truth,Image.fromarray(np.rint(hr).astype('uint8')).convert('RGB')

def degrade(hr,condition):
    src=hr if condition=='clean' else hr.filter(ImageFilter.GaussianBlur(.8))
    lr=src.resize((48,48),Image.Resampling.BICUBIC)
    if condition=='clean':return y(lr)
    return y(jpeg(lr,25 if condition=='mixed_q25' else 80))

def locate(a,kind,truth,slope,rows=ROWS):
    # Expected polarity and analytic geometry ONLY at scoring time.
    # Use each output's own plateaus / half-height, not absolute contrast for position.
    values=u8(a[rows])
    if kind in ('line_dark','step_down'): values=255-values
    xx=(np.arange(N)[None,:]-47.5)-truth[rows,None]
    def avg(mask): return (mask*values).sum(1)/mask.sum(1)
    left=avg((xx>=-10)&(xx<=-6))
    right=avg((xx>=6)&(xx<=10))
    if kind.startswith('line'):
        bg=.5*(left+right)
        peak=np.where(abs(xx)<=4,values,-1).max(1)
        thresh=(peak+bg)*.5
        visible=(peak-bg>=32)
    else:
        thresh=.5*(left+right)
        visible=(right-left>=48)
    edge=values-thresh[:,None]
    hits=((edge[:,:-1]<0)!=(edge[:,1:]<0))
    dv=np.diff(values,axis=1)
    coord=xx[:,:-1]-edge[:,:-1]/np.where(dv==0,1,dv)
    hits&=(abs(coord)<=4)
    up=hits&(dv>0)
    down=hits&(dv<0)
    a1=(up*coord).sum(1)
    a2=(down*coord).sum(1)
    visible&=up.sum(1)==1
    if kind.startswith('line'):
        visible&=(down.sum(1)==1)&(a2>a1)
        d=.5*(a1+a2)
    else:
        visible&=(down.sum(1)==0)
        d=a1
    err=np.where(visible,abs(d)/np.hypot(1,slope),4.0)
    # Count runs of failed cross-sections, including runs touching an endpoint.
    breaks=(~visible&np.r_[True,visible[:-1]]).sum()
    return float(err.mean()),int((~visible).sum()),int(breaks)



def check_equivalence():
    def functions(path):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        return {node.name: ast.dump(node) for node in tree.body if isinstance(node, ast.FunctionDef)}
    local = functions(Path(__file__))
    sources = {ROOT / "blend.py": ("mixed", "controlled"),
               AUDIT / "model.py": ("y", "jpeg"), AUDIT / "probe.py": ("u8",),
               AUDIT / "geometry.py": ("scenes", "degrade", "locate")}
    checks = {}
    for path, names in sources.items():
        if path.is_file():
            ref = functions(path)
            for name in names:
                if local[name] != ref[name]:
                    raise ValueError(f"Protocol mismatch for {name} in {path.name}")
            checks[path.name] = sha(path)
    return checks


@torch.inference_mode()
def predict(lr, base, staged, joint):
    # Only decoded LR luminance reaches this function.
    x = torch.from_numpy(lr.copy())[None, None] / 255.
    c = pixel_confidence(x)
    z, b = base.feature(x, c)
    dual, single, threshold = staged
    hard, _ = dual(z, b, c, threshold)
    smooth, direct, _ = joint
    out = dict(team=b, single=b + single(z, c), hard=hard,
               blend_single=b + controlled(direct(z, c)),
               blend=mixed(smooth, z, b, c)[0])
    if not torch.equal(F.pixel_shuffle(b, 2), base(x)):
        raise ValueError("Team inference mismatch")
    if c.item() == 0 and any(not torch.equal(v, b) for v in out.values()):
        raise ValueError("An extension changed a zero-confidence prediction")
    return {name: F.pixel_shuffle(v, 2)[0, 0].clamp(0, 1).mul(255).numpy()
            for name, v in out.items()}, c.item()


def write_csv(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(records):
    for group in ("step", "line"):
        by_method = {m: [r for r in records if r["kind"].startswith(group) and r["method"] == m]
                     for m in LABELS}
        def errors(m):
            return np.asarray([r["mae_hr_px"] for r in by_method[m]])
        for m, rows in by_method.items():
            assert len(rows) == 60
            ref = {"hard": "single", "blend": "blend_single"}.get(m, "team")
            d = errors(m) - errors(ref)
            yield dict(group=group, method=m, scenes=len(rows), sections=len(ROWS)*len(rows),
                       mae_hr_px=errors(m).mean(), delta_team=(errors(m)-errors("team")).mean(),
                       comparator=ref, delta_comparator=d.mean(), better=int((d < 0).sum()),
                       same=int((d == 0).sum()), worse=int((d > 0).sum()),
                       unmatched=sum(r["unmatched"] for r in rows),
                       failed_runs=sum(r["failed_runs"] for r in rows),
                       zero_confidence=sum(r["confidence"] == 0 for r in rows),
                       changed_scenes=sum(r["changed_pixels"] > 0 for r in rows))


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checked = check_equivalence()
    base = Team().eval().cpu()
    files = [CKPT / name for name in ("heads.pt", "blend.pt")]
    for path in files:
        if torch.load(path, map_location="cpu", weights_only=True)["seed"] != 100:
            raise ValueError(f"Unexpected seed for {path}")
    staged, joint = (restore(p, "cpu") for p in files)
    results = []
    for k, (kind, slope, offset, truth, hr) in enumerate(scenes()):
        outputs, confidence = predict(degrade(hr, "mixed_q25"), base, staged, joint)
        for name in LABELS:
            image = outputs[name]
            error, failures, runs = locate(image, kind, truth, slope)
            results.append(dict(scene=k, kind=kind, slope=slope, offset=offset, method=name,
                                confidence=confidence, mae_hr_px=error, unmatched=failures,
                                failed_runs=runs, changed_pixels=int((u8(image) != u8(outputs["team"])).sum())))
    assert len(results) == 600
    summary = list(summarize(results))
    meta = dict(seed=100, threshold=float(staged[2]), device="cpu", threads=torch.get_num_threads(),
                versions=dict(numpy=np.__version__, torch=str(torch.__version__), pillow=PIL_VERSION),
                sha256={str(p.relative_to(ROOT)): sha(p) for p in files + [
                    ROOT/"assets/esp.pt", ROOT/"assets/front.pt", ROOT/"assets/correction.py",
                    ROOT/"models.py", Path(__file__).resolve()]},
                source="../ESPCNx2_review_1216/audit/geometry.py",
                source_sha256="ae32f7207269e5f01e755ad0224ec00b72c719520477b91b4f2aa7bdfdcf36a6",
                matched_source_functions=checked,
                methods={"team": "冻结的 B1 与配套 JPEG 校正器",
                         "single": "分阶段方案的直接单头对照", "hard": "分阶段训练的双候选硬选",
                         "blend_single": "联合训练方案的限幅单头对照", "blend": "联合训练的双候选软融合"},
                protocol=[
                    "每类两种极性、五个斜率、六个偏移，共 60 幅。96×96 HR 经半径 0.8 的高斯模糊、双三次减半和 JPEG Q25 编解码。只把解码亮度送入模型。",
                    "在 8 位 HR 输出上取第 12 至 83 行。阶跃取两侧平台亮度中点，宽 2 HR 像素的细线取左右半高交点的中心。记录法向绝对误差，单位为 HR 像素，各场景等权。",
                    "在真值左右各 4 像素内无法唯一匹配规定极性或对比不足时，该截面记 4 像素误差。unmatched 是失败截面总数，failed_runs 是各图连续失败段数之和。",
                    "负的 delta 表示误差降低。硬选和软融合分别与各自的单头比较。其余行与冻结团队模型比较。"],
                limits="仅单种子合成直边和细线。完整 72 行的结果不可与旧中央 8 行直接比较。截面相关，匹配失败不专指漏线，零失败也不能证明自然图没有断边。")
    OUT.mkdir(exist_ok=True)
    write_csv("scenes.csv", results)
    write_csv("summary.csv", summary)
    (OUT / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for r in summary:
        print(r["group"], r["method"], *(round(float(r[k]), 8) for k in
              ("mae_hr_px", "delta_team", "delta_comparator", "unmatched", "failed_runs",
               "zero_confidence", "changed_scenes")))


if __name__ == "__main__":
    run()

