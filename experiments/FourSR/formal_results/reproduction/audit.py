"""Recompute the paired statistics, verify raw rows and checkpoints, and plot formal results."""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

home = Path(__file__).resolve().parents[1]
server = home / "server"
code = server / "FourSR"
sys.path.insert(0, str(code))
from model import Directional, FourSR
from data import _y8
runs = code / "runs/div"
dest = home / "analysis"
dest.mkdir(exist_ok=True)
seeds = [100, 101, 102]
arms = ["full","q_only","hint","neither"]
measures = ["psnr","ssim","edge64","weak_rate"]
main = ["mixed","q25","q80"]
keys = ["image","group","method","q"]

def read(p):
    return pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name, rows):
    pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False, encoding="utf-8-sig")

@lru_cache(maxsize=32)
def indices(n):
    return np.random.default_rng(110).integers(n, size=(10000,n))

def interval(values):
    values = np.asarray(values, dtype=float)
    return np.quantile(values[indices(len(values))].mean(axis=1), [.025,.975])

def verify_training():
    config = json.loads((runs / "training.json").read_bytes())
    manifest = json.loads((code / "div2k_sha256.json").read_bytes())
    assert config["sources"] == {f"{i:04}":manifest[f"{i:04}"] for i in range(1,801)}
    assert (config["steps"],config["batch"],config["div_crops"],config["vimeo_sources"]) == (10000,16,12,0)
    for path, expected in config["code"].items():
        assert digest(code / path) == expected
    assert sum(json.loads((runs/"cache.json").read_bytes())["q_histogram"].values()) == 9600
    result = []
    for seed in seeds:
        protocol = json.loads((runs / str(seed) / "protocol.json").read_bytes())
        torch.manual_seed(seed)
        initial = Directional()
        init_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in initial.parameters())).hexdigest()
        batches = torch.randint(9600,(10000,16),generator=torch.Generator().manual_seed(3000+seed))
        batch_hash = hashlib.sha256(batches.numpy().tobytes()).hexdigest()
        local_match = protocol["initial_sha"] == init_hash and protocol["batch_sha"] == batch_hash
        if not local_match:
            server_rng = json.loads((dest/"rng_server.json").read_bytes())["checks"][str(seed)]
            assert all(protocol[k] == v for k,v in server_rng.items())
        for arm in arms:
            p = runs / str(seed) / (arm + ".pt")
            ck = torch.load(p.with_suffix(".resume"),map_location="cpu",weights_only=True)
            weights = torch.load(p,map_location="cpu",weights_only=True)
            assert ck["protocol"] == protocol and ck["step"] == 10000 and ck["arm"] == arm
            assert all(int(s["step"]) == 10000 for s in ck["opt"]["state"].values())
            assert all(torch.equal(v,ck["net"][k]) and torch.isfinite(v).all() for k,v in weights.items())
            result.append(dict(seed=seed,arm=arm,steps=ck["step"],sha256=digest(p),local_initial_match=protocol["initial_sha"]==init_hash,local_batch_match=protocol["batch_sha"]==batch_hash,**{k:protocol[k] for k in ("params","initial_sha","batch_sha")}))
    save("checkpoints",result)

def verify_scores():
    by_seed, comparisons, interactions, counts = [], [], [], {}
    for tag,n,groups,methods in [("dev",20,3,13),("test",80,6,13),("bsds200",200,6,4)]:
        frames=[]
        for seed in seeds:
            folder = runs/str(seed)/tag
            a=read(folder/"metrics.csv").set_index(keys).sort_index()
            with gzip.open(folder/"rows.json.gz", "rt", encoding="utf8") as source:
                raw = [row for batch in json.load(source) for row in batch]
            b=pd.DataFrame(raw).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True)
            assert a.index.is_unique and len(a)==n*groups*methods
            meta=json.loads((folder/"evaluation.json").read_bytes())
            assert len(meta["sources"])==n and not set(meta["sources"].values()) & set(json.loads((runs/"training.json").read_bytes())["sources"].values())
            assert len(set(a.index.get_level_values("image"))) == n
            if tag!="bsds200":
                first=801 if tag=="dev" else 821
                assert set(a.index.get_level_values("image"))=={f"{i:04}" for i in range(first,first+n)}
            assert a.reset_index().groupby(["group","method"]).size().eq(n).all()
            assert a[["psnr","ssim"]].notna().all().all()
            frames.append(a[measures])
            al=a.reset_index()
            avg=al[al.group.isin(main)].groupby(["image","method"])[measures].mean().reset_index()
            concat=pd.concat([al,avg.assign(group="avg3")])
            for (g,m), vals in concat.groupby(["group","method"]):
                by_seed.append({"dataset":tag,"seed":seed,"group":g,"method":m,**vals[measures].mean().to_dict()})
        merged=read(runs/"mean_100_101_102"/tag/"metrics.csv").set_index(keys).sort_index()
        assert frames[0].index.equals(merged.index) and all(f.index.equals(merged.index) for f in frames)
        arr=np.stack([f.to_numpy() for f in frames])
        np.testing.assert_allclose(arr.mean(axis=0),merged.to_numpy(),rtol=0,atol=5e-13,equal_nan=True)
        for m in ["base","direct"]:
            for f in frames[1:]:
                np.testing.assert_allclose(f.xs(m,level="method"),frames[0].xs(m,level="method"),rtol=0,atol=1e-6,equal_nan=True)
        counts[tag]=len(merged)*3
        obs=merged.reset_index()
        avg=obs[obs.group.isin(main)].set_index(["image","method","group"])[measures]
        avg=(avg.xs(main[0],level="group")+avg.xs(main[1],level="group")+avg.xs(main[2],level="group"))/3
        obs=pd.concat([obs,avg.reset_index().assign(group="avg3")])
        comp=read(runs/"mean_100_101_102"/tag/"comparisons.csv")
        for row in comp[comp.method=="full"].itertuples():
            pivot=obs[obs.group==row.group].pivot(index="image",columns="method",values=row.metric)
            d=(pivot["full"]-pivot[row.ref]).dropna()
            lo,hi=interval(d)
            np.testing.assert_allclose([d.mean(),lo,hi],[row.delta,row.lo,row.hi],atol=2e-11,rtol=0)
            gain=d if row.metric in ("psnr","ssim") else -d
            assert (len(d),(gain>0).sum(),(gain<0).sum(),(gain==0).sum())==(row.n,row.better,row.worse,row.tie)
            comparisons.append(dict(dataset=tag,group=row.group,ref=row.ref,metric=row.metric,full=row.mean,reference=row.base,delta=d.mean(),low=lo,high=hi,wins=row.better,ties=row.tie,losses=row.worse,n=row.n))
        if tag!="dev":
            p=obs.pivot(index="image",columns=["group","method"],values="psnr")
            for g,h in [("q15","q25"),("q25","q80"),("q80","q85")]:
                d=(p[g,"full"]-p[g,"q_only"])-(p[h,"full"]-p[h,"q_only"])
                lo,hi=interval(d)
                interactions.append(dict(dataset=tag,first=g,second=h,delta=d.mean(),low=lo,high=hi))
    save("seed_scores",by_seed)
    save("paired_results",comparisons)
    save("quality_interactions",interactions)
    return counts

def verify_images():
    scores=read(runs/"100/test/metrics.csv").set_index(["image","group","method"])
    rows=[]
    cases=sorted((server/"supplement/cases").iterdir())
    for folder in cases:
        meta=json.loads((folder/"selection.json").read_bytes())
        key=meta["image"]
        ref=np.array(Image.open(folder/"HR_Y.png"),dtype=np.float64)[2:-2,2:-2]
        for m in scores.index.get_level_values("method").unique():
            pred=np.array(Image.open(folder/(m+".png")),dtype=np.float64)[2:-2,2:-2]
            psnr=10*np.log10(255**2/np.mean((pred-ref)**2))
            def smooth(x): return gaussian_filter(x,1.5,radius=5)[5:-5,5:-5]
            x,y=smooth(pred),smooth(ref)
            ssim=np.mean(((2*x*y+6.5025)*(2*(smooth(pred*ref)-x*y)+58.5225))/
                         ((x*x+y*y+6.5025)*(smooth(pred**2)-x*x+smooth(ref**2)-y*y+58.5225)))
            def jumps(t):
                return np.concatenate([(a[:,14::16]-a[:,13:-1:16]).ravel() for a in (t,t.T)])
            r,p=jumps(ref),jumps(pred)
            strong,weak=abs(r)>=64,abs(r)<8
            edge=abs(r[strong]-p[strong]).mean()
            rate=(abs(p[weak])>=16).mean()
            truth=scores.loc[(key,"q25",m)]
            np.testing.assert_allclose([psnr,ssim,edge,rate],truth[measures].to_numpy(float),atol=2e-6,rtol=0)
            rows.append(dict(image=key,method=m,psnr=psnr,ssim=ssim,edge64=edge,weak_rate=rate,
                             signed_jump_magnitude_bias=(np.sign(r[strong])*p[strong]-abs(r[strong])).mean()))
        methods=["HR_Y","LR_Y_nearest","direct","base","q_only","full"]
        panel=Image.new("RGB",(3*390,2*422),"white")
        draw=ImageDraw.Draw(panel)
        try: font=ImageFont.truetype("arial.ttf",22)
        except OSError: font=ImageFont.load_default()
        for i,m in enumerate(methods):
            x=(i%3)*390;y=(i//3)*422
            img=Image.open(folder/(m+"_crop4x.png")).resize((384,384),Image.Resampling.NEAREST)
            panel.paste(img,(x,y+32));draw.text((x+3,y+2),m,fill="black",font=font)
        panel.save(dest/("case_"+folder.name+".png"))
    assert len(rows)==39
    save("image_recalculation",rows)

@torch.inference_mode()
def replay_cases():
    # CPU math is independent of the vGPU convolution backend.
    torch.set_num_threads(3)
    model = FourSR(runs / "100/full.pt").eval()
    rows = []
    for folder in sorted((server / "supplement/cases").iterdir()):
        meta = json.loads((folder/"selection.json").read_bytes())
        with Image.open(folder/"LR_decoded_RGB.png") as im:
            x = _y8(im.convert("RGB"))[None].float() / 255
        result = model(x, meta["q"]).clamp(0,1).mul(255).round().squeeze().numpy()
        expected = np.array(Image.open(folder/"full.png"), dtype=np.float32)
        ref = np.array(Image.open(folder/"HR_Y.png"), dtype=np.float64)[2:-2,2:-2]
        diff = np.abs(result-expected)
        def psnr(im):
            return 10*np.log10(255**2 / np.mean((im[2:-2,2:-2]-ref)**2))
        rows.append(dict(image=meta["image"], seed=100, q=meta["q"], pixels=diff.size,
                         different_pixels=int(np.count_nonzero(diff)), max_gray_diff=float(diff.max()),
                         psnr_delta_db=psnr(result)-psnr(expected)))
        assert diff.max() <= 1 and abs(psnr(result)-psnr(expected)) < .001
    save("cpu_weight_replay", rows)

def plots():
    raw=(server/"job.log").read_text(encoding="utf8").split(" formal training\n",1)[1]
    pts=[dict(seed=int(s),arm=a,step=int(i),loss=float(v)) for s,a,i,v in
         re.findall(r"^(10[012]) (full|q_only|hint|neither) (\d+) ([\d.]+) [\d.]+ s$",raw,re.M)]
    assert len(pts)==240
    save("training_loss",pts)
    frame=pd.DataFrame(pts)
    colors=["#00766e","#bf5b21","#455ca8","#726778"]
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,constrained_layout=True)
    for ax,seed in zip(axes,seeds):
        for arm,col in zip(arms,colors):
            d=frame[(frame.seed==seed)&(frame.arm==arm)]
            ax.plot(d.step,d.loss,label=arm,color=col,alpha=.85,lw=1.5)
        ax.set(title=f"Seed {seed}",xlabel="Update");ax.grid(alpha=.2)
    axes[0].set_ylabel("Minibatch loss at checkpoint");axes[-1].legend(fontsize=8)
    fig.savefig(dest/"training_loss.png",dpi=160);plt.close(fig)
    d=read(dest/"paired_results.csv")
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    qs=[15,25,80,85]
    for j,(tag,title) in enumerate([("test","DIV2K (80)"),("bsds200","BSDS (200)")]):
        def series(ref):
            f=d[(d.dataset==tag)&(d.metric=="psnr")&(d.ref==ref)].set_index("group")
            return f.loc[["q"+str(q) for q in qs]]
        for name,field,ref,col in [("Direct","reference","direct",colors[3]),("Base","reference","base",colors[2]),("Q only","reference","q_only",colors[1]),("Full","full","base",colors[0])]:
            axes[0,j].plot(qs,series(ref)[field],"o-",label=name,color=col)
        v=series("q_only")
        axes[1,j].errorbar(qs,v.delta,yerr=[v.delta-v.low,v.high-v.delta],fmt="o-",capsize=4,color=colors[0])
        axes[1,j].axhline(0,c="gray",ls="--",lw=1)
        axes[0,j].set_title(title)
        for ax in axes[:,j]: ax.set_xticks(qs);ax.grid(alpha=.2)
        axes[1,j].set_xlabel("Fixed JPEG quality")
    axes[0,0].set_ylabel("PSNR-Y (dB)"); axes[1,0].set_ylabel("Full minus Q only (dB), 95% CI")
    axes[0,1].legend(fontsize=9)
    fig.savefig(dest/"jpeg_quality.png",dpi=160);plt.close(fig)

if __name__=="__main__":
    verify_training()
    counts=verify_scores()
    plots()
    if (server/"supplement/cases").is_dir():
        verify_images()
        replay_cases()
    else:
        print("Full-resolution cases absent. Skipped image checks and CPU replay.")
    print("Verified checkpoints, raw measurements, paired comparisons", counts)
