"""End-to-end evaluation. No training. Image-paired bootstrap, predeclared variants."""
from couple import *
from dataset import TEST,manifest,whole,Image
from judge import score
from contour_check import collect
from skimage import data
import csv
R=OUT/'results'
def tab(name,rows):strong.table(R/(name+'.csv'),rows)
def q8(y):return y.clamp(0,1).mul(255).round()
def hr(x):return F.pixel_shuffle(x,2)
@torch.inference_mode()
def predictions(team,nets,prev,x,full):
    c=pixel_confidence(x)
    z,b=team.feature(x,c)
    out={'team':b,'one':strong.compute(z[:,:32],b,c,prev,'one'),'blend':strong.compute(z[:,:32],b,c,prev,'blend')}
    for (seed,key),network in nets.items():
        if not full and seed!=100:continue
        value,mu,ac,patterns,w=network(z,b,c)
        name=key if seed==100 else key+'_'+str(seed)
        out[name]=value
        if key=='coupled' and seed==100 and full:
            assert ac.sum(1).abs().max()<1.e-6
            out['mean_only']=b+mu
            out['detail_only']=b+ac
            out['uniform']=b+mu+(patterns[1]+patterns[2])/3
            out['no_mean_old']=out['blend']-(out['blend']-b).mean(1,keepdim=True)
            out['mean_only_old']=b+(out['blend']-b).mean(1,keepdim=True)
    if float(c)==0.:
        for m in out:assert torch.equal(q8(out[m]),q8(b))
    return out
def paired(rows,group,method,ref):
    def get(k):return {r['image']:r for r in rows if r['group']==group and r['method']==k}
    a,b=get(method),get(ref)
    assert len(a)==80 and a.keys()==b.keys()
    result={'group':group,'method':method,'ref':ref}
    for k in ('psnr','ssim','edge64','weak_rate','mean_mse','detail_mse','location'):
        if not all(a[i].get(k)!=None and b[i].get(k)!=None for i in a):
            for s in ['_avg','_delta','_lo','_hi','_better','_worse']:result[k+s]=None
            continue
        x,y=np.array([(a[i][k],b[i][k])for i in sorted(a)],dtype=float).T
        d=x-y;sign=1 if k in ('ssim','psnr') else -1
        lo,hi=np.quantile(np.random.default_rng(110).choice(d,(10000,len(d))).mean(1),[.025,.975])
        for s,v in zip(['_avg','_delta','_lo','_hi','_better','_worse'],(x.mean(),d.mean(),lo,hi,int((d*sign>0).sum()),int((d*sign<0).sum()))):result[k+s]=v
    return result
def summarize(rows):
    out=[]
    for g in ('mixed_q25','mixed_q80','clean'):
        methods=sorted(set(r['method'] for r in rows if r['group']==g))
        pairs=[(m,'team')for m in methods]
        pairs+=[('coupled','blend'),('coupled','one'),('coupled','single'),('coupled','nocue')]
        if g=='mixed_q25':
            pairs+=[('blend','mean_only_old'),('coupled','mean_only'),('coupled','uniform')]
            pairs+=[('coupled_'+str(s),k+'_'+str(s))for s in (101,102) for k in ('nocue','single')]
        for m,b in pairs:
            res=paired(rows,g,m,b)
            out.append(res)
            if g!='clean':print(g,m,b,*[round(res[key],6)if res[key]!=None else '-'for key in ('psnr_avg','psnr_delta','psnr_lo','psnr_hi','edge64_delta','mean_mse_delta','detail_mse_delta','location_delta')],flush=True)
    tab('paired',out)
@torch.inference_mode()
def run():
    R.mkdir(exist_ok=True)
    by=R/'records';by.mkdir(exist_ok=True)
    files=[Path(__file__),OUT/'couple.py',BASE/'strong.py',BASE/'judge.py',BASE/'dataset.py',BASE/'contour_check.py',BASE/'strong/runs/100/blend.pt']+[netfile(s,m)for s in SEEDS for m in MODES]
    protocol=dict(frozen_sha256=[sha(p)for p in files],torch=str(torch.__version__),device=device,statistics='8-bit Y, HR border 2 excluded. Cell error is split into squared mean + mean square deviation about the mean per aligned 2x2. Average per image then over images. Position uses existing HR-only isolated staircase method. Paired bootstrap over 80 images, seed 110, 10000 draws.')
    lock=R/'protocol.json'
    if lock.exists():assert json.loads(lock.read_bytes())==protocol
    else:lock.write_text(json.dumps(protocol,indent=2))
    team=Front().to(device);prev=strong.load(100,device)
    nets={(s,m):load(s,m) for s in SEEDS for m in MODES}
    ids={r['image']:r['source_sha256'] for r in manifest('test')['records']}
    tic=time.time();rows=[]
    for i in range(820,901):
        sample=i==820
        name='camera' if sample else f'{i:04d}'
        saved=by/(name+'.json')
        if saved.exists() and not sample:
            rows+=json.loads(saved.read_bytes());continue
        path=Path(data.data_dir)/'camera.png' if sample else TEST/(name+'.png')
        if not sample:assert sha(path)==ids[i]
        with Image.open(path)as im:truth,inputs=whole(im,name)
        truth=truth.to(device)
        target=F.pixel_unshuffle(q8(truth),2)[:,:,1:-1,1:-1]
        local=[]
        for g,low in inputs.items():
            if sample and g!='mixed_q25':continue
            full=g=='mixed_q25'
            out=predictions(team,nets,prev,low.to(device),full)
            subjects=('team','one','blend','nocue','single','coupled','mean_only')
            contours={}
            if full:
                cc=lambda x:q8(x)[0,0,2:-2,2:-2]
                vals=collect(cc(truth),[cc(hr(out[k]))for k in subjects])
                contours={k:err/count for k,(count,_,err,_) in zip(subjects,vals)if count}
            for k,p in out.items():
                delta=q8(p)[:,:,1:-1,1:-1]-target
                mean=delta.mean(1,True)
                dc=float(mean.square().mean(dtype=torch.float64))
                ac=float((delta-mean).square().mean(dtype=torch.float64))
                v=hr(p);metrics=score(v,truth)
                assert abs(metrics['psnr']+10*np.log10((dc+ac)/(255*255)))<.00004
                local.append(dict(image=name,group=g,method=k,**metrics,mean_mse=dc,detail_mse=ac,location=contours.get(k)))
                if sample:
                    cam=R/'camera';cam.mkdir(exist_ok=True)
                    strong.save_image(cam/(k+'.png'),v)
            del out
        if sample:
            tab('camera',local);continue
        rows+=local
        temp=saved.with_suffix('.tmp');temp.write_text(json.dumps(local,allow_nan=False));temp.replace(saved)
        if i==821 or i%10==0:print(name,len(rows),round(time.time()-tic,1),flush=True)
    tab('per_image',rows)
    summarize(rows)
if __name__=='__main__':run()

