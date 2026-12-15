"""Re-evaluation on known DIV2K whole originals. No optimization against these images."""
from blend import mixed,controlled
from dataset import *
from judge import score,fast_score,paired
import csv,time,sys
from skimage import data
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
device='cuda' if torch.cuda.is_available() else 'cpu'
OUT=ROOT/'evaluation'
OUT.mkdir(exist_ok=True)

def csvout(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def u8(a):return a.clamp(0,1).mul(255).round()
def save(p,a):Image.fromarray(u8(a)[0,0].byte().cpu().numpy()).save(p)
def img(a):return F.pixel_shuffle(a,2)
def oracle(base,l,r,truth):
    # Only for diagnosis. Independent squared-error minimization per nonoverlapping 2x2 cell.
    target=u8(F.pixel_unshuffle(truth,2))
    costs=torch.stack([(u8(z)-target).square().sum(1) for z in (base,base+l,base+r)],1)
    k=costs.argmin(1,keepdim=True)
    return base+l*(k==1)+r*(k==2),k

def compute(z,b,c,net,extra):
    (duo,single,t),(joint,ctrl,_)=net
    h,l,r=duo.generate(z,c);s=duo.scores(h,b,l,r)
    selected,pick=decide(b,l,r,s,t)
    mix,ll,rr,ss=mixed(joint,z,b,c)
    predictions={'direct':b+single(z,c),'select':selected,'one':b+controlled(ctrl(z,c)),'blend':mix}
    if extra:
        predictions.update(left=b+l,right=b+r,raw_soft=soft(b,l,r,s),uniform=b+(ll+rr)/3,blend_hard=decide(b,ll,rr,ss,0.)[0])
    return predictions,pick,(l,r),(ll,rr)
def load(seed):
    return tuple(restore(ROOT/'runs'/str(seed)/f,device) for f in ('heads.pt','blend.pt'))

@torch.inference_mode()
def camera(team,nets):
    dest=ROOT/'camera';dest.mkdir(exist_ok=True)
    with Image.open(Path(data.data_dir)/'camera.png') as orig:
        truth,inputs=whole(orig,'camera')
        assert orig.size==(512,512)
    truth=truth.to(device);low=inputs['mixed_q25'].to(device)
    save(dest/'reference.png',truth);save(dest/'input.png',low)
    c=pixel_confidence(low);z,b=team.feature(low,c)
    pred,_,_,_=compute(z,b,c,nets,True)
    outputs={'bicubic':F.interpolate(low,scale_factor=2,mode='bicubic',align_corners=False,antialias=True),
             'plain':team.esp(low),'team':img(b),**{k:img(v) for k,v in pred.items()}}
    result=[]
    for m,v in outputs.items():
        save(dest/(m+'.png'),v)
        result.append(dict(method=m,confidence=float(c.item()),**score(v,truth)))
    csvout(dest/'metrics.csv',result)
    print('Full camera 512x512',[(r['method'],round(r['psnr'],5))for r in result],flush=True)
def compare(rows):
    # Include SSIM for primary endpoints only. Empty means no SSIM was computed.
    results=[]
    for g in sorted(set(r['group']for r in rows)):
        gr=[r for r in rows if r['group']==g]
        for method in sorted(set(r['method'] for r in gr)):
            part=[r.copy() for r in gr if r['method'] in (method,'team')]
            if any(r['ssim'] is None for r in part):
                for r in part:r['ssim']=None
            vals=paired(part);results.extend(r for r in vals if r['method']==method)
    return results
@torch.inference_mode()
def main():
    team=Team().to(device)
    nets={s:load(s) for s in (100,101,102)}
    camera(team,nets[100])
    if '--camera' in sys.argv:return
    checks()
    cache={r['image']:r['source_sha256']for r in manifest('test')['records']}
    frozen={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'runs').glob('*/*.pt'))}
    frozen.update({f:sha(ROOT/f) for f in ['dataset.py','evaluate.py','judge.py','train.py','models.py','blend.py']})
    config=dict(hashes=frozen,evaluation='existing DIV2K validation IDs 0821-0900; seed 100 primary; mixed_q25 primary, mixed_q80 & clean controls',device=device)
    cpath=OUT/'protocol.json'
    if cpath.exists():assert json.loads(cpath.read_bytes())==config
    else:cpath.write_text(json.dumps(config,indent=2))
    raw=OUT/'by_image';raw.mkdir(exist_ok=True)
    rows=[];audit=[];start=time.time()
    for i in range(821,901):
        name=f'{i:04d}';path=TEST/(name+'.png')
        assert sha(path)==cache[i]
        saved=raw/(name+'.json')
        if saved.exists():
            d=json.loads(saved.read_bytes());rows+=d['rows'];audit+=d['diagnostics'];continue
        local=[];details=[]
        with Image.open(path) as im:truth,inputs=whole(im,name)
        truth=truth.to(device)
        for group,low in inputs.items():
            x=low.to(device)
            c=pixel_confidence(x)
            z,b=team.feature(x,c)
            zero=float(c)==0.
            score0=score(img(b),truth)
            def record(k,output,full):
                if zero and k not in ('bicubic','plain'):
                    assert torch.equal(u8(output),u8(img(b)))
                    score1=score0.copy()
                    if not full:score1['ssim']=None
                else:score1=(score if full else fast_score)(output,truth)
                local.append(dict(image=name,group=group,method=k,confidence=float(c),**score1))
            local.append(dict(image=name,group=group,method='team',confidence=float(c),**score0))
            record('plain',team.esp(x),True)
            record('bicubic',F.interpolate(x,scale_factor=2,mode='bicubic',align_corners=False,antialias=True),False)
            for seed,net in nets.items():
                if seed!=100 and group!='mixed_q25':continue
                extra=seed==100 and group=='mixed_q25'
                predictions,pick,(l,r),(ll,rr)=compute(z,b,c,net,extra)
                for k,v in predictions.items():
                    record(k if seed==100 else k+'_'+str(seed),img(v),seed==100 and k in ('direct','select','blend','one'))
                if extra:
                    best,ideal=oracle(b,l,r,truth)
                    record('oracle',img(best),False)
                    bestjoint,_=oracle(b,ll,rr,truth)
                    record('oracle_blend',img(bestjoint),False)
                    def cellpen(v):
                        return (u8(v)-u8(F.pixel_unshuffle(truth,2))).square().sum(1,True)[:,:,1:-1,1:-1]
                    e0=cellpen(b);es=cellpen(predictions['select']);eb=cellpen(best)
                    ed=pick[:,:,1:-1,1:-1]!=0
                    details.append(dict(image=name,cells=e0.numel(),edited=int(ed.sum()),better=int((es<e0).sum()),worse=int((es>e0).sum()),
                         oracle_improves=int((eb<e0).sum()),left_wins=int((ideal[:,:,1:-1,1:-1]==1).sum()),right_wins=int((ideal[:,:,1:-1,1:-1]==2).sum())))
            del z,b
        rows+=local;audit+=details
        tmp=saved.with_suffix('.tmp');tmp.write_text(json.dumps(dict(rows=local,diagnostics=details),allow_nan=False))
        tmp.replace(saved)
        if i in (821,822) or i%10==0:print(name,len(rows),'seconds',round(time.time()-start,1),'VRAM peak MB',round(torch.cuda.max_memory_allocated()/2**20) if device=='cuda' else 0,flush=True)
    summary=compare(rows)
    csvout(OUT/'per_image.csv',rows);csvout(OUT/'summary.csv',summary);csvout(OUT/'selection.csv',audit)
    for s in summary:
        print(s['group'],s['method'],'PSNR',round(s['mean_psnr'],6),'delta',round(s['delta_psnr'],6),'edge delta',round(s['delta_edge64'],4),flush=True)
if __name__=='__main__':main()

