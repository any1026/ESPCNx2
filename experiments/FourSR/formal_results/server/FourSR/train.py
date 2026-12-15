"""Paired, fixed-step training of four equally sized heads, no test-set selection."""
import argparse,copy,hashlib,json,math,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import PIL, numpy as np
from model import *
from data import train_paths,patches,_label

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sign(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def save(obj,p):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp);os.replace(tmp,p)
def record(obj,p):
    if p.exists():
        if json.loads(p.read_text(encoding='utf8'))!=obj:
            raise RuntimeError(f'Run definition changed. Use a different --out. {p}')
    else:
        p.write_text(json.dumps(obj,indent=2),encoding='utf8')
def code_hashes():
    return {p.relative_to(ROOT).as_posix():sha(p) for d in (ROOT,ROOT/'assets',ROOT/'cross_block',ROOT/'cross_block/weights')
            for p in d.iterdir() if p.is_file() and (p.suffix=='.pt' or (p.suffix=='.py' and (d!=ROOT or p.stem in ('model','train','data'))))}
def check_data(paths,ndiv):
    ref=json.loads((ROOT/'div2k_sha256.json').read_bytes())
    fingerprints={}
    for i,p in enumerate(paths):
        key=_label(p);digest=sha(p)
        if i<ndiv and ref[key]!=digest:raise ValueError(f'Unexpected DIV2K file {p}')
        fingerprints[key]=digest
    if len(fingerprints)!=len(paths):raise ValueError('Duplicate input ID')
    return fingerprints

@torch.no_grad()
def cache(net,paths,ndiv,n,dev):
    # Preserve the JPEG grid by evaluating block operations before any LR crop.
    # Group by actual quality so that each tensor batch uses exactly one table.
    def sample(pair):
        i,p=pair
        return patches(p,n if i<ndiv else 4,3100)
    with ThreadPoolExecutor(max_workers=4) as pool:
        packs=list(pool.map(sample,enumerate(paths)))
    low,high,q=zip(*packs);low=torch.cat(low);high=torch.cat(high)
    q=np.concatenate(q);del packs
    total=len(q);print('cache samples',total,'qualities',len(set(q)),flush=True)
    z=torch.empty(total,35,48,48,dtype=torch.float16,device=dev)
    b=torch.empty(total,4,48,48,device=dev)
    c=torch.empty(total,1,1,1,device=dev)
    t=torch.empty_like(b)
    rng=np.random.default_rng(431)
    crops=rng.integers(3,14,size=(total,2));crops[::2]=8
    for level in sorted(set(q)):
        ids=np.flatnonzero(q==level)
        for start in range(0,len(ids),32):
            k=ids[start:start+32]
            x=low[k].to(dev).float()/255
            delta=net.cross_delta(x,int(level))
            u,v=crops[k].T
            def cut(pix,mult):
                return torch.stack([pix[i,:,y*mult:(y+48)*mult,x0*mult:(x0+48)*mult] for i,(x0,y) in enumerate(zip(u,v))])
            x=cut(x,1);cc=pixel_confidence(x)
            features,pred=net.features(x,cc)
            z[k,:33]=features.half();z[k,33]=float((100-level)/100)
            z[k,34:]=cut(delta,1).half();b[k]=pred;c[k]=cc
            t[k]=F.pixel_unshuffle(cut(high[k].to(dev),2).float()/255,2)
    if not z[:,34].abs().mean().item()>0:raise ValueError('No cross-block information')
    return (z,b,c,t),dict(q_histogram={str(i):int(m) for i,m in Counter(q).items()},patch_signature=hashlib.sha256(low.numpy().tobytes()+q.tobytes()+crops.tobytes()).hexdigest(),confidence=float(c.mean()))

def train(a):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    dev=a.device
    if dev=='cuda' and not torch.cuda.is_available(): raise RuntimeError('No CUDA. CPU smoke test: --device cpu --mode smoke')
    if a.mode=='pilot':
        if a.vimeo:raise ValueError('pilot uses 64 DIV2K only')
        paths=[a.div/'DIV2K_train_HR'/f'{i:04d}.png' for i in range(1,65)]
        ndiv,n,steps=64,64,2250
    else:
        paths=train_paths(a.div,a.vimeo,a.mode=='smoke')
        ndiv,n,steps=(4,4,8) if a.mode=='smoke' else (800,8 if a.vimeo else 12,10000)
    start=time.time()
    steps=a.steps or steps
    if steps<=0: raise ValueError('steps must be positive')
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    meta=dict(mode=a.mode,div_sources=ndiv,vimeo_sources=len(paths)-ndiv,div_crops=n,vimeo_crops=4 if a.vimeo else 0,steps=steps,batch=16,device=dev,
              versions=[str(torch.__version__),PIL.__version__,np.__version__],code=code_hashes(),sources=check_data(paths,ndiv),
              model='35: 32 trunk + correction delta + Q + block delta. All components frozen except the shared stem and two directional branches.',patch_seed=3100)
    record(meta,out/'training.json')
    net=FourSR().to(dev)
    data,info=cache(net,paths,ndiv,n,dev)
    record(info,out/'cache.json')
    print('features ready',round(time.time()-start,1),'s',flush=True)
    for seed in a.seeds:
        torch.manual_seed(seed)
        init=Directional()
        idx=torch.randint(len(data[0]),(steps,16),generator=torch.Generator().manual_seed(3000+seed))
        target=out/str(seed);target.mkdir(exist_ok=True)
        protocol=dict(config=sign(meta),seed=seed,initial_sha=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in init.parameters())).hexdigest(),batch_sha=hashlib.sha256(idx.numpy().tobytes()).hexdigest(),params=sum(p.numel() for p in init.parameters()))
        record(protocol,target/'protocol.json')
        idx=idx.to(dev)
        for arm in a.arms:
            result=target/(arm+'.pt');ckpt=target/(arm+'.resume')
            if result.exists():
                if not ckpt.exists():raise ValueError(f'Unverified {result}')
                state=read(ckpt)
                if state['step']!=steps or state['protocol']!=protocol or state['arm']!=arm or any(not torch.equal(v,read(result)[k]) for k,v in state['net'].items()): raise ValueError(f'Checkpoint mismatch {result}')
                print(seed,arm,'already complete',flush=True);continue
            head=copy.deepcopy(init).to(dev)
            opt=torch.optim.Adam(head.parameters(),lr=.002);first=0
            if ckpt.exists():
                state=read(ckpt)
                if state['protocol']!=protocol or state['arm']!=arm:raise ValueError('incompatible checkpoint')
                head.load_state_dict(state['net']);opt.load_state_dict(state['opt']);first=state['step']
            for i in range(first,steps):
                z,b,c,t=(u[idx[i]].float() for u in data)
                opt.param_groups[0]['lr']=.002*(.15+.425*(1+math.cos(math.pi*i/steps)))
                opt.zero_grad(set_to_none=True)
                cost=loss(head(z,b,c,arm),b,t)
                cost.backward()
                nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
                if (i+1)%500==0 or i+1==steps:
                    if not math.isfinite(float(cost.detach())):raise ValueError('nonfinite loss')
                    print(seed,arm,i+1,round(float(cost.detach()),6),round(time.time()-start,1),'s',flush=True)
                    save(dict(step=i+1,net=head.state_dict(),opt=opt.state_dict(),protocol=protocol,arm=arm),ckpt)
            save(head.cpu().state_dict(),result)
    print('training complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--div',type=Path,required=True)
    p.add_argument('--vimeo',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['smoke','pilot','formal'],default='formal')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--steps',type=int)
    p.add_argument('--seeds',nargs='+',type=int,default=[100])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    train(p.parse_args())

