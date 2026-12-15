"""Independent AI-assisted pilot. Existing front/ESPCN weights never updated.
Seed 100 is primary. Secondary seeds vary initialization and patch order only.
"""
from dataset import *
import time,sys,csv,platform
from PIL import __version__ as pillow
from torch.nn.utils import clip_grad_norm_
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.deterministic=True
torch.set_num_threads(3)
THRESHOLDS=[0.,.005,.01,.02,.04,.08,.16,.32,.64]
GEN=1500
RANK=750
BATCH=16
def lr(opt,i,n,rate):
    r=rate*(.15+.85*(1+np.cos(np.pi*i/n))*.5)
    for item in opt.param_groups:item['lr']=float(r)

def err4(u):
    # Squared subpixel error and first differences within each 2-by-2 cell.
    a,b,c,d=u.unbind(1)
    g=((a-b).square()+(a-c).square()+(b-d).square()+(c-d).square())*.25
    return u.square().mean(1)+.18*g

def preference(base,target):
    # Compare the local error to the translation derivative of the stronger axis.
    # This is a proxy for direction, not measured optical flow.
    p=F.pixel_shuffle(base,2)
    gx=F.pad(p[:,:,:,2:]-p[:,:,:,:-2],(1,1,0,0))
    gy=F.pad(p[:,:,2:,:]-p[:,:,:-2,:],(0,0,1,1))
    x=F.pixel_unshuffle(gx,2); y=F.pixel_unshuffle(gy,2)
    d=torch.where(x.abs().mean(1,True)>y.abs().mean(1,True),x,y)
    shift=((base-target)*d).mean(1)/(d.square().mean(1)+.001)
    return shift.mul(6).tanh()*.65

def gather(cache,idx):
    z,b,t,c=(a[idx] for a in cache)
    return z.float(),b,t,c

def interior(x):return x[...,2:-2,2:-2]

@torch.no_grad()
def validate(dev,duo,single):
    cache,ids,q=dev
    scores={};changed={}
    for idx in torch.arange(len(ids),device=device).split(32):
        z,b,t,c=gather(cache,idx)
        h,l,r=duo.generate(z,c)
        s=duo.scores(h,b,l,r)
        out={'team':b,'single':b+single(z,c),'left':b+l,'right':b+r,'soft':soft(b,l,r,s)}
        for threshold in THRESHOLDS:
            value,pick=decide(b,l,r,s,threshold)
            out[str(threshold)]=value
            changed.setdefault(str(threshold),[]).append((pick>0).float().mean((1,2,3)))
        for k,v in out.items():
            err=(v.clamp(0,1).mul(255).round()/255-t)
            mse=interior_hr=err[:,:,1:-1,1:-1].square().mean((1,2,3))
            scores.setdefault(k,[]).append(-10*mse.clamp_min(1e-12).log10())
    scores={k:torch.cat(v) for k,v in scores.items()}
    vals={}
    for k,v in scores.items():
        d=v-scores['team']
        vals[k]={'Q25':float(d[q==0].mean()),'Q80':float(d[q==1].mean())}
        if k in changed:vals[k]['edited']=float(torch.cat(changed[k]).mean())
    # Equal weight on two development conditions. Resolve ties by fewer edits.
    th=max(THRESHOLDS,key=lambda a:(vals[str(a)]['Q25']+vals[str(a)]['Q80'],a))
    return th,vals

def run(seed,train,dev,out):
    tic=time.time();random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    duo=Alternatives().to(device)
    direct=Direct().to(device)
    assert sum(p.numel() for p in duo.parameters())==4301
    assert sum(p.numel() for p in direct.parameters())==4229
    cache,ids,_=train
    idx0=torch.where(ids<=48)[0];idx1=torch.where(ids>48)[0]
    assert len(idx0)==3072 and len(idx1)==1024
    log=[]
    gen=list(duo.neighborhood.parameters())+list(duo.heads.parameters())
    opt=torch.optim.Adam(gen,lr=.003)
    opt1=torch.optim.Adam(direct.parameters(),lr=.003)
    opt2=torch.optim.Adam(duo.rank.parameters(),lr=.003)
    for step in range(GEN+RANK):
        stage=step>=GEN
        if step==GEN:
            duo.neighborhood.requires_grad_(False);duo.heads.requires_grad_(False)
        ids0=idx1 if stage else idx0
        idx=ids0[torch.randint(len(ids0),(BATCH,),device=device)]
        z,b,t,c=gather(cache,idx)
        # Same batches and total updates for the 4,229-parameter direct control.
        lr(opt1,step,GEN+RANK,.002)
        pred=direct(z,c)
        loss1=interior(err4((b+pred-t)*16)).mean()
        opt1.zero_grad(set_to_none=True);loss1.backward()
        clip_grad_norm_(direct.parameters(),1.);opt1.step()
        h,l,r=duo.generate(z,c)
        if not stage:
            lr(opt,step,GEN,.003)
            sign=preference(b,t)
            lhs=err4((b+l-t)*16)
            rhs=err4((b+r-t)*16)
            center=err4((b+.5*(l+r)-t)*16)
            loss=interior(.5*center+.25*((1-sign)*lhs+(1+sign)*rhs)).mean()
            optimizer=opt;params=gen
        else:
            lr(opt2,step-GEN,RANK,.004)
            s=duo.scores(h,b,l,r)
            e0=err4((b-t)*16)
            costs=torch.stack([e0,err4((b+l-t)*16),err4((b+r-t)*16)],1)
            # Learn relative quality on separate training images; no HR in forward().
            target=(e0[:,None]-costs).div(.08+.2*e0[:,None]).clamp(-4,4)
            delta=s-s[:,:1]
            loss=interior(F.smooth_l1_loss(delta[:,1:],target[:,1:],reduction='none',beta=.25)).mean()
            optimizer=opt2;params=duo.rank.parameters()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        clip_grad_norm_(params,1.);optimizer.step()
        if step==0 or (step+1)%250==0:
            val=[step+1,'selection' if stage else 'generation',float(loss.detach()),float(loss1.detach()),time.time()-tic]
            print(seed,*val,flush=True);log.append(val)
            assert np.isfinite(val[2:]).all()
    threshold,devtable=validate(dev,duo,direct)
    print('dev',seed,threshold,json.dumps(devtable),flush=True)
    target=out/str(seed);target.mkdir(exist_ok=True)
    torch.save(dict(dual=duo.cpu().state_dict(),single=direct.cpu().state_dict(),threshold=threshold,seed=seed),target/'heads.pt')
    (target/'development.json').write_text(json.dumps(devtable,indent=2))
    with (target/'training.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['step','stage','dual_objective','single_objective','seconds']);w.writerows(log)
if __name__=='__main__':
    seeds=[int(x) for x in sys.argv[1:]] or [100,101,102]
    out=ROOT/'runs';out.mkdir(exist_ok=True)
    if any((out/str(i)/'heads.pt').exists() for i in seeds):raise SystemExit('Use an empty runs directory for a fresh replication.')
    checks();team=Team().to(device)
    info=dict(seed=seeds,primary=100,torch=str(torch.__version__),numpy=np.__version__,pillow=pillow,python=platform.python_version(),
              gpu=torch.cuda.get_device_name() if device=='cuda' else 'cpu',gen=GEN,rank=RANK,batch=BATCH,thresholds=THRESHOLDS,
              sources={k:sha(ROOT/k) for k in ['models.py','dataset.py','train.py','assets/esp.pt','assets/front.pt','assets/correction.py']},
              arrays={k:manifest(k)['contexts_sha256'] for k in ['train','dev','test']})
    (out/'train_config.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    train=datacache(team,device,'train');dev=datacache(team,device,'dev')
    for seed in seeds:run(seed,train,dev,out)

