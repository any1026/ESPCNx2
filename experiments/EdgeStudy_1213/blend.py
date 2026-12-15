"""Second, development-motivated experiment. Single and dual trained together on same 64 images."""
from train import *

def controlled(d):
    # Bound every residual to eight intensity levels.
    return (8/255)*torch.tanh(d*(255/8))
def mixed(net,z,b,c):
    h,l,r=net.generate(z,c)
    l,r=controlled(l),controlled(r)
    s=net.scores(h,b,l,r)
    return soft(b,l,r,s),l,r,s
def targetloss(y,t):
    # Robust fidelity and differences along both axes, including inter-cell jumps.
    y=F.pixel_shuffle(y,2)[:,:,2:-2,2:-2]*255
    t=F.pixel_shuffle(t,2)[:,:,2:-2,2:-2]*255
    err=y-t
    cost=(err.square()+1.).sqrt().mean()+.004*err.square().mean()
    for ax in (-1,-2):
        de=err.diff(dim=ax)
        cost=cost+.08*((de.square()+1.).sqrt()*(1.+(t.diff(dim=ax).abs()/64.).clamp_max(1))).mean()
    return cost

@torch.no_grad()
def review(dev,duo,single):
    d,ids,q=dev;agg={}
    for idx in torch.arange(len(ids),device=device).split(32):
        z,b,t,c=gather(d,idx)
        m,l,r,s=mixed(duo,z,b,c)
        outputs=dict(team=b,one=b+controlled(single(z,c)),blend=m,uniform=b+(l+r)/3,choose=decide(b,l,r,s,0.)[0])
        for key,v in outputs.items():
            er=(v.clamp(0,1).mul(255).round()/255-t)[:,:,1:-1,1:-1]
            agg.setdefault(key,[]).append(-10*er.square().mean((1,2,3)).clamp_min(1e-12).log10())
    agg={k:torch.cat(v) for k,v in agg.items()}
    vals={}
    for k,x in agg.items():
        delta=x-agg['team']
        vals[k]=[float(delta[q==i].mean())for i in (0,1)]
    return vals

def fit(train,dev,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    bundle=ROOT/'runs'/str(seed)
    duo=Alternatives().to(device);single=Direct().to(device)
    opt=torch.optim.Adam(duo.parameters(),lr=.002)
    ctl=torch.optim.Adam(single.parameters(),lr=.002)
    cache,ids,q=train
    log=[]
    tic=time.time()
    for n in range(2250):
        ix=torch.randint(len(ids),(16,),device=device)
        z,b,t,c=gather(cache,ix)
        lr(opt,n,2250,.002);lr(ctl,n,2250,.002)
        v,l,r,s=mixed(duo,z,b,c)
        sign=preference(b,t)
        aux=((1-sign)*((b+l-t)*255).abs().mean(1)+(1+sign)*((b+r-t)*255).abs().mean(1))*.5
        # Promote complementary candidates while scoring the actual combined reconstruction.
        loss=targetloss(v,t)+.25*aux[:,1:-1,1:-1].mean()
        ctrl=targetloss(b+controlled(single(z,c)),t)
        for nn_,o,f in [(duo,opt,loss),(single,ctl,ctrl)]:
            o.zero_grad(set_to_none=True);f.backward()
            clip_grad_norm_(nn_.parameters(),1.);o.step()
        if (n+1)%750==0:
            vals=review(dev,duo,single)
            log.append(dict(step=n+1,development=vals,train=[float(loss.detach()),float(ctrl.detach())]))
            print(seed,n+1,round(time.time()-tic,2),vals,flush=True)
    torch.save(dict(dual=duo.cpu().state_dict(),single=single.cpu().state_dict(),threshold=0.,seed=seed),bundle/'blend.pt')
    (bundle/'blend_dev.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':
    checks()
    (ROOT/'runs'/'blend_config.json').write_text(json.dumps(dict(hash=sha(ROOT/'blend.py'),steps=2250,seed=[100,101,102],selected=2250,residual_limit=8),indent=2))
    team=Team().to(device);tr=datacache(team,device,'train');dev=datacache(team,device,'dev')
    for seed in [100,101,102]:
        if not (ROOT/'runs'/str(seed)/'blend.pt').exists():fit(tr,dev,seed)

