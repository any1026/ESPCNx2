"""Follow-up on already used DIV2K validation images. Train new heads only.
A codec confidence scalar gates every added correction. No metadata at inference.
"""
import sys,json,time
from pathlib import Path
OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'EdgeStudy_1213'
if not BASE.is_dir():BASE=OUT/'EdgeStudy_1213'
sys.path.insert(0,str(BASE))
import strong,blend
from dataset import torch,nn,F,np,checks,datacache,pixel_confidence,apply_correction,sha
from train import lr,preference
from blend import targetloss,controlled
device=blend.device
SEEDS=(100,101,102)
MODES=('nocue','coupled','single')
STEPS=2250
class Front(strong.Team):
    def feature(self,x,c):
        cleaned=apply_correction(x,self.front(x),c)
        net=self.backbone
        f2=net.relu(net.conv2(net.relu(net.conv1(cleaned))))
        z=self.block(f2,net.relu(net.conv3(f2)),'predicted').modulated
        # Same gate and clipped correction as B. Only the extra signal is appended.
        return torch.cat((z,(cleaned-x)*8),1),net.conv4(z)
class Refiner(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.shared=nn.Sequential(nn.Conv2d(33,13,3,padding=1),nn.LeakyReLU(.1))
        self.coeff=nn.Conv2d(13,4 if mode=='single' else 7,1)
        # Same local score function, learns how much of each detail pattern to add.
        self.scorer=nn.Sequential(nn.Conv2d(21,4,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(4,1,1))
    def pattern(self,a,c):
        # Three independent zero-sum spatial patterns in each two by two block.
        h,v,d=a.chunk(3,1)
        out=torch.cat((h+v+d,-h+v-d,h-v-d,-h-v+d),1)
        out=c*out/80
        return out/(1+out.abs().amax(1,keepdim=True)*(255/8))
    def forward(self,z,b,c):
        if self.mode=='nocue':z=torch.cat((z[:,:32],torch.zeros_like(z[:,32:])),1)
        feat=self.shared(z*12)
        raw=self.coeff(feat)
        mean=controlled(c*raw[:,:1]/64)
        p=self.pattern(raw[:,1:4],c)
        vals=[torch.zeros_like(p),p]
        if self.mode!='single':vals.append(self.pattern(raw[:,4:7],c))
        ctx=torch.cat((feat,b*2-1),1)
        scores=self.scorer(torch.cat([torch.cat((ctx,v*64),1) for v in vals],0))
        w=torch.cat(scores.chunk(len(vals),0),1).softmax(1)
        ac=w[:,1:2]*p
        if len(vals)==3:ac=ac+w[:,2:3]*vals[2]
        return b+mean+ac,mean,ac,vals,w
def netfile(seed,mode):return OUT/'weights'/str(seed)/(mode+'.pt')
def load(seed,mode):
    model=Refiner(mode)
    model.load_state_dict(torch.load(netfile(seed,mode),map_location='cpu',weights_only=True))
    return model.to(device).eval()
def batch(d,i):
    z,b,t,c=(v[i]for v in d)
    return z.float(),b,t,c
@torch.no_grad()
def dev_stats(net,d,q):
    vals=[]
    for i in torch.arange(len(q),device=device).split(24):
        z,b,t,c=batch(d,i)
        y,mu,ac,_,_=net(z,b,c)
        assert ac.sum(1).abs().max()<1e-6
        def value(a):
            e=(a.clamp(0,1).mul(255).round()-t*255)[:,:,1:-1,1:-1]
            return -10*e.square().mean((1,2,3)).clamp_min(1e-8).log10()
        vals.append(value(y)-value(b))
    delta=torch.cat(vals)
    return [float(delta[q==i].mean())for i in (0,1)]
def fit(mode,seed,data,dev,q):
    file=netfile(seed,mode)
    file.parent.mkdir(exist_ok=True,parents=True)
    if file.exists():return
    torch.manual_seed(seed)
    model=Refiner(mode).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    # Pre-generate identical mini-batch indices for each arm, independent of model size.
    inds=torch.randint(len(data[0]),(STEPS,16),device=device,generator=torch.Generator(device=device).manual_seed(3000+seed))
    start=time.time()
    for step in range(STEPS):
        z,b,t,c=batch(data,inds[step])
        lr(opt,step,STEPS,.002)
        y,mu,ac,patterns,w=model(z,b,c)
        err=targetloss(y,t)
        # Same auxiliary strength, single has no direction split.
        goal=(t-b);detail=goal-goal.mean(1,True)
        ea=((patterns[1]-detail)*255).abs().mean(1)
        if mode!='single':
            s=preference(b,t)
            eb=((patterns[2]-detail)*255).abs().mean(1)
            ea=((1-s)*ea+(1+s)*eb)*.5
        loss=err+.25*ea[:,1:-1,1:-1].mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (step+1)%750==0:
            assert torch.isfinite(loss)
            print(seed,mode,step+1,float(loss.detach()),round(time.time()-start,1),dev_stats(model,dev,q),flush=True)
    torch.save(model.cpu().state_dict(),file)
def main():
    checks()
    meta=dict(frozen='strong.Team B3 with matched corrector',source=sha(Path(__file__)),modes=MODES,seeds=SEEDS,steps=STEPS,
       parameters={m:sum(p.numel()for p in Refiner(m).parameters())for m in MODES},
       measurement='Primary seed 100, two repetitions. Whole DIV2K 0821-0900 reused. Q25 all seeds. Q80, clean primary. No selection by test. No fresh blind test.',
       objective='Does explicit corrected-minus-input LR help versus a matched zero channel? Does selecting two patterns help versus one? Zero-sum detail versus common offset is evaluated separately.')
    path=OUT/'settings.json'
    if path.exists():assert json.loads(path.read_bytes())==json.loads(json.dumps(meta))
    else:path.write_text(json.dumps(meta,indent=2))
    print(meta,device,flush=True)
    team=Front().to(device)
    with torch.no_grad():
        x=torch.rand((1,1,64,64),device=device)
        c=pixel_confidence(x);z,b=team.feature(x,c);zo,bo=strong.Team.feature(team,x,c)
        assert torch.equal(z[:,:32],zo) and torch.equal(b,bo)
    tr,_,_=datacache(team,device,'train')
    dev,_,q=datacache(team,device,'dev')
    for seed in SEEDS:
        for mode in MODES:fit(mode,seed,tr,dev,q)
if __name__=='__main__':main()

