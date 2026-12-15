"""One ESPCN x2 forward pass. Input decoded and JPEG-grid-aligned Y (0..1).
The Q channel and the independent cross-block residual can be ablated separately.
"""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from assets.correction import Corrector, apply_correction, pixel_confidence, load_backbone
from assets.condition import ConditionBlock
from assets.espcn_upstream import Net
from cross_block.restore import BlockNet, CrossBlock, before_cross, BLOCK_WEIGHTS, CROSS_WEIGHTS
from cross_block.bridge import luminance_table

ROOT=Path(__file__).resolve().parent
A=ROOT/'assets'
ARMS=('full','q_only','hint','neither')
def read(p):
    return torch.load(p,weights_only=True,map_location='cpu')

def sx(v): return torch.cat((-v,v,-v,v),1)
def sy(v): return torch.cat((-v,-v,v,v),1)
def amplitudes(t):
    a,b,c,d=t.chunk(4,1)
    return (a+b+c+d)/4,(-a+b-c+d)/4,(-a-b+c+d)/4

class Directional(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Conv2d(35,12,3,padding=1),nn.LeakyReLU(.1))
        def branch(ks,pad):
            return nn.Sequential(nn.Conv2d(12,14,ks,padding=pad),nn.LeakyReLU(.1),nn.Conv2d(14,2,1))
        self.xbranch=branch((1,3),(0,1))
        self.ybranch=branch((3,1),(1,0))

    def forward(self,z,b,c,arm='full'):
        if arm not in ARMS: raise ValueError(arm)
        if arm!='full':
            z=z.clone()
            if arm in ('q_only','neither'):z[:,34:35]=0
            if arm in ('hint','neither'):z[:,33:34]=0
        h=self.shared(z*12)
        mx,a=self.xbranch(h).chunk(2,1)
        my,d=self.ybranch(h).chunk(2,1)
        m=c*(8/255)*torch.tanh((mx+my)*.5)
        x=c*(4/255)*torch.tanh(a)
        y=c*(4/255)*torch.tanh(d)
        return b+m+sx(x)+sy(y),m,x,y

class FourSR(nn.Module):
    def __init__(self,head_file=None):
        super().__init__()
        self.backbone=Net(2)
        self.block=ConditionBlock()
        self.load_state_dict(read(A/'B3.pt')['model'])
        self.front=Corrector('scaled_leaky')
        self.front.load_state_dict(read(A/'B3_front.pt')['corrector'])
        self.tile_net=BlockNet()
        self.tile_net.load_state_dict(read(BLOCK_WEIGHTS))
        self.cross_net=CrossBlock()
        self.cross_net.load_state_dict(read(CROSS_WEIGHTS))
        self.requires_grad_(False)
        self.head=Directional()
        if head_file is not None:self.head.load_state_dict(read(head_file))
        self.eval()

    @torch.no_grad()
    def cross_delta(self,x,q):
        # Call on the aligned image *before* cropping. Batch must share q.
        if q==0:return torch.zeros_like(x)
        if int(q)!=q or not 1<=q<=100:raise ValueError('Expected JPEG Q in 1..100, or 0 for a clean bypass')
        stages=before_cross(x,int(q),luminance_table(int(q)),self.tile_net)
        return 8*(self.cross_net(stages,x.new_tensor(q))-x)

    @torch.no_grad()
    def features(self,x,c,correction=True,adaptive=True):
        u=apply_correction(x,self.front(x),c) if correction else x
        net=self.backbone
        f2=net.relu(net.conv2(net.relu(net.conv1(u))))
        z=self.block(f2,net.relu(net.conv3(f2)),'predicted' if adaptive else 'constant').modulated
        return torch.cat((z,(u-x)*8),1),net.conv4(z)

    def encode(self,x,q,correction=True,adaptive=True,needs_hint=True):
        c=pixel_confidence(x)
        z,b=self.features(x,c,correction,adaptive)
        level=torch.full_like(x,(100-q)/100 if q else 0)
        delta=self.cross_delta(x,q) if needs_hint else torch.zeros_like(x)
        return torch.cat((z,level,delta),1),b,c

    def forward(self,x,q,arm='full',correction=True,adaptive=True):
        if q==0: return F.pixel_shuffle(self.features(x,pixel_confidence(x),correction,adaptive)[1],2)
        z,b,c=self.encode(x,q,correction,adaptive,arm in ('full','hint'))
        v=self.head(z,b,c,arm)[0]
        return F.pixel_shuffle(v,2)

def loss(out,b,t):
    v,m,x,y=out
    tm,tx,ty=amplitudes(t-b)
    pred=F.pixel_shuffle(v,2)[:,:,2:-2,2:-2]*255
    target=F.pixel_shuffle(t,2)[:,:,2:-2,2:-2]*255
    err=pred-target
    cost=(err.square()+1.).sqrt().mean()+.004*err.square().mean()
    for ax in (-1,-2):
        cost=cost+.08*((err.diff(dim=ax).square()+1.).sqrt()*(1.+(target.diff(dim=ax).abs()/64.).clamp_max(1))).mean()
    def smooth(e):return ((255*e[:,:,1:-1,1:-1]).square()+1).sqrt().mean()
    return cost+.20*(smooth(x-tx)+smooth(y-ty))+.08*smooth(m-tm)

