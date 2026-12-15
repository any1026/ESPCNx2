"""Exploratory extension for the team's reconstructed ESPCN. No HR argument in inference."""
from pathlib import Path
import hashlib
import torch
from torch import nn
import torch.nn.functional as F
from assets.correction import Corrector,load_backbone,apply_correction,pixel_confidence

ROOT=Path(__file__).resolve().parent
A=ROOT/'assets'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Team(nn.Module):
    def __init__(self):
        super().__init__()
        assert sha(A/'esp.pt')=='d5fd5840c45bc3c0c14b0853e671eb7aef52e4406adc8bc061a2b5bf1ac20d46'
        assert sha(A/'front.pt')=='f7cd9892687039515a18d696ab2a02344e1baaad75da4e72787d78d89cf0247f'
        self.esp=load_backbone(A/'esp.pt','cpu')
        self.front=Corrector('scaled_leaky')
        self.front.load_state_dict(torch.load(A/'front.pt',map_location='cpu',weights_only=True)['corrector'])
        self.requires_grad_(False).eval()
    def feature(self,x,c):
        y=apply_correction(x,self.front(x),c)
        z=self.esp[:6](y)
        return z,self.esp.conv4(z)
    def forward(self,x):
        c=pixel_confidence(x)
        z,b=self.feature(x,c)
        return F.pixel_shuffle(b,2)

class Direct(nn.Module):
    def __init__(self,width=13):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(32,width,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(width,4,3,padding=1))
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,z,c):
        return c*self.net(z*12.)/64.

class Alternatives(nn.Module):
    def __init__(self):
        super().__init__()
        self.neighborhood=nn.Sequential(nn.Conv2d(32,12,3,padding=1),nn.LeakyReLU(.1))
        self.heads=nn.Conv2d(12,8,1) # two independent 4-channel projections
        nn.init.zeros_(self.heads.bias)
        self.rank=nn.Sequential(nn.Conv2d(20,4,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(4,1,1))
    def generate(self,z,c):
        h=self.neighborhood(z*12.)
        left,right=(self.heads(h)*c/64.).chunk(2,dim=1)
        return h,left,right
    def scores(self,h,b,l,r):
        # One scorer with shared weights. The zero residual is an explicit reject option.
        context=torch.cat([h,2*b-1],dim=1)
        inp=torch.cat([torch.cat([context,d*64],1) for d in (torch.zeros_like(l),l,r)],0)
        return torch.cat(self.rank(inp).chunk(3,0),1)
    def forward(self,z,b,c,threshold=0.):
        h,l,r=self.generate(z,c)
        s=self.scores(h,b,l,r)
        return decide(b,l,r,s,threshold)

def decide(b,l,r,s,threshold):
    score,pick=s[:,1:].max(1,keepdim=True)
    pick=torch.where(score>s[:,:1]+threshold,pick+1,0)
    return b+(pick==1)*l+(pick==2)*r,pick

def soft(b,l,r,s):
    w=s.softmax(1)
    return b+w[:,1:2]*l+w[:,2:3]*r

def restore(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    duo=Alternatives()
    duo.load_state_dict(state['dual'])
    one=Direct(13);one.load_state_dict(state['single'])
    return duo.eval().to(device),one.eval().to(device),state['threshold']

