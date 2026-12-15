"""Smoke test a packaged model without downloading a dataset."""
import argparse
from pathlib import Path
import torch
from model import *
from cross_block.bridge import load_front,apply_front
from train import sha

def check(dev):
    torch.set_num_threads(2)
    torch.manual_seed(25)
    if dev=='cuda':torch.backends.cudnn.allow_tf32=False
    net=FourSR().to(dev)
    if sha(A/'B3.pt')!='9becef4e15cf7f34996004999837c308ea2b6f755a52ecaa53080bf4f61dc865':raise RuntimeError('Wrong adaptive trunk')
    if sha(A/'B3_front.pt')!='69ff1081819a60e83bea6928a2bebe1605773d1b4ec33222faeb8aefdaa76f85':raise RuntimeError('Wrong correction front')
    if sha(A/'esp.pt')!='d5fd5840c45bc3c0c14b0853e671eb7aef52e4406adc8bc061a2b5bf1ac20d46':raise RuntimeError('Wrong ESPCN reference')
    cross=load_front(dev)
    x=torch.rand((2,1,51,57),device=dev)
    # Make the 8-pixel grid observable by the pixel-only gate.
    x=.45+x*.002+((torch.arange(57,device=dev)//8)%2)[None,None,None,:]*.04
    for q in [25,65,80]:
        bat=net.cross_delta(x,q)
        separate=torch.cat([8*(apply_front(cross,v,q)-v) for v in x.split(1)])
        torch.testing.assert_close(bat,separate,atol=2e-5,rtol=1e-5)
    z,b,c=net.encode(x,25)
    assert c.min()>0 and z.shape==(2,35,51,57)
    assert (z[:,33]==.75).all()
    for arm in ARMS:
        p=net(x,25,arm)
        torch.testing.assert_close(p,F.pixel_shuffle(net.head(z,b,c,arm)[0],2))
        assert p.shape==(2,1,102,114)
    t=torch.rand_like(b)
    a=net.head(z,b,c)
    torch.testing.assert_close((a[0]-b).mean(dim=1,keepdim=True),a[1],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(net(x,0),F.pixel_shuffle(b,2))
    opt=torch.optim.Adam(net.head.parameters(),lr=.002)
    loss(a,b,t).backward()
    for name,p in net.named_parameters():
        if name.startswith('head.'):
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None and not p.requires_grad
    opt.step()
    pilot=ROOT/'pilot'/'100'/'full.pt'
    if pilot.exists():
        net.head.load_state_dict(read(pilot))
        with torch.no_grad():
            ref=net(x,25)
            twin=FourSR(pilot).to(dev)
            torch.testing.assert_close(ref,twin(x,25))
    print('PASS',dev,'torch',torch.__version__,'parameters',sum(p.numel() for p in net.parameters()),'trainable',sum(p.numel() for p in net.parameters() if p.requires_grad))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    check(p.parse_args().device)

