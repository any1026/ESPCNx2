"""Standalone inference from an already decoded low-resolution image. No reference needed."""
from evaluate import Team,load,ROOT,device,pixel_confidence,img,mixed,controlled,save,torch,Image,Path,np
import argparse
import strong
def read_luma(p):
    with Image.open(p) as im:
        if im.mode!='L': im=im.convert('RGB').convert('YCbCr').getchannel(0)
        return (torch.from_numpy(np.array(im,dtype=np.float32))[None,None]/255).to(device)
def forward(x,mode,net,team):
    if mode=='plain': return team.esp(x)
    (duo,single,t),(joint,ctrl,_)=net
    c=pixel_confidence(x)
    z,b=team.feature(x,c)
    if mode=='team':return img(b)
    if mode=='select':return img(duo(z,b,c,t)[0])
    if mode=='one':return img(b+controlled(ctrl(z,c)))
    if mode=='blend':return img(mixed(joint,z,b,c)[0])
    raise ValueError(mode)
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('low',type=Path,nargs='?',default=ROOT/'camera'/'input.png')
    p.add_argument('--out',type=Path,default=ROOT/'preview')
    p.add_argument('--base',choices=['adaptive','standard'],default='adaptive')
    args=p.parse_args()
    x=read_luma(args.low)
    if args.base=='adaptive':
        net=strong.load(100,device);team=strong.Team().to(device)
        modes=('plain','team','one','blend')
        run=lambda m:strong.cond.forward_espcn(team.backbone,team.block,x,'predicted')[0] if m=='plain' else strong.predict(team,net,x,m)
    else:
        net=load(100);team=Team().to(device)
        modes=('plain','team','select','one','blend')
        run=lambda m:forward(x,m,net,team)
    args.out.mkdir(exist_ok=True,parents=True)
    for m in modes:
        out=args.out/(m+'.png')
        if out.exists():raise FileExistsError('Use a fresh output folder: '+str(out))
        save(out,run(m))
        print(out)
if __name__=='__main__':main()

