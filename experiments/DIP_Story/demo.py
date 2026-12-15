"""Run the adaptive network on one small image. No data download or reference image."""
from couple import *
from PIL import Image
import argparse
@torch.inference_mode()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path,nargs='?',default=BASE/'camera'/'input.png')
    p.add_argument('--dest',type=Path,default=OUT/'preview')
    arg=p.parse_args()
    with Image.open(arg.image) as im:
        if im.mode!='L':im=im.convert('RGB').convert('YCbCr').getchannel(0)
        x=(torch.from_numpy(np.array(im,dtype=np.float32))[None,None]/255).to(device)
    team=Front().to(device);prev=strong.load(100,device)
    c=pixel_confidence(x);z,b=team.feature(x,c)
    hr=lambda v:F.pixel_shuffle(v,2)
    direct=strong.cond.forward_espcn(team.backbone,team.block,x,'predicted')[0]
    outputs={'A_adaptive':direct,'B_corrected':hr(b),'C_single':hr(strong.compute(z[:,:32],b,c,prev,'one')),'D_original':hr(strong.compute(z[:,:32],b,c,prev,'blend'))}
    for m in MODES:
        y,mu,ac,_,_=load(100,m)(z,b,c)
        outputs['pilot_'+m]=hr(y)
        if m=='coupled':
            outputs['pilot_mean_only']=hr(b+mu)
            outputs['pilot_detail_only']=hr(b+ac)
    arg.dest.mkdir(exist_ok=False,parents=True)
    for name,y in outputs.items():
        strong.save_image(arg.dest/(name+'.png'),y)
        print(name,tuple(y.shape[-2:]))
if __name__=='__main__':run()

