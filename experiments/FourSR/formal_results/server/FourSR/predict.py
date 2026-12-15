"""Two-times SR on an aligned standard JPEG with known encoder quality."""
import argparse
from model import *
import data
from PIL import Image

@torch.inference_mode()
def predict(args):
    torch.set_num_threads(3)
    with Image.open(args.image) as im:
        if im.format!='JPEG' or tuple(im.quantization.get(0,[]))!=luminance_table(args.q):
            raise ValueError('Provide a standard JPEG whose luminance table matches the supplied quality.')
        rgb=im.convert('RGB')
    x=data._y8(rgb).float()[None].to(args.device)/255
    model=FourSR(args.head).to(args.device)
    result=model(x,args.q,args.arm)
    y=Image.fromarray((result[0,0].clamp(0,1)*255).round().byte().cpu().numpy())
    args.out.mkdir(parents=True,exist_ok=True)
    y.save(args.out/'prediction_Y.png')
    # Chroma is only interpolated. All reported metrics use the Y output above.
    _,cb,cr=rgb.convert('YCbCr').resize(y.size,Image.Resampling.BICUBIC).split()
    Image.merge('YCbCr',(y,cb,cr)).convert('RGB').save(args.out/'prediction_RGB.png')
    print('Input',rgb.size,'output',y.size,args.out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--q',type=int,required=True)
    p.add_argument('--arm',choices=ARMS,default='full')
    p.add_argument('--head',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',type=Path,default=Path('prediction'))
    a=p.parse_args()
    if a.head is None:a.head=ROOT/'pilot'/'100'/(a.arm+'.pt')
    if not 1<=a.q<=100:p.error('quality must be in 1..100')
    predict(a)

