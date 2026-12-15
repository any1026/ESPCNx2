"""Generate LR/HR pairs in memory. RGB blur then bicubic downsampling then JPEG."""
from models import *
from PIL import Image, ImageFilter
from io import BytesIO
import os,random,json
import numpy as np

DIP=Path(os.environ.get('DIP_ROOT',ROOT.parent))
DATA=DIP/'work/espcn_condition_branches_20261201'
CACHE=DATA/'pilot_cache'
TEST=DATA/'heldout_sources/DIV2K_valid_HR'
def y(img):
    return torch.from_numpy(np.array(img.convert('YCbCr').getchannel(0),dtype=np.float32))[None]/255
def jpeg(img,q):
    stream=BytesIO()
    img.save(stream,format='JPEG',quality=q,subsampling=2)
    with Image.open(BytesIO(stream.getvalue())) as d:return d.convert('RGB')
def whole(hr,label):
    hr=hr.crop((0,0,hr.width//2*2,hr.height//2*2)).convert('RGB')
    rng=random.Random(f'c-prefilter-100:{label}')
    sigma=rng.uniform(.4,1.2)
    q=rng.randint(45,85)
    if label=='camera':sigma=.8
    small=(hr.width//2,hr.height//2)
    clean=hr.resize(small,Image.Resampling.BICUBIC)
    blur=hr.filter(ImageFilter.GaussianBlur(sigma)).resize(small,Image.Resampling.BICUBIC)
    return y(hr)[None],{name:y(im)[None] for name,im in [('mixed_q25',jpeg(blur,25)),('mixed_q80',jpeg(blur,80)),('clean',clean)]}
def manifest(split):
    m=json.loads((CACHE/(split+'.json')).read_bytes())
    return m
def checks():
    seen=set()
    for split,bounds in [('train',(1,64)),('dev',(801,820)),('test',(821,900))]:
        m=manifest(split)
        hashes=set(r['source_sha256'] for r in m['records'])
        assert not (seen&hashes)
        assert {r['image'] for r in m['records']}==set(range(bounds[0],bounds[1]+1))
        assert len(hashes)==m['sources']
        seen.update(hashes)
        if split!='test':assert sha(CACHE/(split+'.npy'))==m['contexts_sha256']
def datacache(team,device,split):
    isdev=split=='dev'
    ctx=np.load(CACHE/(split+'.npy'),mmap_mode='r')
    rows=manifest(split)['records']
    ids=[]; xs=[]; ts=[]; factors=[]
    arr=[]
    def flush():
        x=torch.stack(xs).to(device)
        target=F.pixel_unshuffle(torch.stack(ts).to(device),2)
        c=pixel_confidence(x)
        with torch.no_grad():
            z,b=team.feature(x,c)
        arr.append((z.half(),b,target,c))
        xs.clear();ts.clear()
    for j,row in enumerate(rows):
        source=Image.fromarray(ctx[j])
        label=row['image']
        for i in (0,1):
            rng=random.Random(f'edge-study:13:{split}:{j}:{i}')
            blur=source.filter(ImageFilter.GaussianBlur(rng.uniform(.4,1.2)))
            low=blur.resize((64,64),Image.Resampling.BICUBIC)
            low=jpeg(low,25 if i==0 else (80 if isdev else rng.randint(45,85)))
            u,v=(8,8) if isdev or j%2==0 else (rng.randint(3,13),rng.randint(3,13))
            xs.append(y(low.crop((u,v,u+48,v+48))))
            ts.append(y(source.crop((u*2,v*2,u*2+96,v*2+96))))
            ids.append(label); factors.append(i)
            if len(xs)==32:flush()
    if xs:flush()
    out=tuple(torch.cat(part)for part in zip(*arr))
    print(split,'pairs',len(ids),'confidence',float(out[3].mean()),flush=True)
    return out,torch.tensor(ids,device=device),torch.tensor(factors,device=device)

