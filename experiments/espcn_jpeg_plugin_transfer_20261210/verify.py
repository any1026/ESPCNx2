"""Frozen JPEG luminance adapter, paired CUDA inference on three ×2 backbones."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import mean
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter, __version__ as pillow_version
import torch

from correction import apply_correction, edge_error_bins, load_backbone, pixel_confidence


ASSETS = Path('assets')
GROUPS = ('clean', 'mixed_q25', 'crop_q25', 'double_q25_q75', 'mixed_q80')
FILES = dict(b1='b1.pt', swinir='swinir_x2.pth', edsr='edsr_x2.pt')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def load_corrector():
    checkpoint = torch.load(ASSETS/'corrector.pt', map_location='cpu', weights_only=True)
    if checkpoint['seed']!=100 or checkpoint['relu_control']:
        raise ValueError('Expected the original seed-100 binned strong corrector')
    layers = torch.nn.Sequential(
        torch.nn.Conv2d(1,24,3,padding=1), torch.nn.LeakyReLU(.1),
        torch.nn.Conv2d(24,24,3,padding=1), torch.nn.LeakyReLU(.1),
        torch.nn.Conv2d(24,24,3,padding=2,dilation=2), torch.nn.LeakyReLU(.1),
        torch.nn.Conv2d(24,1,3,padding=1))
    layers.load_state_dict({key.removeprefix('body.'):value for key,value in checkpoint['model'].items()},strict=True)
    return layers.cuda().eval().requires_grad_(False)


def edsr_state(model, supplied):
    """MMEditing checkpoint to the official EDSR module's equivalent key names."""
    target = {k:v for k,v in model.state_dict().items() if k.startswith(('sub_mean.','add_mean.'))}
    prefixes = {'conv_first':'head.0','conv_after_body':'body.16',
                'upsample.0.upsample_conv':'tail.0.0','conv_last':'tail.1'}
    for name, value in supplied.items():
        stem, field = name.removeprefix('generator.').rsplit('.',1)
        match = re.fullmatch(r'body\.(\d+)\.conv([12])',stem)
        if match:
            block, conv = match.groups()
            prefix = f'body.{block}.body.{0 if conv=="1" else 2}'
        else:
            prefix = prefixes[stem]
        target[f'{prefix}.{field}'] = value
    return target


def backbone(name):
    sys.path.insert(0, str(ASSETS.resolve()))
    path = ASSETS/FILES[name]
    if name=='b1':
        return load_backbone(path, 'cuda')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if name=='swinir':
        from network_swinir import SwinIR
        model = SwinIR(upscale=2, in_chans=3, img_size=64, window_size=8, img_range=1.,
                       depths=[6]*4, embed_dim=60, num_heads=[6]*4, mlp_ratio=2,
                       upsampler='pixelshuffledirect', resi_connection='1conv')
        state = state['params']
    else:
        from model.edsr import EDSR
        args = SimpleNamespace(n_resblocks=16,n_feats=64,scale=[2],rgb_range=1,n_colors=3,res_scale=1)
        model = EDSR(args)
        state = edsr_state(model,state['state_dict'])
    torch.nn.Module.load_state_dict(model, state, strict=True)
    return model.cuda().eval().requires_grad_(False)


def tensor(image):
    a = np.array(image, dtype=np.float32)
    if a.ndim==2:
        a = a[...,None]
    return torch.from_numpy(a).permute(2,0,1)[None].contiguous().cuda()/255


def luminance(rgb):
    weights = rgb.new_tensor([.299,.587,.114])[None,:,None,None]
    return (rgb*weights).sum(dim=1,keepdim=True)


def correct(rgb, y, model, confidence):
    corrected = apply_correction(y, model(y-.5), confidence)
    rgb_corrected = (rgb + corrected - y).clamp(0,1)
    return torch.where(confidence>0,rgb_corrected,rgb), corrected


def predict(name, model, rgb, y):
    if name=='b1':
        return model(y).clamp(0,1).mul(255).round()/255
    sr = model(rgb)
    return luminance(sr.clamp(0,1).mul(255).round()/255)


def jpeg(image, quality):
    stream = BytesIO()
    image.save(stream,format='JPEG',quality=quality,subsampling=2)
    with Image.open(stream) as decoded:
        return decoded.convert('RGB')


def cases(image, index):
    left, top = (image.width-256)//2, (image.height-256)//2
    hr = image.crop((left,top,left+256,top+256))
    clean = hr.resize((128,128),Image.Resampling.BICUBIC)
    low = hr.filter(ImageFilter.GaussianBlur(.8)).resize((128,128),Image.Resampling.BICUBIC)
    heavy = jpeg(low,25)
    x,y = index%7+1, (index*3)%7+1
    cut = heavy.crop((x,y,x+112,y+112))
    aligned_hr = hr.crop((0,0,224,224))
    shifted_hr = hr.crop((2*x,2*y,2*x+224,2*y+224))
    aligned = [clean,heavy,jpeg(low,80)]
    aligned = [im.crop((0,0,112,112)) for im in aligned]
    return zip(GROUPS,[aligned[0],aligned[1],cut,jpeg(cut,75),aligned[2]],
               [aligned_hr,aligned_hr,shifted_hr,shifted_hr,aligned_hr],
               [(0,0),(0,0),((-y)%8,(-x)%8),(0,0),(0,0)])


def scores(sr, hr, phase):
    error = (sr-hr)[...,2:-2,2:-2]
    psnr = -10*error.square().mean().clamp_min(1e-12).log10().item()
    bins = edge_error_bins(sr,hr,torch.tensor([phase],device=sr.device))
    edge,count = bins['64_plus']
    return dict(psnr=psnr, edge64=float(255*edge/count) if count.item() else None)


def smoke(names, adapter):
    generator = torch.Generator(device='cuda').manual_seed(100)
    rgb = torch.rand(1,3,48,48,device='cuda',generator=generator)
    y = luminance(rgb)
    zero = torch.zeros(1,1,1,1,device='cuda')
    disabled_rgb, disabled_y = correct(rgb,y,adapter,zero)
    assert torch.equal(disabled_rgb,rgb) and torch.equal(disabled_y,y)
    assert torch.isfinite(correct(rgb,y,adapter,zero+1)[0]).all()
    names = ('b1',*names)
    for name in names:
        model = backbone(name)
        raw = predict(name,model,rgb,y)
        assert raw.shape==(1,1,96,96) and torch.isfinite(raw).all()
        assert torch.equal(raw,predict(name,model,disabled_rgb,disabled_y))
        print(name, sum(p.numel() for p in model.parameters()), 'shape and exact bypass PASS',flush=True)
    print('corrector', sum(p.numel() for p in adapter.parameters()),flush=True)


def pilot(names, adapter):
    names = ('b1',*names)
    paths = sorted(Path('data/kodak').glob('kodim*.png'))
    assert len(paths)==24 and len({digest(p) for p in paths})==24
    models = {name:backbone(name) for name in names}
    code = [Path('verify.py'),Path('prepare.sh'),Path('correction.py'),ASSETS/'network_swinir.py',
            ASSETS/'model/edsr.py',ASSETS/'model/common.py']
    inputs = code+paths+[ASSETS/'corrector.pt']+[ASSETS/FILES[name] for name in names]
    context = dict(files={str(p):digest(p) for p in inputs},device=torch.cuda.get_device_name(),
                   torch=str(torch.__version__),pillow=pillow_version,images=24)
    binding = Path('results/context.json')
    if binding.exists() and json.loads(binding.read_text())!=context:
        raise ValueError('Result files belong to different inputs')
    write(binding,context)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    start = perf_counter()
    for path in paths:
        record = Path('results/by_image')/(path.stem+'.json')
        if record.exists():
            rows.extend(json.loads(record.read_text()))
            continue
        with Image.open(path) as image:
            source = image.convert('RGB')
        image_rows = []
        for group, low, hr, phase in cases(source,int(path.stem[-2:])):
            rgb, y = tensor(low), tensor(low.convert('YCbCr').getchannel(0))
            target = tensor(hr.convert('YCbCr').getchannel(0))
            confidence = pixel_confidence(y)
            corrected_rgb, corrected_y = correct(rgb,y,adapter,confidence)
            for name, model in models.items():
                params = sum(p.numel() for p in model.parameters())
                base = scores(predict(name,model,rgb,y),target,phase)
                plug = scores(predict(name,model,corrected_rgb,corrected_y),target,phase)
                image_rows.append(dict(image=path.stem,group=group,model=name,params=params,
                                       confidence=confidence.item(),base=base,plugin=plug))
        write(record,image_rows)
        rows.extend(image_rows)
        print('completed',path.stem,flush=True)
    assert len(rows)==24*len(names)*len(GROUPS)
    summary = {}
    for name in names:
        summary[name] = {}
        for group in GROUPS:
            matched = [r for r in rows if r['model']==name and r['group']==group]
            assert len({r['image'] for r in matched})==len(matched)==24
            deltas = [r['plugin']['psnr']-r['base']['psnr'] for r in matched]
            draws = np.random.default_rng(100).choice(deltas,size=(5000,24)).mean(axis=1)
            edge = [r['plugin']['edge64']-r['base']['edge64'] for r in matched if r['base']['edge64'] is not None]
            summary[name][group] = dict(base=mean(r['base']['psnr'] for r in matched),
                delta=mean(deltas),positive=sum(d>0 for d in deltas),
                interval=np.quantile(draws,(.025,.975)).tolist(),edge64_delta=mean(edge) if edge else None,
                confidence=mean(r['confidence'] for r in matched))
    write(Path('results/summary.json'),dict(groups=summary,time_seconds=perf_counter()-start,
          peak_mib=torch.cuda.max_memory_allocated()/2**20,rows=len(rows)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('smoke','pilot'))
    parser.add_argument('backbones',nargs='+',choices=('swinir','edsr'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        adapter = load_corrector()
        if args.mode=='smoke':
            smoke(args.backbones,adapter)
        else:
            pilot(args.backbones,adapter)
