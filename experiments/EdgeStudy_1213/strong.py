"""Exploratory transfer to frozen B3C. Run python -B strong.py train then python -B strong.py evaluate."""
import csv, json, time, sys, importlib.util
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from models import Corrector, apply_correction, pixel_confidence, restore, sha
import blend
from dataset import datacache, checks, manifest, whole, TEST
from judge import paired, score
from PIL import Image
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'strong'
A=OUT/'assets'
SEEDS=(100,101,102)
HASHES={'B3.pt':'9becef4e15cf7f34996004999837c308ea2b6f755a52ecaa53080bf4f61dc865',
        'B3_front.pt':'69ff1081819a60e83bea6928a2bebe1605773d1b4ec33222faeb8aefdaa76f85',
        'condition.py':'c0cfb306d9bb24d154061d77b94d01edee9fa66738a26ffdc15e7df5fe43cc47',
        'espcn_upstream.py':'02edbd87555c4a99136572cc03e27a3b73ecef09127fb00c8ac2e3ac1f6c289c'}
def vendor(name):
    path=A/(name+'.py')
    if sha(path)!=HASHES[path.name]:raise ValueError(path)
    spec=importlib.util.spec_from_file_location('_edge_b3_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
cond=vendor('condition')
esp=vendor('espcn_upstream')
def state(name, key):
    if sha(A/name)!=HASHES[name]:raise ValueError(name)
    return torch.load(A/name,map_location='cpu',weights_only=True)[key]
class Team(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=esp.Net(2)
        self.block=cond.ConditionBlock()
        self.load_state_dict(state('B3.pt','model'),strict=True)
        self.front=Corrector('scaled_leaky')
        self.front.load_state_dict(state('B3_front.pt','corrector'),strict=True)
        self.requires_grad_(False).eval()
    def feature(self,x,c):
        y=apply_correction(x,self.front(x),c)
        net=self.backbone
        f2=net.relu(net.conv2(net.relu(net.conv1(y))))
        f3=net.relu(net.conv3(f2))
        z=self.block(f2,f3,'predicted').modulated
        return z,net.conv4(z)
    def forward(self,x):
        return F.pixel_shuffle(self.feature(x,pixel_confidence(x))[1],2)

def load(seed=100,device='cpu'):
    return restore(OUT/'runs'/str(seed)/'blend.pt',device)
def compute(z,b,c,net,method):
    duo,ctrl,_=net
    if method=='team':return b
    if method=='one':return b+blend.controlled(ctrl(z,c))
    if method=='blend':return blend.mixed(duo,z,b,c)[0]
    raise ValueError(method)
@torch.inference_mode()
def predict(team,net,x,method='blend'):
    c=pixel_confidence(x)
    z,b=team.feature(x,c)
    return F.pixel_shuffle(compute(z,b,c,net,method),2)

def training():
    checks()
    device=blend.device
    team=Team().to(device)
    print('Starting B3C',device,flush=True)
    with torch.no_grad():
        x=torch.linspace(0,1,48*48,device=device).reshape(1,1,48,48)
        y=apply_correction(x,team.front(x),pixel_confidence(x))
        ref,aux=cond.forward_espcn(team.backbone,team.block,y,'predicted')
        z,b=team.feature(x,pixel_confidence(x))
        assert torch.equal(z,aux.modulated) and torch.equal(F.pixel_shuffle(b,2),ref)
        assert all(not p.requires_grad for p in team.parameters())
    blend.ROOT=OUT
    tr=datacache(team,device,'train')
    dev=datacache(team,device,'dev')
    for seed in SEEDS:
        dest=OUT/'runs'/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        if not (dest/'blend.pt').exists():
            blend.fit(tr,dev,seed)
    print('Training complete',flush=True)

def table(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def save_image(path,x):
    Image.fromarray(x[0,0].clamp(0,1).mul(255).round().byte().cpu().numpy()).save(path)

@torch.inference_mode()
def camera(team,net,device):
    from skimage import data
    out=OUT/'camera'
    out.mkdir(exist_ok=True)
    with Image.open(Path(data.data_dir)/'camera.png') as orig:
        truth,inputs=whole(orig,'camera')
        assert orig.size==(512,512)
    truth=truth.to(device)
    x=inputs['mixed_q25'].to(device)
    save_image(out/'input.png',x);save_image(out/'reference.png',truth)
    rows=[]
    for method in ('team','one','blend'):
        value=predict(team,net,x,method)
        save_image(out/(method+'.png'),value)
        rows.append(dict(method=method,confidence=float(pixel_confidence(x)),**score(value,truth)))
    table(out/'metrics.csv',rows)
    print('camera',[(r['method'],r['psnr']) for r in rows],flush=True)

def against_single(rows):
    summary=[]
    for seed in SEEDS:
        suffix='' if seed==100 else '_'+str(seed)
        a,b='one'+suffix,'blend'+suffix
        pair_rows=[dict(r,method='team' if r['method']==a else b) for r in rows if r['method'] in (a,b)]
        summary.extend(dict(row,reference=a) for row in paired(pair_rows) if row['method']==b)
    return summary

@torch.inference_mode()
def evaluate():
    checks()
    device=blend.device
    team=Team().to(device)
    nets={s:load(s,device) for s in SEEDS}
    camera(team,nets[100],device)
    sources=[ROOT/f for f in ('strong.py','models.py','blend.py','train.py','assets/correction.py','dataset.py','judge.py')]
    sources+=sorted((OUT/'runs').glob('*/blend.pt'))+sorted(A.glob('*.*'))
    config=dict(device=device,torch=str(torch.__version__),seeds=SEEDS,primary=100,steps=2250,
                baseline='B3 predicted conditions after front-end correction, paired B3 corrector step 13500, both frozen',
                input='dataset.whole, DIV2K 0821-0900 native full images, all seeds mixed_q25, seed 100 also clean and mixed_q80',
                design='Follow-up after B1C results, no hyperparameter change. Previously used reference images. No new blind test.',
                source='https://github.com/any1026/ESPCNx2/tree/cc84fa1cf4ed0b03059717c38fed09440024f5b2/experiments/espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204',
                hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                arrays={k:manifest(k)['contexts_sha256'] for k in ['train','dev','test']})
    cache={r['image']:r['source_sha256']for r in manifest('test')['records']}
    raw=OUT/'by_image'
    raw.mkdir(exist_ok=True)
    sig=json.dumps(config,sort_keys=True,indent=2)
    p=OUT/'protocol.json'
    if p.exists() and p.read_text()!=sig:raise ValueError('Existing evaluation used different inputs or code')
    p.write_text(sig)
    rows=[];start=time.time()
    for i in range(821,901):
        name=f'{i:04d}';path=TEST/(name+'.png')
        assert sha(path)==cache[i]
        saved=raw/(name+'.json')
        if saved.exists():
            rows.extend(json.loads(saved.read_bytes()))
            continue
        local=[]
        with Image.open(path) as im:truth,inputs=whole(im,name)
        truth=truth.to(device)
        for group,low in inputs.items():
            x=low.to(device)
            c=pixel_confidence(x)
            z,b=team.feature(x,c)
            metadata=dict(image=name,group=group,confidence=float(c))
            reference=score(F.pixel_shuffle(b,2),truth)
            local.append(dict(**metadata,method='team',**reference))
            for seed,net in nets.items():
                if seed!=100 and group!='mixed_q25':continue
                for method in ('one','blend'):
                    value=compute(z,b,c,net,method)
                    if metadata['confidence']==0:
                        assert torch.equal(value,b)
                        metrics=reference
                    else:
                        metrics=score(F.pixel_shuffle(value,2),truth)
                    key=method if seed==100 else f'{method}_{seed}'
                    local.append(dict(**metadata,method=key,**metrics))
            del z,b
        rows+=local
        tmp=saved.with_suffix('.tmp')
        tmp.write_text(json.dumps(local,allow_nan=False))
        tmp.replace(saved)
        if i==821 or i%10==0:print(name,len(rows),round(time.time()-start,1),flush=True)
    assert len(rows)==1040
    stats=paired(rows)
    table(OUT/'per_image.csv',rows)
    table(OUT/'summary.csv',stats)
    table(OUT/'blend_vs_one.csv',against_single(rows))
    for s in stats:
        print(s['group'],s['method'],round(s['mean_psnr'],6),round(s['delta_psnr'],6),round(s['delta_edge64'],6),flush=True)
    q25=next(s['mean_psnr'] for s in stats if s['group']=='mixed_q25' and s['method']=='team')
    print('Q25 team reference dB',q25,'delta vs rounded archive',q25-27.71526,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['train']:training()
    elif sys.argv[1:]==['evaluate']:evaluate()
    else:raise SystemExit('python -B strong.py train | evaluate')

