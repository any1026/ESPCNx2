"""Per-image, paired x2 evaluation. q=0 disables the new JPEG-specific additions."""
import argparse,csv,os,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from model import *
import data
from judge import score
from summarize import summarize
from train import check_data,sha,record,code_hashes

def predict_all(model,heads,direct,x,q,compact=False):
    z,b,c=model.encode(x,q)
    yield 'direct',direct(x)
    yield 'base',F.pixel_shuffle(b,2)
    parts=None
    for arm,head in heads.items():
        v,m,dx,dy=head(z,b,c,arm)
        if arm=='full':parts=(m,dx,dy)
        yield arm,F.pixel_shuffle(v if q else b,2)
    if compact:return
    m,dx,dy=parts
    for name,p in [('no_x',b+m+sy(dy)),('no_y',b+m+sx(dx)),('mean_only',b+m),('detail_only',b+sx(dx)+sy(dy))]:
        yield name,F.pixel_shuffle(p if q else b,2)
    for tag,correct,adapt in [('no_front',False,True),('fixed_condition',True,False)]:
        alt,raw=model.features(x,c,correct,adapt)
        sub=torch.cat((alt,z[:,33:]),1)
        pred=heads['full'](sub,raw,c,'full')[0] if q else raw
        yield tag,F.pixel_shuffle(pred,2)
        if tag=='no_front':yield 'adaptive',F.pixel_shuffle(raw,2)

@torch.inference_mode()
def evaluate(a):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if len(set(a.groups))!=len(a.groups) or len(set(a.arms))!=len(a.arms) or 'full' not in a.arms:
        raise ValueError('Expected unique groups/arms including full')
    paths=data.test_paths(a.div,a.vimeo,a.split,a.limit)
    labels=check_data(paths,len(paths) if a.split!='vimeo' else 0)
    if a.split=='vimeo' and a.limit==0: print('Evaluating ALL official test sequences',len(paths),flush=True)
    model=FourSR().to(a.device)
    direct=load_backbone(A/'esp.pt',a.device)
    train=json.loads((a.out/'training.json').read_bytes())
    if train['code']!=code_hashes():raise ValueError('Source or frozen parameters changed after training')
    if set(labels)&set(train['sources']) or set(labels.values())&set(train['sources'].values()):raise ValueError('Overlapping train and evaluation data')
    for seed in a.seeds:
        ck=a.out/str(seed)
        dst=ck/(a.tag or a.split)
        dst.mkdir(parents=True,exist_ok=True)
        if dst.resolve().parent!=ck.resolve():raise ValueError('tag must be a directory name')
        heads={}
        for arm in a.arms:
            head=Directional()
            head.load_state_dict(read(ck/(arm+'.pt')))
            heads[arm]=head.eval().to(a.device)
        model.head=heads['full']
        meta=dict(groups=a.groups,arms=a.arms,sources=labels,split=a.split,seed=seed,compact=a.compact,
                  ssim=a.ssim,device=a.device,heads={k:sha(ck/(k+'.pt')) for k in heads},eval_sha=sha(Path(__file__)),judge_sha=sha(ROOT/'judge.py'))
        record(meta,dst/'evaluation.json')
        items=[(path,g) for path in paths for g in a.groups]
        start=time.time()
        def prepare(item):
            path,g=item
            return data.full(path,g)
        work=dst/'rows';work.mkdir(exist_ok=True)
        def file(i):return work/f'{i:06d}.json'
        def missing(i):return not file(i).exists()
        todo=[i for i in range(len(items)) if missing(i)]
        with ThreadPoolExecutor(2) as pool:
            futures={}
            for j,i in enumerate(todo):
                for k in todo[j:j+3]:
                    if k not in futures:futures[k]=pool.submit(prepare,items[k])
                x,t,q=futures.pop(i).result()
                path,group=items[i]
                x=x.to(a.device);t=t.to(a.device)
                rows=[]
                for name,pred in predict_all(model,heads,direct,x,q,a.compact):
                    s=score(pred,t,with_ssim=(a.ssim=='all' or (a.ssim=='main' and name in ('direct','base','q_only','full'))))
                    rows.append(dict(image=data._label(path),group=group,method=name,q=q,**s))
                tmp=file(i).with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
                os.replace(tmp,file(i))
                if j%15==0 or j+1==len(todo):print(a.split,seed,j+1,'/',len(todo),'seconds',round(time.time()-start,1),flush=True)
                del x,t,pred
        metrics=dst/'metrics.csv'
        with metrics.open('w',newline='',encoding='utf-8-sig') as f:
            writer=None
            for i,(p,g) in enumerate(items):
                batch=json.loads(file(i).read_bytes())
                assert len(batch)==2+len(heads)+(0 if a.compact else 7)
                assert all(row['image']==data._label(p) and row['group']==g for row in batch)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(batch[0]));writer.writeheader()
                writer.writerows(batch)
        summarize(metrics)
        with (dst/'comparisons.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['metric']=='psnr' and r['method']=='full' and r['ref'] in ('base','q_only','direct','mean_only'):
                    print(r['group'],r['method'],'-',r['ref'],*(round(float(r[k]),5) for k in ('delta','lo','hi')),r['better'],'/',r['n'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--div',type=Path)
    p.add_argument('--vimeo',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=('test','dev','vimeo'),default='test')
    p.add_argument('--seeds',nargs='+',type=int,default=[100])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--groups',nargs='+',default=['mixed','q25','q80'])
    p.add_argument('--ssim',choices=('all','main','off'),default='main')
    p.add_argument('--compact',action='store_true')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--tag')
    p.add_argument('--limit',type=int,default=0)
    evaluate(p.parse_args())

