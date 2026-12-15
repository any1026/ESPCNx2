"""Combine repeat runs per image, keeping the image as bootstrap unit."""
import csv, argparse
from pathlib import Path
from statistics import mean
from summarize import summarize

def merge(out,seeds,tag):
    dest=out/('mean_'+'_'.join(map(str,seeds)))/tag
    dest.mkdir(parents=True,exist_ok=True)
    obs=[]
    for s in seeds:
        with (out/str(s)/tag/'metrics.csv').open(encoding='utf-8-sig') as f:
            lines=list(csv.DictReader(f))
        grouped={(r['image'],r['group'],r['method'],r['q']):r for r in lines}
        if len(grouped)!=len(lines):raise ValueError('Repeated measurement in a seed')
        obs.append(grouped)
    common=set.intersection(*({k[2] for k in x} for x in obs))
    keys=[k for k in obs[0] if k[2] in common]
    for arm in ('full','base','direct','q_only'):
        if arm not in common:raise ValueError(f'Missing required arm {arm}')
    for x in obs:
        if set(keys)!={k for k in x if k[2] in common}:raise ValueError('Mismatch in source/group/quality')
    with (dest/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        metrics=['psnr','ssim','edge64','weak_rate']
        w.writerow(['image','group','method','q',*metrics])
        for k in keys:
            def value(m):
                fields=[x[k][m] for x in obs]
                if not all(fields):return ''
                if k[2] in ('direct','base') and max(map(float,fields))-min(map(float,fields))>.00001:
                    raise ValueError('Frozen reference predictions do not agree')
                return mean(map(float,fields))
            w.writerow([*k,*[value(m) for m in metrics]])
    summarize(dest/'metrics.csv')
    with (dest/'comparisons.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['method']=='full' and r['ref'] in ('base','q_only','direct') and r['metric']=='psnr':
                print(tag,r['group'],'full -',r['ref'],'delta, lo, hi:',*(round(float(r[x]),5) for x in ['delta','lo','hi']),r['better'],'/',r['n'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[100,101,102])
    p.add_argument('--tag',default='test')
    a=p.parse_args()
    merge(a.out,a.seeds,a.tag)

