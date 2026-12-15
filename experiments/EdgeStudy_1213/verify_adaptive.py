"""Cross-check the adaptive model and its two extensions by source image."""
import numpy as np,csv,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
def read(p):
    with (R/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def stats(d):
    a,b=np.quantile(np.random.default_rng(110).choice(d,(10000,len(d))).mean(axis=1),[.025,.975])
    return dict(diff=d.mean(),lo=a,hi=b,greater=int((d>0).sum()),less=int((d<0).sum()),relative_mse_drop_pct=100*(1-10**(-d.mean()/10)))
for k,v in json.loads((R/'strong/protocol.json').read_bytes())['hashes'].items():
    assert hashlib.sha256((R/k).read_bytes()).hexdigest()==v
rows=read('strong/per_image.csv')
by={(r['group'],r['method'],r['image']):r for r in rows}
assert len(rows)==len(by)==1040
def arr(g,m,k='psnr'):return np.array([float(by[g,m,'%04d'%i][k]) for i in range(821,901)])
for r in read('strong/summary.csv'):
    for k in ['psnr','ssim','weak_rate','edge64']:
        assert abs(arr(r['group'],r['method'],k).mean()-float(r['mean_'+k]))<1e-7
old={r['image']:r for r in read('assets/adaptive_original.csv')if r['variant']=='B3' and r['group']=='mixed_q25'}
assert len(old)==80
a,b=np.array([[float(old['%04d'%i][k+'_psnr_y_db'])for k in ['direct','retrained']]for i in range(821,901)]).T
g='mixed_q25'
res={'archive_direct':a.mean(),'archive_plus':b.mean(),'max_replay_abs_db':np.max(abs(b-arr(g,'team')))}
for m in ['team','one','blend']:
    res[m+'-direct']=stats(arr(g,m)-a)
for gr in ['mixed_q25','mixed_q80','clean']:
    ss=res[gr]={}
    pairs=[('one','team'),('blend','team'),('blend','one')]
    if gr==g:pairs.extend([('blend_101','one_101'),('blend_102','one_102')])
    for l,r in pairs:
        ss[l+'-'+r]={}
        for k in ('psnr','ssim','edge64','weak_rate'):
            d=arr(gr,l,k)-arr(gr,r,k)
            result=stats(d)
            if k!='psnr':result.pop('relative_mse_drop_pct')
            ss[l+'-'+r][k]=result
        if gr==g:print(gr,l,r,ss[l+'-'+r]['psnr'],ss[l+'-'+r]['edge64'])
print({k:v for k,v in res.items()if k not in ['mixed_q25','mixed_q80','clean']})
(R/'evaluation/adaptive_analysis.json').write_text(json.dumps(res,indent=2,allow_nan=False))

