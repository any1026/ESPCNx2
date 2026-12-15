"""Posthoc paired checks. No training and no model imports."""
import numpy as np, csv,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def read(p):
    with (R/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('evaluation/per_image.csv')
checks=json.loads((R/'evaluation/protocol.json').read_bytes())['hashes']
for path,digest in checks.items():
    assert hashlib.sha256((R/path.replace('\\','/')).read_bytes()).hexdigest()==digest
def key(r):return (r['group'],r['method'],r['image'])
by={key(r):r for r in rows}
assert len(by)==len(rows)==2880
raw=read('assets/team_original.csv')
old={}
for k,f in [('plain','b1_psnr_y_db'),('team','learned_soft_psnr_y_db')]:
    errs=[float(by[r['group'],k,r['image']]['psnr'])-float(r[f]) for r in raw if (r['group'],k,r['image']) in by]
    old[k]=dict(n=len(errs),mae=np.mean(np.abs(errs)),maxdiff=np.max(np.abs(errs)))
assert old['team']['n']>=80
def paired(d):
    l,h=np.quantile(np.random.default_rng(110).choice(d,(10000,len(d))).mean(1),[.025,.975])
    return dict(delta=float(d.mean()),lo=l,hi=h,positive=int((d>0).sum()),negative=int((d<0).sum()),ties=int((d==0).sum()))
def arr(g,method,metric):
    return np.array([float(by[g,method,f'{i:04d}'][metric]) for i in range(821,901)])
main={}
for g in ['mixed_q25','mixed_q80','clean']:
    out={}
    for l,r in [('team','plain'),('select','direct'),('blend','team'),('one','team'),('blend','one'),('blend','plain'),('one','plain'),('select','team')]+([('blend','uniform'),('blend','blend_hard'),('blend_101','one_101'),('blend_102','one_102')] if g=='mixed_q25' else []):
        res=out[l+'-'+r]={}
        for metric in ['psnr','ssim','edge64','weak_rate']:
            if not all(by[g,m,'0821'][metric] for m in [l,r]):continue
            d=arr(g,l,metric)-arr(g,r,metric)
            res[metric]=paired(d)
            if metric=='psnr':res['geometric_mse_drop_percent']=100*(1-10**(-d.mean()/10))
    main[g]=out
for row in read('evaluation/summary.csv'):
    assert abs(float(row['mean_psnr'])-arr(row['group'],row['method'],'psnr').mean())<1e-9
sel=read('evaluation/selection.csv')
counts={k:sum(int(r[k]) for r in sel) for k in sel[0] if k!='image'}
external=read('assets/kodak.csv')
kodak={}
for g in sorted(set(r['group']for r in external)):
    kg=kodak[g]={}
    for m in ['b1','swinir','edsr']:
        z=[r for r in external if r['group']==g and r['model']==m]
        assert len(set(r['image']for r in z))==len(z)==24
        a,b=np.array([(float(r['base_psnr_y']),float(r['plugin_psnr_y']))for r in z]).T
        edge=[float(r['plugin_edge64_y255'])-float(r['base_edge64_y255'])for r in z if r['base_edge64_y255'] and r['plugin_edge64_y255'] and np.isfinite(float(r['plugin_edge64_y255']))]
        kg[m]=dict(parameters=int(z[0]['parameters']),base=a.mean(),plugin=b.mean(),**paired(b-a),n_edge=len(edge),delta_edge=np.mean(edge) if edge else None)
out=dict(replay=old,selection=counts,paired=main,kodak=kodak)
(R/'evaluation/analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(old,counts,kodak['mixed_q25'],kodak['clean'])
for k,v in main['mixed_q25'].items():print(k,v['psnr'],v['edge64'],v['geometric_mse_drop_percent'])

