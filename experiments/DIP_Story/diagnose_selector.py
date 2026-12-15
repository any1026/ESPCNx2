"""Post-hoc, HR-assisted test ONLY. No training. Compare the same proposals under different choices."""
from couple import *
from dataset import TEST,manifest,whole,Image
import csv,math
R=OUT/'diagnostic'
def table(path):
    with path.open(encoding='utf-8-sig') as fh:return list(csv.DictReader(fh))
def summarize(rows):
    assert [int(r['image']) for r in rows]==list(range(821,901))
    means={}
    for k in ('learned','uniform','hold','first','second','hard','best_one_hr','oracle_hr'):
        means[k]=float(np.mean([float(row[k]) for row in rows]))
    comp={}
    for m,base in [('learned','hold'),('learned','uniform'),('hard','learned'),('oracle_hr','learned'),('oracle_hr','best_one_hr')]:
        d=np.array([float(r[m])-float(r[base]) for r in rows])
        lo,hi=np.quantile(np.random.default_rng(110).choice(d,(10000,len(d))).mean(1),[.025,.975])
        comp[m+' minus '+base]={'delta':float(d.mean()),'lo':float(lo),'hi':float(hi),'better':int((d>0).sum())}
    return {'means':means,'differences':comp}
@torch.inference_mode()
def evaluate():
    prior={(r['image'],r['method']):float(r['psnr']) for r in table(OUT/'results/per_image.csv') if r['group']=='mixed_q25'}
    ids={r['image']:r['source_sha256'] for r in manifest('test')['records']}
    team=Front().to(device)
    net=load(100,'coupled')
    rows=[]
    for i in range(821,901):
        name=f'{i:04d}'
        path=TEST/(name+'.png')
        assert sha(path)==ids[i]
        with Image.open(path)as im:truth,inputs=whole(im,name)
        x=inputs['mixed_q25'].to(device)
        c=pixel_confidence(x)
        z,b=team.feature(x,c)
        learned,mu,ac,patterns,w=net(z,b,c)
        # The HR image is read only below, after the three possible actions have been frozen.
        def q8(v):return v[:,:,1:-1,1:-1].clamp(0,1).mul(255).round()
        truth4=q8(F.pixel_unshuffle(truth.to(device),2))
        def err(pred):return (q8(pred)-truth4).square().mean(1)
        def ps(e):return 10*math.log10(255**2/float(e.mean(dtype=torch.float64)))
        errors=torch.cat([err(b+mu+p) for p in patterns],0)
        hold,first,second=errors.unbind()
        hard=errors.gather(0,w[0,:,1:-1,1:-1].argmax(0,keepdim=True))
        oracle=errors.amin(0)
        a=ps(torch.minimum(hold,first));d=ps(torch.minimum(hold,second))
        r=dict(image=name,learned=ps(err(learned)),uniform=ps(err(b+mu+(patterns[1]+patterns[2])/3)),
          hold=ps(hold),first=ps(first),second=ps(second),hard=ps(hard),
          oracle_first_hr=a,oracle_second_hr=d,best_one_hr=max(a,d),oracle_hr=ps(oracle))
        assert r['oracle_hr']>=r['best_one_hr']>=r['hold']
        for m,ref in [('learned','coupled'),('uniform','uniform'),('hold','mean_only')]:
            assert abs(r[m]-prior[name,ref])<.00004,(name,m,r[m],prior[name,ref])
        rows.append(r)
        if i%10==0:print('replayed',name,flush=True)
        del z,b,truth4,x,patterns,errors
    R.mkdir(exist_ok=True)
    strong.table(R/'selector.csv',rows)
    return rows
if __name__=='__main__':
    if '--check' in sys.argv:
        rows=table(R/'selector.csv')
        assert json.loads((R/'report.json').read_text())==summarize(rows)
        print('OK: selector diagnostic 80 rows.')
    else:
        rows=evaluate()
        summary=summarize(rows)
        print(json.dumps(summary,indent=2))
        (R/'report.json').write_text(json.dumps(summary,indent=2))
        (R/'protocol.json').write_text(json.dumps(dict(scope='Post-hoc non-deployable choice, Q25 DIV2K 0821-0900, seed 100. Same 2x2 offset for all options. Minimize 8-bit Y squared error per 2x2 against HR. 2px HR border removed. Best one: choose better branch per image after per-cell oracle between that branch and hold. Hard: argmax of trained probabilities.',script=sha(Path(__file__)),weights=sha(netfile(100,'coupled')),csv=sha(R/'selector.csv')),indent=2))

