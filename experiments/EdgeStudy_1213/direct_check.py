"""Fill the direct-inference row for the same adaptive backbone. Frozen, no front end."""
from evaluate import *
import strong
from predict import read_luma
import csv
@torch.inference_mode()
def main():
    team=strong.Team().to(device)
    def raw(x):return strong.cond.forward_espcn(team.backbone,team.block,x,'predicted')[0]
    a=sum(p.numel() for p in team.parameters())
    print('team',a,'direct',a-sum(p.numel() for p in team.front.parameters()))
    assert a==71295
    out=ROOT/'adaptive_direct'
    out.mkdir(exist_ok=True)
    low=read_luma(ROOT/'camera/input.png')
    pred=raw(low)
    save(out/'plain.png',pred)
    csvout(out/'metrics.csv',[dict(method='plain',**score(pred,read_luma(ROOT/'camera/reference.png')))])
    sync=torch.cuda.synchronize if device=='cuda' else lambda:None
    durations=[]
    for n in range(130):
        sync(); t=time.perf_counter();v=raw(low);sync()
        if n>=30:durations.append((time.perf_counter()-t)*1000)
    csvout(out/'timing.csv',[dict(median_ms=np.median(durations),p90_ms=np.quantile(durations,.9),n=100)])
    cache={r['image']:r['source_sha256']for r in manifest('test')['records']}
    rows=[]
    for i in range(821,901):
        name=f'{i:04d}';p=TEST/(name+'.png')
        assert sha(p)==cache[i]
        with Image.open(p)as im:hr,inputs=whole(im,name)
        hr=hr.to(device)
        for g,x in inputs.items():
            v=raw(x.to(device))
            rows.append(dict(image=name,group=g,method='plain',**score(v,hr)))
    csvout(out/'per_image.csv',rows)
    orig={(r['group'],r['image']):r for r in csv.DictReader((ROOT/'assets/adaptive_original.csv').open(encoding='utf-8-sig')) if r['variant']=='B3'}
    print('maxdiff',max(abs(z['psnr']-float(orig[z['group'],z['image']]['direct_psnr_y_db'])) for z in rows if z['group']=='mixed_q25'))
    extended=[dict(z,method='team')for z in rows]
    for z in csv.DictReader((ROOT/'strong/per_image.csv').open(encoding='utf-8-sig')):
        if z['method']in ['team','one','blend']:
            extended.append(dict(z,method='corrected' if z['method']=='team' else z['method']))
    summary=paired(extended)
    for z in summary:
        if z['method']=='team':z['method']='plain'
        z['reference']='plain'
        print(z['group'],z['method'],z['mean_psnr'],z['delta_psnr'],z['wins'])
    csvout(out/'summary.csv',summary)
if __name__=='__main__':main()
