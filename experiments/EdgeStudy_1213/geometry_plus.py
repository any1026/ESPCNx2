"""Same 120 synthetic scenes, on the adaptive backbone with its matched corrector."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import geometry_test as g
import strong
from evaluate import csvout,ROOT,torch,F
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    out=ROOT/'geometry'
    out.mkdir(exist_ok=True)
    net=strong.load(100,'cpu')
    team=strong.Team().cpu()
    g.LABELS=('team','blend_single','blend')
    rows=[]
    for k,(kind,slope,offset,t,hr) in enumerate(g.scenes()):
        x=torch.from_numpy(g.degrade(hr,'mixed_q25').copy())[None,None]/255
        c=strong.pixel_confidence(x)
        z,b=team.feature(x,c)
        for name in g.LABELS:
            method='one' if name=='blend_single' else name
            y=strong.compute(z,b,c,net,method)
            image=F.pixel_shuffle(y,2)[0,0].clamp(0,1).mul(255).numpy()
            if method=='team':first=g.u8(image)
            error,fail,runs=g.locate(image,kind,t,slope)
            rows.append(dict(scene=k,kind=kind,slope=slope,offset=offset,method=name,confidence=c.item(),
                mae_hr_px=error,unmatched=fail,failed_runs=runs,changed_pixels=int((g.u8(image)!=first).sum())))
    csvout(out/'adaptive_scenes.csv',rows)
    csvout(out/'adaptive_summary.csv',list(g.summarize(rows)))
    print((out/'adaptive_summary.csv').read_text(encoding='utf-8-sig'))
if __name__=='__main__':main()

