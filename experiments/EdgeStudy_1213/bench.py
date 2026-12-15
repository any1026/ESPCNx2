"""Model-only wall latency, preloaded tensors, sync per image, on this machine."""
from predict import *
from evaluate import csvout
import time,random
@torch.inference_mode()
def main():
    x=read_luma(ROOT/'camera'/'input.png')
    net=load(100);team=Team().to(device)
    adaptive=strong.Team().to(device);added=strong.load(100,device)
    keys=['plain','team','select','one','blend','adaptive_team','adaptive_one','adaptive_blend']
    g=random.Random(153)
    vals={k:[] for k in keys}
    sync=torch.cuda.synchronize if device=='cuda' else lambda:None
    for i in range(130):
        g.shuffle(keys)
        for k in keys:
            sync()
            t=time.perf_counter()
            y=strong.predict(adaptive,added,x,k[9:]) if k.startswith('adaptive_') else forward(x,k,net,team)
            sync()
            elapsed=(time.perf_counter()-t)*1e3
            if i>=30:vals[k].append(elapsed)
    name=torch.cuda.get_device_name() if device=='cuda' else 'cpu'
    data=[dict(method=k,hardware=name,n=len(v),median_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.9)),size='256x256 LR, batch 1',scope='resident FP32, includes pixel confidence if applicable, no disk or transfers') for k,v in vals.items()]
    csvout(ROOT/'evaluation'/'latency_all.csv',data)
    for r in data:print(r)
if __name__=='__main__':main()
