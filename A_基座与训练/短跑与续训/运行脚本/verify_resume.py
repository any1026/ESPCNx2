import json
from pathlib import Path
import sys
import torch

out = Path(sys.argv[1])
first = json.loads((out/'continuous.json').read_text())
resumed = json.loads((out/'resumed.json').read_text())
a = torch.load(out/'continuous.pt', map_location='cpu', weights_only=True)
b = torch.load(out/'resumed.pt', map_location='cpu', weights_only=True)
fork = torch.load(out/'continuous.step000500.pt', map_location='cpu', weights_only=True)
def check(x,y,key):
    assert type(x) is type(y), key
    if torch.is_tensor(x):
        assert x.dtype == y.dtype and torch.equal(x,y), key
    elif isinstance(x,dict):
        assert x.keys() == y.keys(), key
        for k in x:
            check(x[k],y[k],f'{key}.{k}')
    elif isinstance(x,(tuple,list)):
        assert len(x) == len(y), key
        for i,(u,v) in enumerate(zip(x,y)):
            check(u,v,f'{key}.{i}')
    else:
        assert x == y, key
assert first['start_step'] == 0 and resumed['start_step'] == fork['step'] == 500
assert first['end_step'] == resumed['end_step'] == 520
assert first['l1_by_step'][500:] == resumed['l1_by_step']
assert first['device'] == resumed['device']
check(a,b,'checkpoint')
summary = {'status':'passed','device':first['device'],'data':first['config'],'fork_step':500,'final_step':520,
    'matching_resumed_losses':20,'final_state_fields_bitwise_verified':sorted(a),
    'l1_step_1':first['l1_by_step'][0],'l1_step_500':first['l1_by_step'][499],
    'l1_step_501':first['l1_by_step'][500],'l1_step_520':first['l1_by_step'][-1],
    'timing': {k:first[k] for k in
        ('training_loop_wall_s','step_median_ms','step_p95_ms','samples_per_second','cuda_peak_allocated_mib','cuda_peak_reserved_mib')}}
(out/'verification.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print({k:v for k,v in summary.items() if k != 'data'})
