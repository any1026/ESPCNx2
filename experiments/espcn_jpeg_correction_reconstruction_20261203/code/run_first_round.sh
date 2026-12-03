#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
backbone=weights/b1_s100_best17000.pt
echo "d5fd5840c45bc3c0c14b0853e671eb7aef52e4406adc8bc061a2b5bf1ac20d46  $backbone" | sha256sum -c -
common=(--backbone "$backbone" --cache cache --device cuda --batch-size 16 --seed 100)
smoke=(--eval-every 1 --save-every 1 --log-every 1 --edge-start 1 --workers 2)
python -u code/train.py "${common[@]}" "${smoke[@]}" --output checks/continuous --steps 2
python -u code/train.py "${common[@]}" "${smoke[@]}" --output checks/restart --steps 1
python -u code/train.py "${common[@]}" "${smoke[@]}" --output checks/restart --steps 2 --resume
python - <<'PY'
import torch
a,b = [torch.load(f'checks/{run}/latest.pt', map_location='cpu', weights_only=True)
       for run in ('continuous','restart')]
assert a['step'] == b['step'] == 2
assert a['train_history'] == b['train_history'] and a['dev_history'] == b['dev_history']
for key in a['corrector']:
    assert torch.equal(a['corrector'][key], b['corrector'][key]), key
for key, state in a['optimizer']['state'].items():
    for name, tensor in state.items():
        assert torch.equal(tensor, b['optimizer']['state'][key][name]), (key,name)
print('GPU_RESUME_VERIFIED step=2 parameters, Adam state and metrics identical', flush=True)
PY
python -u code/train.py "${common[@]}" --workers 6 --steps 5000 --eval-every 500 --save-every 250 --log-every 100 --output runs/seed100
echo TRAINING_FINISHED
