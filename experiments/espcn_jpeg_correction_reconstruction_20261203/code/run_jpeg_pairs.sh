#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
backbone=weights/b1_s100_best17000.pt
common=(--jpeg-pairs-only --cache cache --backbone "$backbone" --device cuda --seed 100 --batch-size 16 --workers 6 --steps 5000 --eval-every 500 --save-every 250 --log-every 100)
for spec in 'jpeg_pairs_seed100 relu' 'jpeg_pairs_scaled_seed100 scaled_leaky'; do
    read -r name variant <<< "$spec"
    resume=()
    if [ -f "runs/$name/latest.pt" ]; then resume=(--resume); fi
    python -u code/train.py "${common[@]}" --output "runs/$name" --corrector-variant "$variant" "${resume[@]}"
done
chosen=$(python - <<'PY'
import hashlib,json
from pathlib import Path
import torch
runs = {}
for name in ['seed100', 'jpeg_pairs_seed100', 'jpeg_pairs_scaled_seed100']:
    folder = Path('runs') / name
    last = torch.load(folder/'latest.pt', map_location='cpu', weights_only=True)
    best = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
    assert last['step'] == 5000 and best['step'] == last['best_step']
    runs[name] = dict(step=best['step'], score_db=best['best_score_db'],
                      checkpoint_sha256=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest())
name = max(runs, key=lambda r: runs[r]['score_db'])
selection = dict(selection_rule='highest mean paired PSNR-Y gain across four uncropped JPEG dev groups',
                 selected=name, runs=runs)
Path('runs/selection.json').write_text(json.dumps(selection, indent=2)+'\n')
print(name)
PY
)
echo "LOCKED_DEVELOPMENT_SELECTION=$chosen"
python -u code/evaluate_whole.py --archive /root/autodl-pub/DIV2K/HighResolution/DIV2K_valid_HR.zip --manifest code/holdout_hashes.json --backbone "$backbone" --checkpoint "runs/$chosen/best.pt" --operators code/operators.py --output holdout
echo HOLDOUT_FINISHED
