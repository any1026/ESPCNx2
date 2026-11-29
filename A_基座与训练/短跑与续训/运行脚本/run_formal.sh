#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="$1"
mode="$2"
if [ "$mode" = startup ] && [ "$#" -eq 2 ]; then
    data=(--pairs-csv startup/samples.csv)
elif [ "$mode" = div2k ] && [ "$#" -eq 3 ]; then
    "$python_bin" -B - "$3" <<'PY'
import json
from pathlib import Path
import sys
split = json.loads(Path('div2k_splits.json').read_text(encoding='utf-8'))['splits']['train']
expected = {f'{n:04d}.png' for n in range(int(split['first_id']), int(split['last_id']) + 1)}
found = {p.name for p in Path(sys.argv[1]).iterdir() if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}}
assert len(expected) == split['count'] and found == expected, 'HR files must match the B training split'
PY
    data=(--hr-dir "$3" --cache-hr)
else
    echo 'Usage: bash run_short.sh PYTHON startup | bash run_short.sh PYTHON div2k HR_DIR' >&2
    exit 2
fi
"$python_bin" -B -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
mkdir -p results
output="results/b0_$mode"
mkdir "$output"
{
    "$python_bin" --version
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    "$python_bin" -B -c 'import torch,PIL,numpy; print(torch.__version__, torch.version.cuda, PIL.__version__, numpy.__version__)'
} > "$output/environment.txt"
common=(train-b0 "${data[@]}" --device cuda --batch-size 16 --seed 100 --schedule-steps 20000)
"$python_bin" -B run_baselines_formal.py "${common[@]}" --steps 520 --checkpoint "$output/continuous.pt" --keep-checkpoints > "$output/continuous.json"
cp -- "$output/continuous.step000500.pt" "$output/resumed.pt"
"$python_bin" -B run_baselines_formal.py "${common[@]}" --steps 20 --checkpoint "$output/resumed.pt" --resume > "$output/resumed.json"
"$python_bin" -B verify_resume.py "$output"
