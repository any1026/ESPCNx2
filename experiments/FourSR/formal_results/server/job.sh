#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
job_root="$PWD"
exec 9>job.lock
flock -n 9 || exit 73
export PATH=/root/miniconda3/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export DIV2K="$PWD/data"
export TZ=Asia/Shanghai
echo $$ > job.pid
stage() { printf '%s %s\n' "$(date -Is)" "$*" | tee "$job_root/status"; }
trap 'stage "FAILED at line $LINENO (exit $?)"' ERR
stage "verify package and prepare DIV2K"
python -B prepare.py
cd FourSR
(sha256sum --quiet -c SHA256SUMS)
if [[ ! -f ../smoke.ok ]]; then
  bash server.sh smoke
  python -B ../resume_check.py
  touch ../smoke.ok
fi
cd ..
stage "formal training"
cd FourSR
python -B train.py --div "$DIV2K" --out runs/div --device cuda --seeds 100 101 102
cd ..
stage "DIV2K evaluation"
cd FourSR
for split in dev test; do
  groups=(mixed q25 q80)
  [[ "$split" != test ]] || groups+=(q15 q85 clean)
  python -B evaluate.py --div "$DIV2K" --out runs/div --split "$split" --seeds 100 101 102 --groups "${groups[@]}" --ssim all
  python -B merge.py --out runs/div --tag "$split" --seeds 100 101 102
done
cd ..
stage "external evaluation and inference measurements"
python -B supplement.py
stage "server evaluation complete"
