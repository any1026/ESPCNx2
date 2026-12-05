#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs runs
exec 9>logs/run.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

train_one() {
    local variant=$1
    local output="runs/$variant"
    local resume=()
    if [ -f "$output/latest.pt" ] || [ -f "$output/config.json" ]; then
        resume=(--resume)
    fi
    python -u code/train.py --cache cache --backbone "weights/$variant.pt" --variant "$variant" \
        --output "$output" --seed 100 --device cuda --steps 20000 --batch-size 16 --workers 4 \
        --jpeg-pairs-only --corrector-variant scaled_leaky --eval-every 500 --save-every 250 \
        --log-every 250 "${resume[@]}"
}

train_one B2 >>logs/B2_train.log 2>&1 &
b2_pid=$!
train_one B3 >>logs/B3_train.log 2>&1 &
b3_pid=$!
b2_status=0
b3_status=0
wait "$b2_pid" || b2_status=$?
wait "$b3_pid" || b3_status=$?
echo "B2 exit=$b2_status, B3 exit=$b3_status"
if [ "$b2_status" -ne 0 ] || [ "$b3_status" -ne 0 ]; then
    exit 1
fi
touch logs/training_done.ok
