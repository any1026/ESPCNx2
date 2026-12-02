#!/usr/bin/env bash
set -eo pipefail
if [[ $# -lt 4 ]]; then
    echo "Usage: bash run_matrix.sh {train|dev|test} CACHE RUNS STEPS [SEED ...]" >&2
    exit 2
fi
action="$1"
cache="$2"
runs="$3"
steps="$4"
shift 4
if [[ $# -eq 0 ]]; then
    set -- 100
fi
python_bin="$PYTHON"
if [[ -z "$python_bin" ]]; then python_bin=python; fi
trainer="$(dirname "$0")/train_split.py"
for seed in "$@"; do
    for variant in base joint parallel split split_aux; do
        output="$runs/$seed/$variant"
        mkdir -p "$output"
        case "$action" in
            train)
                resume=()
                if [[ -f "$output/latest.pt" ]]; then resume+=(--resume); fi
                "$python_bin" -B "$trainer" train --variant "$variant" --cache "$cache" \
                    --output "$output" --seed "$seed" --steps "$steps" --dev-every 500 --device cuda \
                    "${resume[@]}" 2>&1 | tee -a "$output/train.log"
                ;;
            dev|test)
                if [[ ! -f "$output/best.pt" ]]; then
                    echo "Missing completed run in $output" >&2
                    exit 1
                fi
                "$python_bin" - "$output" "$steps" <<'PY'
import json, sys
from pathlib import Path
record = json.loads((Path(sys.argv[1]) / 'progress.json').read_text(encoding='utf-8'))
if record['step'] != int(sys.argv[2]) or record['step'] != record['config']['steps']:
    raise SystemExit('The training run did not reach its recorded budget.')
PY
                "$python_bin" -B "$trainer" evaluate --checkpoint "$output/best.pt" --cache "$cache" \
                    --split "$action" --output "$output/$action" --device cuda
                if [[ "$variant" == "split_aux" ]]; then
                    for branch in jpeg blur; do
                        "$python_bin" -B "$trainer" evaluate --checkpoint "$output/best.pt" --cache "$cache" \
                            --split "$action" --output "$output/$action-disabled-$branch" \
                            --device cuda --disabled "$branch"
                    done
                fi
                ;;
            *) echo "Unknown action: $action" >&2; exit 2 ;;
        esac
    done
done
