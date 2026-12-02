#!/usr/bin/env bash
set -Eeuo pipefail

work=$(realpath "$1")
dev=$(realpath "$2")
python=$(realpath "$3")
source_dir=$(cd "$(dirname "$0")" && pwd)
cd "$work"
mkdir -p status
exec 9>evaluation.lock
flock -n 9 || exit 2
exec >>evaluation.log 2>&1
export PYTHONUTF8=1

weights=("$work/weights/100/weights.pt" "$work/weights/101/weights.pt" "$work/weights/102/weights.pt")
archive="$work/bsds500.tar.gz"
stage=inputs
status() { printf '%s\n' "$2" > "status/$1.tmp"; mv "status/$1.tmp" "status/$1"; }
trap 'status "$stage" failed' ERR
trap 'status "$stage" interrupted; exit 130' INT TERM
run_stage() {
    stage=$1
    shift
    if [ -f "status/$stage" ] && [ "$(cat "status/$stage")" = completed ]; then
        return
    fi
    status "$stage" running
    printf '%s %s\n' "$(date -Is)" "$stage"
    "$@"
    status "$stage" completed
}

check_inputs() {
    test -s "$archive"
    for path in "${weights[@]}"; do test -s "$path"; done
}
smoke() {
    : > smoke.log
    for path in "${weights[@]}"; do
        "$python" -B "$source_dir/smoke.py" --device cuda --weights "$path" --input "$dev/0801.png" | tee -a smoke.log
    done
}
short_flow() {
    local -a command=("$python" -B "$source_dir/evaluate.py" --dev-dir "$dev" --limit 4
                      --weights "${weights[@]}" --output "$work/short" --device cuda)
    if [ ! -f short/records/0802.json ]; then "${command[@]}" --stop-after 2; fi
    sha256sum short/records/0801.json short/records/0802.json > short/first_records.sha256
    "${command[@]}"
    sha256sum -c short/first_records.sha256
}
audit() {
    "$python" -B "$source_dir/audit.py" --archive "$archive" --weights "${weights[@]}" \
        --smoke "$work/smoke.log" --short "$work/short" --output "$work/audit.json"
}
full() {
    # Refresh the audit immediately before opening the external split, including on resume.
    audit
    "$python" -B "$source_dir/evaluate.py" --archive "$archive" --weights "${weights[@]}" \
        --output "$work/full" --device cuda
}
acceptance() {
    "$python" -B - <<'PY'
import json
from pathlib import Path
audit = json.loads(Path('audit.json').read_text())
full = json.loads(Path('full/summary.json').read_text())
context = full['context']
assert (audit['status'], full['images'], full['rows']) == ('passed', 100, 9000)
assert (context['dataset'], context['weights'], context['files']) == (
    audit['holdout_sha256'], audit['weights'], audit['code'])
assert len(list(Path('full/records').glob('*.json'))) == 100
print('PASS acceptance: 100 image checkpoints, 9000 paired measurements, audit fingerprints match')
PY
}

run_stage inputs check_inputs
run_stage smoke smoke
run_stage short short_flow
run_stage audit audit
run_stage full full
run_stage acceptance acceptance
