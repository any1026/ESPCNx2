#!/usr/bin/env bash
# Run with bash. Downloads and training are separate for CPU-only preparation.
set -euo pipefail
cd "$(dirname "$0")"
div="${DIV2K:-$PWD/data/DIV2K}"
vimeo="${VIMEO:-$PWD/data/vimeo_subset}"
action="${1:-help}"
shift || true
runjob() {
  local label="$1"
  shift
  mkdir -p logs
  python -B -u run.py --div "$div" --out "runs/$label" "$@" 2>&1 | tee -a "logs/$label.log"
}
case "$action" in
  prepare)
    python -B -u fetch_div2k.py --div "$div"
    ;;
  vimeo)
    if [[ -n "${VIMEO_ZIP:-}" ]]; then
      python -B -u extract_vimeo.py --archive "$VIMEO_ZIP" --out "$vimeo" "$@"
    else
      python -B -u extract_vimeo.py --remote septuplet --out "$vimeo" "$@"
    fi
    ;;
  smoke) runjob smoke --mode smoke "$@" ;;
  div) runjob div --mode formal "$@" ;;
  mix) runjob mix --mode formal --vimeo "$vimeo" "$@" ;;
  transfer) runjob div --mode formal --vimeo "$vimeo" --external-only "$@" ;;
  *)
    echo 'bash server.sh prepare | vimeo | smoke | div | mix | transfer'
    echo 'Optional environment: DIV2K, VIMEO, VIMEO_ZIP. Add --seeds 100 101 102 to training commands.'
    ;;
esac

