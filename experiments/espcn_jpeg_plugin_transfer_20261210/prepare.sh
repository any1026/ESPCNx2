#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
mkdir -p status assets data
exec 9>queue.lock
flock -n 9
exec >>queue.log 2>&1
export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2
python=${PLUGIN_PYTHON:-/root/miniconda3/bin/python}
stage=environment
status() { printf '%s\n' "$2" > "status/$1.tmp"; mv "status/$1.tmp" "status/$1"; }
trap 'status "$stage" failed' ERR
trap 'status "$stage" interrupted; exit 130' INT TERM
task() {
    stage=$1
    shift
    if [[ -f "status/$stage" && $(cat "status/$stage") == completed ]]; then return; fi
    status "$stage" running
    printf '%s %s\n' "$(date -Is)" "$stage"
    "$@"
    status "$stage" completed
}
fetch() {
    local url=$1 path=$2
    if [[ ! -s "$path" ]]; then
        curl --fail --silent --show-error --location --retry 1 --connect-timeout 8 --max-time 110 \
            -o "$path.part" "$url"
        mv "$path.part" "$path"
    fi
}
environment() {
    "$python" -c 'import torch,PIL,numpy; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())'
    if ! "$python" -c 'from timm.models.layers import DropPath, to_2tuple, trunc_normal_'; then
        local timm=assets/timm-0.4.12-py3-none-any.whl
        if [[ ! -f "$timm" ]]; then timm=timm==0.4.12; fi
        "$python" -m pip install --disable-pip-version-check --no-deps --target "$PWD/deps" "$timm"
    fi
    "$python" -c 'from timm.models.layers import DropPath, to_2tuple, trunc_normal_'
}
swinir() {
    fetch https://raw.githubusercontent.com/JingyunLiang/SwinIR/33f6166/models/network_swinir.py assets/network_swinir.py
    fetch https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth assets/swinir_x2.pth
}
edsr() {
    local repo=https://raw.githubusercontent.com/sanghyun-son/EDSR-PyTorch/master/src/model
    mkdir -p assets/model
    fetch "$repo/common.py" assets/model/common.py
    fetch "$repo/edsr.py" assets/model/edsr.py
    fetch https://download.openmmlab.com/mmediting/restorers/edsr/edsr_x2c64b16_1x16_300k_div2k_20200604-19fe95ea.pth assets/edsr_x2.pt
}
dataset() {
    if [[ ! -s data/kodak/manifest.sha256 ]]; then
        if [[ ! -d data/kodak/.git ]]; then
            git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=15 clone --quiet --depth 1 \
                https://github.com/lemire/kodakimagecollection.git data/kodak
        fi
        (cd data/kodak && test "$(find . -maxdepth 1 -name 'kodim*.png' | wc -l)" -eq 24 
         git rev-parse HEAD > revision.txt
         sha256sum kodim*.png > manifest.tmp
         mv manifest.tmp manifest.sha256)
    fi
    (cd data/kodak && sha256sum -c manifest.sha256)
}

sha256sum -c inputs.sha256
if [[ -f transferred.sha256 ]]; then sha256sum -c transferred.sha256; fi
task environment environment
task swinir_assets swinir
task swinir_smoke "$python" -B verify.py smoke swinir
task edsr_assets edsr
task edsr_smoke "$python" -B verify.py smoke edsr
task kodak_data dataset
task paired_pilot "$python" -B verify.py pilot swinir edsr
