#!/usr/bin/env bash
# Run one verified UAQuad PressButton ST policy from the 2026-10-15 experiment archive.
set -euo pipefail
if (( $# < 4 )); then
    echo 'Usage: serve_archive.sh pi0|pi05 GPU|cpu ARCHIVE_ROOT RUNTIME_DIR [--matched] [--cpu-list LIST] [--port PORT]' >&2
    exit 2
fi
variant=$1
gpu=$2
archive=$(realpath -e "$3")
mkdir -p "$4"
runtime=$(realpath -e "$4")
image=ambench:research-policy
port=18137
shift 4
matched=false
cpu_options=()
while (( $# )); do
    case "$1" in
        --matched) matched=true; shift ;;
        --cpu-list) cpu_options+=(--cpuset-cpus "$2"); shift 2 ;;
        --port) port=$2; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
path=checkpoints/extensions-20261015/openpi/uaquad
source_dir="$archive/sources/extensions-20261015/source/ambench_learn"
launcher=$(realpath -e "$(dirname "$0")/seeded_openpi.py")
manifest="${variant}_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative_uaquad_press_st80_${variant}_full_extensions20261015_v2_fsdp2.json"

[[ $variant == pi0 || $variant == pi05 ]]
[[ $gpu =~ ^[0-9]+$ || $gpu == cpu ]]
[[ -f "$archive/$path/provenance/$manifest" ]]
[[ -f "$source_dir/ambench_learn/policies/pi/serve.py" ]]
mkdir -p "$runtime"/{scratch,home,cache/openpi/big_vision}
cp "$archive/cache/openpi/big_vision/paligemma_tokenizer.model" "$runtime/cache/openpi/big_vision/"
export TMPDIR="$runtime/scratch"

platforms=cuda,cpu
devices=(--gpus "device=$gpu" -e LD_LIBRARY_PATH=)
if [[ $gpu == cpu ]]; then
    [[ $matched == false ]] || { echo 'Use --matched only with a GPU' >&2; exit 2; }
    platforms=cpu
    devices=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void)
elif [[ $matched == true ]]; then
    # Keep the environment's CUDA runtime intact. Only mount matching driver libraries.
    libdir=/usr/lib/x86_64-linux-gnu
    version=$(cat /sys/module/nvidia/version)
    uuid=$(LD_PRELOAD="$libdir/libnvidia-ml.so.$version" nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ $uuid == GPU-* ]]
    info=$(grep -Fl "$uuid" /proc/driver/nvidia/gpus/*/information)
    minor=$(awk '/^Device Minor:/ {print $3}' "$info")
    [[ $minor =~ ^[0-9]+$ ]]
    devices=(--runtime=runc --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools
             "--device=/dev/nvidia$minor" -e NVIDIA_VISIBLE_DEVICES=void -e LD_LIBRARY_PATH=/opt/driver)
    for lib in cuda:1 nvidia-ml:1 nvidia-nvvm:4 nvidia-ptxjitcompiler:1 "nvidia-gpucomp:$version"; do
        src="$libdir/lib${lib%:*}.so.$version"
        [[ -f $src ]]
        devices+=(-v "$src:/opt/driver/lib${lib%:*}.so.${lib#*:}:ro")
    done
fi

exec docker run --rm --init --shm-size=2g --network host --user "$(id -u):$(id -g)" "${devices[@]}" \
    "${cpu_options[@]}" \
    -v "$source_dir:/work/source:ro" -v "$archive/$path:/data/$path:ro" -v "$runtime:/work/openpi" \
    -v "$launcher:/work/seeded_openpi.py:ro" \
    -e PYTHONPATH=/work/source -e TMPDIR=/work/openpi/scratch -e HOME=/work/openpi/home \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e OPENPI_DATA_HOME=/work/openpi/cache/openpi -e HF_HOME=/work/openpi/cache/hf \
    -e JAX_COMPILATION_CACHE_DIR=/work/openpi/cache/jax -e "JAX_PLATFORMS=$platforms" \
    -e TORCHDYNAMO_DISABLE=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e WANDB_MODE=disabled \
    -w /opt/openpi --entrypoint /opt/openpi/.venv/bin/python "$image" \
    /work/seeded_openpi.py --manifest "/data/$path/provenance/$manifest" --host 127.0.0.1 --port "$port"
