#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tb="$root/testbench"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=0
export PTX_SIM_MODE_FUNC=0
config="$root/configs/SM90_H100"
build=${TESTBENCH_BUILD_DIR:-"$tb/build"}
build=$(realpath -m "$build")

if [[ -z ${GPGPUSIM_CONFIG:-} ]]; then
    cd "$root"
    # setup_environment reads optional variables that can be unset.
    set +u
    source ./setup_environment
    set -u
fi
lib="$root/lib/$GPGPUSIM_CONFIG"
if [[ ! -f "$lib/libcudart.so" ]]; then
    echo "Build the simulator with make from the repository root." >&2
    exit 1
fi
mkdir -p "$build/bin"

compile() {
    local name=$1
    "$CUDA_INSTALL_PATH/bin/nvcc" -O3 -std=c++17 --cudart shared \
        -gencode arch=compute_90,code=compute_90 \
        -lblas "$tb/$name.cu" -o "$build/bin/$name"
}

run() {
    local name=$1 mode=$2 job="$1-$2"
    local dir="$build/$job" runtime="$lib"
    local args=()
    if [[ $name == 03_tensor_parallel && ${TESTBENCH_DENSE_TP:-0} != 1 ]]; then
        args+=(--sparse)
    fi
    mkdir -p "$dir"
    cp "$config"/* "$dir/"
    {
        echo '-gpgpu_perf_sim_memcpy 0'
        if [[ $mode != baseline ]]; then
            echo '-gpgpu_hbm_pool 1'
            if [[ $mode == 4tb ]]; then
                echo '-gpgpu_hbm_pool_bw_tbps 4'
            fi
            if [[ $name == 09_backpressure ]]; then
                echo '-gpgpu_hbm_pool_queue_depth 4'
            fi
        else
            runtime=${FLASHGPU_BASELINE_LIB:-$lib}
        fi
    } >> "$dir/gpgpusim.config"
    (
        cd "$dir"
        if ! LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$build/bin/$name" "${args[@]}" >simulation.log 2>&1; then
            tail -n 30 simulation.log >&2
            exit 1
        fi
    )
    grep -Fqx "PASS $name" "$dir/simulation.log"
    echo "PASS $job"
}

jobs=()
schedule() {
    if [[ ${TESTBENCH_PARALLEL:-0} == 1 ]]; then
        run "$@" &
        jobs+=("$!")
    else
        run "$@"
    fi
}

for source in "$tb"/*.cu; do
    name=$(basename "$source" .cu)
    if [[ $# -eq 0 || " $* " == *" ${name:0:2} "* ]]; then
        compile "$name"
        if [[ $name == 01_gemm ]]; then
            schedule "$name" baseline
        fi
        schedule "$name" 5tb
        if [[ $name == 04_bandwidth ]]; then
            schedule "$name" 4tb
        fi
    fi
done
failed=0
for job in "${jobs[@]}"; do
    wait "$job" || failed=1
done
if (( failed )); then
    exit "$failed"
fi
if [[ $# -eq 0 ]]; then
    python3 "$tb/summarize.py" "$build" "$tb/results"
fi
