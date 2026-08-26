#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
roboracer_image="${ROBORACER_SIM_IMAGE:-roboracer-sim}"
roboracer_rollout_dir="${ROBORACER_SIM_ROLLOUT_DIR:-$SCRIPT_DIR/artifacts/rollouts}"
roboracer_viewer_port="${ROBORACER_SIM_VIEWER_PORT:-8000}"
roboracer_gpu_args=()

if [[ "${ROBORACER_SIM_USE_GPU:-0}" == "1" ]]; then
    roboracer_gpu_args+=(--gpus all)
fi

mkdir -p "$roboracer_rollout_dir"

docker run --rm -it \
    "${roboracer_gpu_args[@]}" \
    --publish "$roboracer_viewer_port:8000" \
    --volume "$roboracer_rollout_dir:/data/rollouts:ro" \
    "$roboracer_image"
