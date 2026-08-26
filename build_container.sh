#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
roboracer_image="${ROBORACER_SIM_IMAGE:-roboracer-sim}"

# Extra docker-build options may be passed directly, for example:
#   ./build_container.sh --build-arg \
#     'ROBORACER_EXTRAS=--extra training --extra viewer --extra cuda'
docker build --file "$SCRIPT_DIR/Dockerfile" --tag "$roboracer_image" "$@" "$SCRIPT_DIR"
