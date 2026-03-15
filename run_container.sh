#!/usr/bin/env bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

docker run --gpus all -it \
    --name roboracer_sim_container \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -v /dev/dri:/dev/dri --device /dev/dri \
    -v $SCRIPT_DIR/:/root/roboracer_sim \
    roboracer_sim