#!/usr/bin/env bash
xhost +local:docker >/dev/null
docker run --rm -it --gpus all --net host -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v "$PWD:/root/workspaces" tictactoe-arm:latest bash
