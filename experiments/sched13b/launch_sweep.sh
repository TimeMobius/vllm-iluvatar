#!/usr/bin/env bash
# Start a sweep batch inside the ilu-dev container on GPU4 (detached).
# Usage: launch_sweep.sh <batch-json-basename> [--only tag,tag]
set -euo pipefail
batch="$1"; shift || true
name="$(basename "$batch" .json)"
log="/mnt/data/Codes/logs/sched13b_sweep_${name}.log"
pidfile="/tmp/sched13b_sweep_${name}.pid"
docker exec -d \
  -e CUDA_VISIBLE_DEVICES=4 \
  -e PYTHONPATH=/mnt/data/Codes/worktrees/sched13b \
  -e OPENBLAS_NUM_THREADS=1 \
  ilu-dev bash -lc "echo \$\$ > ${pidfile}; exec python3 /mnt/data/Codes/experiments/sched13b/sweep_runner.py --batch /mnt/data/Codes/experiments/sched13b/${batch} $* > ${log} 2>&1"
echo "launched $name log=$log"
