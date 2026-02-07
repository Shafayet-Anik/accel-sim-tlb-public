#!/bin/bash
source gpu-simulator/setup_environment.sh

echo "Starting Rodinia 3.1 LUD simulation..."
/workspaces/accel-sim-tlb/gpu-simulator/bin/release/accel-sim.out \
  -trace /workspaces/accel-sim-tlb/traces/lud-rodinia-3.1/_i___data_512_dat/traces/kernelslist.g \
  -config /workspaces/accel-sim-tlb/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config \
  -config /workspaces/accel-sim-tlb/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config \
  > /workspaces/accel-sim-tlb/lud-rodinia-3.1_run.log 2>&1

echo "Simulation Complete. Check log: lud-rodinia-3.1_run.log"
