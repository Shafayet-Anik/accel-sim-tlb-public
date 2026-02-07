#!/bin/bash
source gpu-simulator/setup_environment.sh

echo "Starting Rodinia 3.1 NW simulation..."
/workspaces/accel-sim-tlb/gpu-simulator/bin/release/accel-sim.out \
  -trace /workspaces/accel-sim-tlb/traces/nw-rodinia-3.1/2048_10/traces/kernelslist.g \
  -config /workspaces/accel-sim-tlb/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config \
  -config /workspaces/accel-sim-tlb/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config \
  > /workspaces/accel-sim-tlb/nw-rodinia-3.1_run.log 2>&1

echo "Simulation Complete. Check log: nw-rodinia-3.1_run.log"
