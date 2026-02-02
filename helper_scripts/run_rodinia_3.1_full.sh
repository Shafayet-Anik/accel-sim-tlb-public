#!/bin/bash
source gpu-simulator/setup_environment.sh

echo "Starting Rodinia 3.1 Kmeans full simulation..."
/workspaces/accel-sim-tlb/gpu-simulator/bin/release/accel-sim.out \
  -trace /workspaces/accel-sim-tlb/Rodina_Kmeans_traces/kmeans-rodinia-3.1/_o__i___data_28k_4x_features_txt/traces/kernelslist.g \
  -config /workspaces/accel-sim-tlb/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config \
  -config /workspaces/accel-sim-tlb/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config \
  > /workspaces/accel-sim-tlb/kmeans-rodinia-3.1_full_run.log 2>&1

echo "Simulation Complete. Check log: kmeans-rodinia-3.1_full_run.log"
