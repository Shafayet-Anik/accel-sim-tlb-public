#!/bin/bash
source gpu-simulator/setup_environment.sh

echo "Running Simulation 1: kmeans-rodinia-2.0-ft"
/workspaces/accel-sim-tlb/gpu-simulator/bin/release/accel-sim.out \
  -trace /workspaces/accel-sim-tlb/Rodina_Kmeans_traces/kmeans-rodinia-2.0-ft/_i___data_400_txt__g_data_400_result_txt__o/traces/kernelslist.g \
  -config /workspaces/accel-sim-tlb/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config \
  -config /workspaces/accel-sim-tlb/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config \
  -gpgpu_max_cycle 100000 \
  > /workspaces/accel-sim-tlb/kmeans-rodinia-2.0-ft_SM86_SASS.log 2>&1

echo "Simulation 1 Complete. Check log: kmeans-rodinia-2.0-ft_SM86_SASS.log"

echo "Running Simulation 2: kmeans-rodinia-3.1"
/workspaces/accel-sim-tlb/gpu-simulator/bin/release/accel-sim.out \
  -trace /workspaces/accel-sim-tlb/Rodina_Kmeans_traces/kmeans-rodinia-3.1/_o__i___data_28k_4x_features_txt/traces/kernelslist.g \
  -config /workspaces/accel-sim-tlb/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config \
  -config /workspaces/accel-sim-tlb/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config \
  -gpgpu_max_cycle 100000 \
  > /workspaces/accel-sim-tlb/kmeans-rodinia-3.1_SM86_SASS.log 2>&1

echo "Simulation 2 Complete. Check log: kmeans-rodinia-3.1_SM86_SASS.log"
