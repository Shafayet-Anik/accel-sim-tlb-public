#!/bin/bash
source gpu-simulator/setup_environment.sh

NUM_KERNELS=10
TRACE_DIR=/workspaces/accel-sim-tlb/traces/polybench-fdtd2d_NX2048_NY2048_T25/NO_ARGS/traces
ORIG_LIST=${TRACE_DIR}/kernelslist.g
TRIMMED_LIST=${TRACE_DIR}/kernelslist_first${NUM_KERNELS}.g

echo "Generating trimmed kernel list with first ${NUM_KERNELS} kernels..."
awk -v n=${NUM_KERNELS} '
  /^MemcpyHtoD/ { print; next }
  /^kernel-/    { if (++k <= n) print; next }
  { print }
' "${ORIG_LIST}" > "${TRIMMED_LIST}"

echo "Starting Polybench FDTD-2D (NX=2048, NY=2048, T=25) simulation with ${NUM_KERNELS} kernels..."
/workspaces/accel-sim-tlb/gpu-simulator/bin/release/accel-sim.out \
  -trace "${TRIMMED_LIST}" \
  -config /workspaces/accel-sim-tlb/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config \
  -config /workspaces/accel-sim-tlb/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config \
  > /workspaces/accel-sim-tlb/polybench-fdtd2d_NX2048_NY2048_T25_run.log 2>&1

echo "Simulation Complete. Check log: polybench-fdtd2d_NX2048_NY2048_T25_run.log"
