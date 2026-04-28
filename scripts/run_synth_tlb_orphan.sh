#!/usr/bin/env bash
# Generate the synthetic TLB-orphan trace and run it under SM86 SASS with TLB on.
# Aborts the run with timeout(1) so a hang turns into a clean exit. Reports
# whether the orphan-MSHR deadlock signature appeared.
set -u

ROOT=/workspaces/accel-sim-tlb
TRACE_DIR=${TRACE_DIR:-$ROOT/traces/synth_tlb_orphan/traces}
TIMEOUT_SEC=${TIMEOUT_SEC:-120}      # 2 min; deadlock expected at ~51k cycles (seconds of wallclock)
MAX_CYCLE=${MAX_CYCLE:-150000}       # enough margin over expected ~51036 cycle deadlock

LOADS=${LOADS:-1}
POOL=${POOL:-2}
CLUSTERS=${CLUSTERS:-2}

SIM=$ROOT/gpu-simulator/bin/release/accel-sim.out
GPGPUSIM_CFG=$ROOT/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070_orphan_test/gpgpusim.config
TRACE_CFG=$ROOT/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config
GPGPUSIM_LIB=$(find "$ROOT/gpu-simulator/gpgpu-sim/lib" -name "libcudart.so" 2>/dev/null | head -1 | xargs dirname)
export LD_LIBRARY_PATH="$GPGPUSIM_LIB:${LD_LIBRARY_PATH:-}"

[ -x "$SIM" ] || { echo "missing sim binary: $SIM" >&2; exit 2; }
[ -n "$GPGPUSIM_LIB" ] || { echo "cannot find GPGPU-Sim libcudart.so — run 'make' first" >&2; exit 2; }

echo "[synth] generating trace clusters=$CLUSTERS loads/warp=$LOADS pool=$POOL"
python3 "$ROOT/scripts/gen_synth_tlb_orphan_trace.py" \
  --out "$TRACE_DIR" --clusters "$CLUSTERS" \
  --loads-per-warp "$LOADS" --pool-size "$POOL" || exit $?

mkdir -p "$ROOT/results"
LOG=$ROOT/results/synth_tlb_orphan_$(date +%Y%m%d_%H%M%S).log

echo "[synth] running (timeout=${TIMEOUT_SEC}s, max_cycle=$MAX_CYCLE)"
echo "[synth] log=$LOG"
start=$(date +%s)
timeout --foreground -s INT "${TIMEOUT_SEC}s" \
  "$SIM" \
    -trace "$TRACE_DIR/kernelslist.g" \
    -config "$GPGPUSIM_CFG" \
    -config "$TRACE_CFG" \
    -gpgpu_max_cycle "$MAX_CYCLE" \
  >"$LOG" 2>&1
rc=$?
elapsed=$(( $(date +%s) - start ))

deadlocked=0; orphan=0
grep -q "deadlock detected" "$LOG" && deadlocked=1
grep -qE 'MSHR\[0\] vpn=0x[0-9a-f]+ ready=0 .* age=[0-9]+' "$LOG" && orphan=1
last_cycle=$(grep -oE 'gpu_tot_sim_cycle[ =]+[0-9]+' "$LOG" | tail -1 | grep -oE '[0-9]+$')

echo "----- verdict (elapsed=${elapsed}s, sim rc=$rc) -----"
echo "last cycle reached  : ${last_cycle:-unknown}"
echo "deadlock abort      : $deadlocked"
echo "L1 orphan MSHR seen : $orphan"
if [ "$deadlocked" = 1 ] && [ "$orphan" = 1 ]; then
  echo "RESULT: REPRODUCED — synthetic trace hit the orphan deadlock"
  exit 0
elif [ "$deadlocked" = 1 ]; then
  echo "RESULT: deadlock fired but not the orphan signature — different bug"
  exit 1
elif [ "$rc" = 124 ]; then
  echo "RESULT: TIMEOUT — bug did not fire in ${TIMEOUT_SEC}s; try LOADS↑ or POOL↓"
  exit 3
elif [ "$last_cycle" != "" ] && [ "$last_cycle" -ge "$MAX_CYCLE" ] 2>/dev/null; then
  echo "RESULT: hit MAX_CYCLE without deadlock — increase LOADS or check fix is intact"
  exit 4
else
  echo "RESULT: clean run (kernel finished); fix may be holding for this stress pattern"
  exit 0
fi
