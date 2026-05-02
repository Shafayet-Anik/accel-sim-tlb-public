#!/bin/bash
# Run TLB MSHR stress test under all three configurations and print key stats.
set -e

REPO_ROOT=/workspaces/accel-sim-tlb
SIM=$REPO_ROOT/gpu-simulator/bin/release/accel-sim.out
GPGPU_CFG=$REPO_ROOT/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config
TRACE_CFG=$REPO_ROOT/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config
TRACE=$REPO_ROOT/tests/tlb_mshr_stress/traces/kernelslist.g
RESULTS=$REPO_ROOT/tests/tlb_mshr_stress/results
HERE=$(dirname "$(readlink -f "$0")")

source $REPO_ROOT/gpu-simulator/setup_environment.sh

run_config() {
    local label=$1
    local override=$2
    local outfile=$RESULTS/run_${label}.log

    echo "=== Running Config ${label} ==="
    $SIM \
        -trace  $TRACE \
        -config $GPGPU_CFG \
        -config $TRACE_CFG \
        -config $override \
        > $outfile 2>&1

    echo "  Log: $outfile"
    echo "  --- MSHR / TLB stats ---"
    grep -E "MSHR Alloc Fail|MSHR Merge Fail|MSHR Entries|MSHR Hits|MSHR Hit Rate|TLB_Accesses|TLB_Misses|DeadEntryMissRatio|gpgpu_n_tlb_stall|BurstStagger|BurstAging|BurstScore" $outfile || true
    echo ""
}

mkdir -p $RESULTS

run_config "A_debug"          $HERE/config_A_debug.txt
run_config "B_production"     $HERE/config_B_production.txt
run_config "C_tiny_l2"        $HERE/config_C_tiny_l2.txt
run_config "D_burst_scheduler" $HERE/config_D_burst_scheduler.txt

# Hot/cold O3 runs use a separate 3-kernel trace
run_hotcold() {
    local label=$1
    local override=$2
    local outfile=$RESULTS/run_${label}.log

    echo "=== Running Config ${label} ==="
    $SIM \
        -trace  $HERE/traces/kernelslist_hotcold.g \
        -config $GPGPU_CFG \
        -config $TRACE_CFG \
        -config $override \
        > $outfile 2>&1

    echo "  Log: $outfile"
    echo "  --- Dead-entry / O3 stats ---"
    grep -E "DeadEntryMiss|DeadEntryProtection|gpgpu_n_tlb_stall|gpu_sim_cycle" $outfile || true
    echo ""
}

run_hotcold "E_hotcold_baseline"  $HERE/config_E_hotcold_baseline.txt
run_hotcold "F_hotcold_protected" $HERE/config_F_hotcold_protected.txt

echo "All runs complete. Full logs in $RESULTS/"
