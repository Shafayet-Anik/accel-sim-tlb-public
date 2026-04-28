#!/usr/bin/env python3
"""
Generate a synthetic accel-sim trace that deterministically triggers the L1D TLB
MSHR orphan deadlock in commit 5ee339a.

Root cause:
  The fast path (gpu-tlb.cc:1553-1561, added by f4d6900) returns TLB_MISS_PENDING
  whenever the L1 MSHR holds the mf AND L2 has no cached translation, even when L2
  has no inflight work at all (the orphan condition).  The orphan recovery added by
  5ee339a lives in the slow path, which the fast path bypasses.

Trigger mechanism:
  The orphan fires when a VPN is BOTH filled and evicted from the L2 TLB within a
  single L2 cycle() call (before the shader retry).  With a 1-way L2 TLB any two
  VPNs in the same set trigger this: V0 fills the set, then V1 fills the same set
  and evicts V0.  The warp waiting for V0 retries in the same sim step after cycle()
  has run, sees L2 probe == TLB_MISS, hits the fast path, and is stuck forever.

Requires:
  The SM86_RTX3070_orphan_test config (L2 TLB changed to 1-way, 16-entry):
    -gpgpu_l2tlb_config 16:4:80:80:128:8:1:16
  With that config: set_index = VPN % 16.  VPN_base = 0x7f0001000 → VPN_base % 16 = 0.
  V1 = VPN_base + 16 → (VPN_base+16) % 16 = 0.  Both in set 0. ✓

Trace structure:
  * 2 thread blocks, 1 warp each  (grid = (2,1,1), block = (32,1,1))
  * TB 0 / warp 0 → 1 × LDG.E to V0, then EXIT   (victim warp, gets orphaned)
  * TB 1 / warp 0 → 1 × LDG.E to V1, then EXIT   (completes normally)

Expected outcome:
  Both walks start in the same sim cycle (~cycle 20) and complete together
  (~cycle 1036).  V1's fill evicts V0.  The V0 warp is orphaned; after the V1
  warp exits the deadlock detector fires within 50 k idle cycles.
"""

import argparse
import os

ARCH_OPCODE_VERSION = {
    "ampere": 86,   # SM86 (RTX 3070)
}

HEADER_TEMPLATE = """\
-kernel name = synth_tlb_orphan_repro
-kernel id = {kid}
-grid dim = ({gx},1,1)
-block dim = ({bx},1,1)
-shmem = 0
-nregs = 4
-binary version = {binver}
-cuda stream id = 0
-shmem base_addr = 0x00007f0001000000
-local mem base_addr = 0x00007f0002000000
-nvbit version = 1.7.6
-accelsim tracer version = 5
-enable lineinfo = 0

#traces format = [line_num] PC mask dest_num [reg_dests] opcode src_num [reg_srcs] mem_width [adrrescompress?] [mem_addresses] immediate

"""

def gen(out_dir, n_clusters=2, warps_per_tb=1, loads_per_warp=1,
        pool_size=2, arch="ampere"):
    """
    Generate the minimal orphan-trigger trace.

    pool_size: number of distinct VPNs to cycle through per warp.  With the
               1-way test config (16 sets) two VPNs in the same set are enough.
               VPN stride = 16 in VPN space keeps both in set 0.

    n_clusters: how many thread blocks (= SMs in use).  The default of 2 is the
                minimum to get two concurrent walks.  Larger values increase the
                chance of simultaneous walk completions without hurting correctness.
    """
    os.makedirs(out_dir, exist_ok=True)
    binver = ARCH_OPCODE_VERSION[arch]
    block_x = warps_per_tb * 32

    # Base virtual address; VPN_base = 0x7f0001000, VPN_base % 16 = 0  (set 0).
    # Each pool slot is 16 VPN units apart so all slots stay in set 0.
    base = 0x7f0001000000
    vpn_stride = 16          # keeps VPN % 16 == 0 for every slot
    addr_stride = vpn_stride * 4096   # bytes between consecutive pool slots

    # Over-allocate the MemcpyHtoD to cover the whole pool.
    memcpy_count = pool_size * addr_stride

    kernels_list = os.path.join(out_dir, "kernelslist.g")
    kernel_file  = os.path.join(out_dir, "kernel-1-synth.traceg")

    with open(kernels_list, "w") as f:
        f.write(f"MemcpyHtoD,0x{base:016x},{memcpy_count}\n")
        f.write("kernel-1-synth.traceg\n")

    with open(kernel_file, "w") as f:
        f.write(HEADER_TEMPLATE.format(kid=1, gx=n_clusters, bx=block_x, binver=binver))

        for tb in range(n_clusters):
            f.write("#BEGIN_TB\n\n")
            f.write(f"thread block = {tb},0,0\n\n")
            for w in range(warps_per_tb):
                f.write(f"warp = {w}\n")
                f.write(f"insts = {loads_per_warp + 1}\n")
                pc = 0
                for i in range(loads_per_warp):
                    # Cycle through pool slots so different TBs/warps hit different VPNs
                    # (and competing VPNs end up in the same L2 set).
                    slot = (tb * warps_per_tb + w + i) % pool_size
                    addr = base + slot * addr_stride
                    # base_stride with stride=0: all 32 lanes access the same page → 1 TLB lookup.
                    # PC  mask       dst_num dsts  opcode  src_num srcs mem_width mode base   stride imm
                    f.write(f"{pc:04x} ffffffff 1 R0 LDG.E 1 R1 4 1 0x{addr:x} 0 0\n")
                    pc += 0x10
                f.write(f"{pc:04x} ffffffff 0 EXIT 0 0 0\n")
                f.write("\n")
            f.write("#END_TB\n\n")

    return kernels_list, kernel_file


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",
                    default="/workspaces/accel-sim-tlb/traces/synth_tlb_orphan/traces")
    ap.add_argument("--clusters", type=int, default=2,
                    help="number of thread blocks (= SMs in use)")
    ap.add_argument("--warps-per-tb", type=int, default=1)
    ap.add_argument("--loads-per-warp", type=int, default=1)
    ap.add_argument("--pool-size", type=int, default=2,
                    help="VPN pool depth; 2 is enough for the 1-way L2 TLB test config")
    args = ap.parse_args()

    kl, kf = gen(args.out,
                 n_clusters=args.clusters,
                 warps_per_tb=args.warps_per_tb,
                 loads_per_warp=args.loads_per_warp,
                 pool_size=args.pool_size)
    print(f"wrote {kl}")
    print(f"wrote {kf}")
