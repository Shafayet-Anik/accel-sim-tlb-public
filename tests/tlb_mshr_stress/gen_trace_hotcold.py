#!/usr/bin/env python3
"""
Hot/cold trace for O3 (dead-entry eviction protection) validation.

L2 TLB geometry: 64 sets × 16 ways = 1024 entries.

Five-kernel structure:
  K1 (hot):     16 blocks × 32 = 512 VPNs   → fill 8 ways per set
  K2 (cold1):  256 blocks × 32 = 8192 VPNs  → flood TLB, evict all hot;
                only last 512 cold1 VPNs survive (8 per set)
  K3 (replay):  16 blocks × 32 = 512 VPNs   → 512 dead-entry misses;
                O3 marks re-installs as protected (F only)
  K4 (cold2):   32 blocks × 32 = 1024 VPNs  → FRESH addresses (no prior eviction
                record) — never been in the TLB, so no dead-entry miss fires and
                no protection is granted to these entries.
                  E (no O3): plain LRU evicts hot (older) → K5 sees 512 misses
                  F (O3):    protected hot beats fresh cold2 → cold2 evicts cold2
                             → hot entries survive → K5 sees 0 misses
  K5 (replay):  16 blocks × 32 = 512 VPNs   → KEY metric

Address layout (no overlaps):
  BASE_HOT   → 512 hot VPNs
  BASE_COLD1 → 8192 cold1 VPNs  (recycled from K2; has eviction history)
  BASE_COLD2 → 1024 cold2 VPNs  (fresh; NEVER accessed before K4)
"""

import os

PAGE_SIZE  = 4096
STRIDE     = PAGE_SIZE + 32   # 4128: unique VPN and distinct bank per thread
WARP_WIDTH = 32

HOT_BLOCKS   = 16   # 512 hot VPNs — 8 per set in 64-set TLB
COLD1_BLOCKS = 32   # 1024 cold1 VPNs — exactly fills TLB, evicts all hot
COLD2_BLOCKS = 32   # 1024 fresh cold2 VPNs — exactly fills TLB once

BASE_HOT   = 0x7F0001000000
_hot_range   = HOT_BLOCKS   * WARP_WIDTH * STRIDE
_cold1_range = COLD1_BLOCKS * WARP_WIDTH * STRIDE
BASE_COLD1 = BASE_HOT   + ((_hot_range   + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
BASE_COLD2 = BASE_COLD1 + ((_cold1_range + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE


def fmt_hex(v):
    return f"0x{v:x}"


def write_kernel(f, kernel_id, num_blocks, base_addr):
    f.write(f"-kernel name = tlb_hotcold_k{kernel_id}\n")
    f.write(f"-kernel id = {kernel_id}\n")
    f.write(f"-grid dim = ({num_blocks},1,1)\n")
    f.write(f"-block dim = ({WARP_WIDTH},1,1)\n")
    f.write("-shmem = 0\n")
    f.write("-nregs = 4\n")
    f.write("-binary version = 86\n")
    f.write("-cuda stream id = 0\n")
    f.write("-shmem base_addr = 0x00007f0002000000\n")
    f.write("-local mem base_addr = 0x00007f0003000000\n")
    f.write("-nvbit version = 1.7.6\n")
    f.write("-accelsim tracer version = 5\n")
    f.write("-enable lineinfo = 0\n")
    f.write("\n")
    f.write("#traces format = [line_num] PC mask dest_num [reg_dests] opcode "
            "src_num [reg_srcs] mem_width [adrrescompress?] [mem_addresses] immediate\n")
    f.write("\n")

    for b in range(num_blocks):
        warp_base = base_addr + b * WARP_WIDTH * STRIDE
        f.write("#BEGIN_TB\n")
        f.write(f"thread block = {b},0,0\n\n")
        f.write("warp = 0\n")
        f.write("insts = 2\n")
        f.write(f"0000 ffffffff 1 R0 LDG.E 1 R1 4 1 {fmt_hex(warp_base)} {STRIDE} 0\n")
        f.write("0010 ffffffff 0 EXIT 0 0 0\n")
        f.write("#END_TB\n\n")


def write_traces(out_dir):
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "kernel-1-hot.traceg"), "w") as f:
        write_kernel(f, 1, HOT_BLOCKS, BASE_HOT)
    print(f"kernel-1-hot.traceg:    {HOT_BLOCKS*WARP_WIDTH:5d} hot VPNs  installed")

    with open(os.path.join(out_dir, "kernel-2-cold1.traceg"), "w") as f:
        write_kernel(f, 2, COLD1_BLOCKS, BASE_COLD1)
    print(f"kernel-2-cold1.traceg:  {COLD1_BLOCKS*WARP_WIDTH:5d} cold1 VPNs flood TLB → evict hot")

    with open(os.path.join(out_dir, "kernel-3-replay1.traceg"), "w") as f:
        write_kernel(f, 3, HOT_BLOCKS, BASE_HOT)
    print(f"kernel-3-replay1.traceg:{HOT_BLOCKS*WARP_WIDTH:5d} hot VPNs  → dead-entry misses + O3 protection")

    # K4: FRESH cold2 addresses — no eviction record, no dead-entry miss, no protection.
    # E: hot entries (older LRU) get evicted after cold1 survivors are gone.
    # F: cold2 (unprotected) chosen over hot (protected) → hot survives.
    with open(os.path.join(out_dir, "kernel-4-cold2.traceg"), "w") as f:
        write_kernel(f, 4, COLD2_BLOCKS, BASE_COLD2)
    print(f"kernel-4-cold2.traceg:  {COLD2_BLOCKS*WARP_WIDTH:5d} fresh cold2 VPNs  test O3 protection")

    with open(os.path.join(out_dir, "kernel-5-replay2.traceg"), "w") as f:
        write_kernel(f, 5, HOT_BLOCKS, BASE_HOT)
    print(f"kernel-5-replay2.traceg:{HOT_BLOCKS*WARP_WIDTH:5d} hot VPNs  → KEY: 512 misses (E) vs 0 (F)?")

    _cold2_range = COLD2_BLOCKS * WARP_WIDTH * STRIDE
    total_bytes = ((_hot_range + _cold1_range + _hot_range + _cold2_range + _hot_range
                    + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    kernelslist = os.path.join(out_dir, "kernelslist_hotcold.g")
    with open(kernelslist, "w") as f:
        f.write(f"MemcpyHtoD,{fmt_hex(BASE_HOT)},{total_bytes}\n")
        f.write("kernel-1-hot.traceg\n")
        f.write("kernel-2-cold1.traceg\n")
        f.write("kernel-3-replay1.traceg\n")
        f.write("kernel-4-cold2.traceg\n")
        f.write("kernel-5-replay2.traceg\n")
    print(f"kernelslist_hotcold.g: MemcpyHtoD {total_bytes/1024/1024:.1f} MB  (5 kernels)")


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "traces")
    write_traces(out_dir)
    print("Done.")
