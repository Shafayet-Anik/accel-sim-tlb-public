#!/usr/bin/env python3
"""
Generate a synthetic Accel-Sim trace for TLB MSHR stress testing.

Design goals:
  - 1024 blocks of 32 threads = 1024 warps
  - Each warp's 32 threads access 32 consecutive, distinct pages
  - With 46 SMs and ~22 warps/SM, guaranteed to overflow a 16-entry L1 MSHR

Addressing:
  stride = PAGE_SIZE + 4 = 4100 bytes

  WHY 4100 instead of 4096:
    With stride=4096, all 32 threads in a warp access byte offset 0 of their
    respective pages. GPGPU-Sim routes requests to L1D bank via (addr>>2)%4,
    so all 32 threads land in bank 0. Bank queues serialize TLB lookups,
    meaning only one VPN is in flight per SM at a time — the MSHR can never
    fill up. With stride=4100=4096+4, consecutive threads get byte offsets
    0, 4, 8, ..., 124, hitting banks 0, 1, 2, 3, 0, 1, ... This spreads
    threads across all 4 L1D banks, enabling 4 concurrent TLB accesses per
    cycle that hit different VPNs — which is what MSHR saturation needs.

  Thread t in warp b: address = BASE + b * 32 * STRIDE + t * STRIDE
  All 32 threads of one warp land in 32 different 4KB pages (different VPNs)
  AND 32 different byte offsets (4 banks × 8 threads).

Total data footprint: 32768 threads * 4100 ≈ 128 MB
  >> L2 TLB capacity (1024 entries * 4 KB = 4 MB) by 32×
"""

import os

NUM_BLOCKS    = 1024
THREADS_BLOCK = 32          # 1 warp per block — simplest structure
BASE_ADDR     = 0x7F0001000000
PAGE_SIZE     = 4096
STRIDE        = PAGE_SIZE + 32  # 4128: different page AND different bank per thread
# Bank = (addr >> 5) & 3 (byte_interleaving=32, l1_banks=4).
# With stride=4128=4096+32: thread t has offset t*32 at byte level → bank t%4.
# Thread 0→bank0, 1→bank1, 2→bank2, 3→bank3, 4→bank0, ...
# This spreads warp threads across all 4 L1D banks so 4 concurrent TLB lookups
# can happen each cycle instead of all piling into bank 0.
WARP_WIDTH    = 32          # threads per warp

def fmt_hex(v):
    return f"0x{v:x}"

def write_kernelslist(out_dir):
    # Cover the full address range used by the last thread of the last warp:
    # last offset = (NUM_BLOCKS*WARP_WIDTH - 1) * STRIDE + 4  (4 bytes for float)
    max_offset = (NUM_BLOCKS * WARP_WIDTH - 1) * STRIDE + 4
    # Round up to next 4 KB page boundary
    total_bytes = ((max_offset + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    path = os.path.join(out_dir, "kernelslist.g")
    with open(path, "w") as f:
        f.write(f"MemcpyHtoD,{fmt_hex(BASE_ADDR)},{total_bytes}\n")
        f.write("kernel-1-synth.traceg\n")
    print(f"Wrote {path}  (MemcpyHtoD {total_bytes/1024/1024:.1f} MB, STRIDE={STRIDE})")

def write_trace(out_dir):
    path = os.path.join(out_dir, "kernel-1-synth.traceg")
    with open(path, "w") as f:
        # --- Kernel header ---
        f.write("-kernel name = tlb_mshr_stress\n")
        f.write("-kernel id = 1\n")
        f.write(f"-grid dim = ({NUM_BLOCKS},1,1)\n")
        f.write(f"-block dim = ({THREADS_BLOCK},1,1)\n")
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

        # --- One TB per block ---
        for b in range(NUM_BLOCKS):
            warp_base = BASE_ADDR + b * WARP_WIDTH * STRIDE

            f.write("#BEGIN_TB\n")
            f.write(f"thread block = {b},0,0\n\n")
            f.write("warp = 0\n")
            f.write("insts = 2\n")

            # LDG.E: base_stride mode (1), stride = STRIDE bytes
            # stride=4100 ensures each thread lands in a different 4KB page (unique VPN)
            # AND a different 4-byte bank slot (bank = (offset>>2) % 4_banks).
            # Format: PC mask dst_n [dsts] opcode src_n [srcs] mem_width addr_mode base stride imm
            f.write(f"0000 ffffffff 1 R0 LDG.E 1 R1 4 1 {fmt_hex(warp_base)} {STRIDE} 0\n")
            f.write("0010 ffffffff 0 EXIT 0 0 0\n")

            f.write("#END_TB\n\n")

    print(f"Wrote {path}  ({NUM_BLOCKS} blocks × {THREADS_BLOCK} threads)")

if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "traces")
    os.makedirs(out_dir, exist_ok=True)
    write_kernelslist(out_dir)
    write_trace(out_dir)
    print("Done.")
