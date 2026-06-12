#!/usr/bin/env python3
"""Join simulator per-PC L2 TLB miss histogram with trace-level PC classification.

Usage: python3 join_misspc.py <sim_log> <pc_classes.json>
  sim_log: log containing L2_TLB_MissPC lines (uses the LAST kernel's block,
           which is cumulative)
  pc_classes.json: output of pc_classify.py

Reports the miss-weighted LATPC-uncoverable fraction (misses from PCs whose
lane-page pattern is non-affine) and the indirect-load fraction.
"""
import sys, json, re

log, cls = sys.argv[1], sys.argv[2]
classes = json.load(open(cls))

# take the last L2_TLB_MissPC block in the log
blocks, cur = [], []
for line in open(log, errors="ignore"):
    if line.startswith("L2_TLB_MissPC_Total"):
        cur = []
    m = re.match(r"L2_TLB_MissPC: (0x[0-9a-f]+) (\d+)", line)
    if m:
        cur.append((m.group(1), int(m.group(2))))
        blocks.append(cur)
if not blocks:
    sys.exit("no L2_TLB_MissPC lines found (run still in progress?)")
hist = blocks[-1]

tot = sum(c for _, c in hist)
unc = ind = unattr = 0
print(f"{'PC':>8} {'misses':>12} {'share':>7} {'affine':>7} {'indirect':>9}")
for pc, c in hist:
    info = classes.get(pc)
    if info is None:
        unattr += c
        print(f"{pc:>8} {c:>12} {c/tot*100:>6.1f}% {'?':>7} {'?':>9}")
        continue
    if info["affine"] < 0.5:
        unc += c
    if info["indirect"] >= 0.5:
        ind += c
    print(f"{pc:>8} {c:>12} {c/tot*100:>6.1f}% {info['affine']:>7} {info['indirect']:>9}")
print(f"\nTotal attributed misses: {tot - unattr}/{tot}")
print(f"Miss-weighted LATPC-UNCOVERABLE (non-affine) fraction: {unc/tot*100:.1f}%")
print(f"Miss-weighted INDIRECT-load fraction:                  {ind/tot*100:.1f}%")
