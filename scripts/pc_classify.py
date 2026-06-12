#!/usr/bin/env python3
"""Per-PC classification of global memory instructions in accel-sim traces.

For each global-mem PC: counts, affine fraction (lane-page arithmetic
progression), indirect fraction (addr src reg last written by an LDG,
tracked through one level of integer address arithmetic).
Output: PC -> {n, affine_frac, indirect_frac} as JSON.
"""
import lzma, sys, os, json
from collections import defaultdict

PAGE = 12
GLOBAL_OPS = ("LDG", "STG", "ATOM", "RED", "LDGSTS")
ADDR_ARITH = ("IMAD", "IADD", "ISETP", "LEA", "SHF", "MOV", "UMOV")

def affine(pages):
    if len(pages) <= 2:
        return True
    d = pages[1] - pages[0]
    return all(pages[k+1] - pages[k] == d for k in range(len(pages)-1))

def main():
    tdir = sys.argv[1]
    kl = os.path.join(tdir, "kernelslist.g")
    kernels = [l.strip() for l in open(kl) if l.strip() and not l.startswith("Memcpy")]
    pcs = defaultdict(lambda: [0, 0, 0])  # n, affine, indirect
    for kf in kernels[:6]:
        path = os.path.join(tdir, kf)
        if not os.path.exists(path) and os.path.exists(path + ".xz"):
            path += ".xz"
        op = lzma.open(path, "rt", errors="ignore") if path.endswith(".xz") else open(path, errors="ignore")
        # taint[reg] = True if value derives from a prior LDG result (1-level arith)
        taint = {}
        n = 0
        with op as f:
            for line in f:
                n += 1
                if n > 6_000_000:
                    break
                line = line.strip()
                if not line or line[0] in "#-" or line.startswith(("thread block", "warp", "insts")):
                    if line.startswith("warp"):
                        taint.clear()
                    continue
                toks = line.split()
                if len(toks) < 5:
                    continue
                try:
                    mask = int(toks[1], 16)
                except ValueError:
                    continue
                pc = int(toks[0], 16)
                i = 2
                ndest = int(toks[i]); i += 1
                dests = toks[i:i+ndest]; i += ndest
                opcode = toks[i]; i += 1
                base_op = opcode.split(".")[0]
                nsrc = int(toks[i]); i += 1
                srcs = toks[i:i+nsrc]; i += nsrc
                if i >= len(toks):
                    continue
                width = int(toks[i]); i += 1
                if width == 0:
                    # propagate taint through address arithmetic (1 hop)
                    t = any(taint.get(s, False) for s in srcs) and base_op.startswith(ADDR_ARITH)
                    for d in dests:
                        taint[d] = t
                    continue
                is_glob = any(base_op.startswith(g) for g in GLOBAL_OPS)
                nact = bin(mask).count("1")
                fmt = int(toks[i]); i += 1
                pages = None
                try:
                    if fmt == 0:
                        pages = [int(toks[i+k], 16) >> PAGE for k in range(nact)]
                    elif fmt == 1:
                        b = int(toks[i], 16); s = int(toks[i+1])
                        pages = [(b + k*s) >> PAGE for k in range(nact)]
                    elif fmt == 2:
                        b = int(toks[i], 16); pages = [b >> PAGE]
                        for k in range(nact-1):
                            b += int(toks[i+1+k])
                            pages.append(b >> PAGE)
                except (ValueError, IndexError):
                    pass
                if is_glob and pages:
                    e = pcs[pc]
                    e[0] += 1
                    if affine(pages):
                        e[1] += 1
                    if any(taint.get(s, False) for s in srcs):
                        e[2] += 1
                # loads taint their dests directly
                for d in dests:
                    taint[d] = base_op.startswith("LDG")
    out = {hex(pc): {"n": v[0], "affine": round(v[1]/v[0], 3), "indirect": round(v[2]/v[0], 3)}
           for pc, v in sorted(pcs.items()) if v[0] > 0}
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
