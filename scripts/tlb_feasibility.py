#!/usr/bin/env python3
"""Feasibility studies for beating LATPC.

(a) LATPC coverage: classify each global-memory warp instruction's page
    accesses as lane-affine in page space (coverable by LATPC's
    <VPN,Stride,Index> regularity detector) vs non-affine (uncoverable).
    Also tag indirect loads (address register produced by a prior load).

(b) CTA footprint predictability: per-CTA 4KB page sets; predict CTA n's
    pages from CTA n-1's pages shifted by the per-segment inter-CTA delta
    learned from CTAs (n-2, n-1). Report coverage.
"""
import lzma, sys, os, json
from collections import defaultdict

PAGE = 12  # 4KB
GLOBAL_OPS = ("LDG", "STG", "ATOM", "RED", "LDGSTS")

def parse_kernel(path, max_lines=3_000_000):
    """Yield (cta_id, opcode, src_regs, dest_regs, pages_in_lane_order)."""
    op = lzma.open(path, "rt", errors="ignore") if path.endswith(".xz") else open(path, errors="ignore")
    cta = None
    n = 0
    with op as f:
        for line in f:
            n += 1
            if n > max_lines:
                break
            line = line.strip()
            if not line:
                continue
            if line.startswith("thread block"):
                cta = line.split("=")[1].strip()
                continue
            if line[0] == '#' or line[0] == '-' or line.startswith(("warp", "insts")):
                continue
            toks = line.split()
            if len(toks) < 5:
                continue
            try:
                mask = int(toks[1], 16)
            except ValueError:
                continue
            i = 2
            ndest = int(toks[i]); i += 1
            dests = toks[i:i+ndest]; i += ndest
            opcode = toks[i]; i += 1
            nsrc = int(toks[i]); i += 1
            srcs = toks[i:i+nsrc]; i += nsrc
            if i >= len(toks):
                continue
            width = int(toks[i]); i += 1
            if width == 0:
                yield (cta, opcode, srcs, dests, None)
                continue
            nact = bin(mask).count("1")
            fmt = int(toks[i]); i += 1
            addrs = []
            try:
                if fmt == 0:  # list of addresses for active threads
                    for k in range(nact):
                        addrs.append(int(toks[i+k], 16))
                elif fmt == 1:  # base + stride
                    base = int(toks[i], 16); stride = int(toks[i+1])
                    addrs = [base + k*stride for k in range(nact)]
                elif fmt == 2:  # base + per-thread deltas
                    base = int(toks[i], 16); addrs = [base]
                    for k in range(nact-1):
                        base += int(toks[i+1+k])
                        addrs.append(base)
            except (ValueError, IndexError):
                continue
            yield (cta, opcode, srcs, dests, [a >> PAGE for a in addrs])

def affine(pages):
    """Pages form an arithmetic progression in lane order (incl. constant)."""
    if len(pages) <= 2:
        return True
    d = pages[1] - pages[0]
    return all(pages[k+1] - pages[k] == d for k in range(len(pages)-1))

def analyze(workdir, kernels, label, max_kernels=6, max_lines=3_000_000):
    stats = dict(label=label, insts=0, affine_insts=0, indirect_insts=0,
                 pages_touched=0, affine_pages=0, indirect_pages=0,
                 nonaffine_unique=set(), unique=set())
    cta_pages = defaultdict(set)
    last_writer = {}
    for kf in kernels[:max_kernels]:
        path = os.path.join(workdir, kf)
        if not os.path.exists(path) and os.path.exists(path + ".xz"):
            path += ".xz"
        if not os.path.exists(path):
            continue
        last_writer.clear()
        for cta, opcode, srcs, dests, pages in parse_kernel(path, max_lines):
            base_op = opcode.split(".")[0]
            if pages is None:
                for d in dests:
                    last_writer[d] = base_op
                continue
            if not any(base_op.startswith(g) for g in GLOBAL_OPS):
                for d in dests:
                    last_writer[d] = base_op
                continue
            stats["insts"] += 1
            upages = set(pages)
            stats["pages_touched"] += len(upages)
            stats["unique"] |= upages
            cta_pages[(kf, cta)] |= upages
            is_aff = affine(pages)
            is_ind = any(last_writer.get(s, "").startswith("LDG") for s in srcs)
            if is_aff:
                stats["affine_insts"] += 1
                stats["affine_pages"] += len(upages)
            else:
                stats["nonaffine_unique"] |= upages
            if is_ind:
                stats["indirect_insts"] += 1
                stats["indirect_pages"] += len(upages)
            for d in dests:
                last_writer[d] = base_op
    # (b) CTA predictability: group CTAs per kernel in encounter order
    bykernel = defaultdict(list)
    for (kf, cta), pgs in cta_pages.items():
        bykernel[kf].append((cta, pgs))
    cov_list = []
    for kf, lst in bykernel.items():
        for n in range(2, len(lst)):
            prev2, prev1, cur = lst[n-2][1], lst[n-1][1], lst[n][1]
            if not cur or not prev1 or not prev2:
                continue
            delta = min(prev1) - min(prev2)
            pred = {p + delta for p in prev1}
            cov_list.append(len(pred & cur) / len(cur))
    stats["cta_pred_coverage"] = sum(cov_list)/len(cov_list) if cov_list else None
    stats["cta_samples"] = len(cov_list)
    stats["nonaffine_unique"] = len(stats["nonaffine_unique"])
    stats["unique"] = len(stats["unique"])
    return stats

def main():
    root = sys.argv[1]
    jobs = {
        "mvt":        "polybench-mvt_N2048/NO_ARGS/traces",
        "gesummv":    "gesummv/traces/traces",
        "nw":         "nw-rodinia-3.1/2048_10/traces",
        "backprop":   "backprop-rodinia-3.1/65536/traces",
        "kmeans":     "kmeans-rodinia-3.1/_o__i___data_28k_4x_features_txt/traces",
        "tpacf":      "tpacf/traces",
        "gramschmidt":"gramschmidt/gramschmidt/traces",
        "hybridsort": "hybridsort-rodinia-3.1/r/traces",
        "fdtd2d":     "polybench-fdtd2d_NX2048_NY2048_T25/NO_ARGS/traces",
    }
    out = []
    for label, rel in jobs.items():
        d = os.path.join(root, rel)
        kl = os.path.join(d, "kernelslist.g")
        if not os.path.exists(kl):
            # find traces dir
            print(f"[skip] {label}: no kernelslist at {kl}", flush=True)
            continue
        kernels = [l.strip() for l in open(kl) if l.strip() and not l.startswith("Memcpy")]
        print(f"[run] {label}: {len(kernels)} kernels", flush=True)
        s = analyze(d, kernels, label)
        ai = s["affine_insts"]; ti = s["insts"]
        print(json.dumps({k: v for k, v in s.items()}, default=str), flush=True)
        if ti:
            print(f"  -> {label}: mem-warp-insts={ti}  LATPC-coverable={ai/ti*100:.1f}%  "
                  f"indirect={s['indirect_insts']/ti*100:.1f}%  "
                  f"nonaffine-unique-pages={s['nonaffine_unique']}/{s['unique']}  "
                  f"CTA-pred-coverage={s['cta_pred_coverage'] if s['cta_pred_coverage'] is None else round(s['cta_pred_coverage'],3)} "
                  f"(n={s['cta_samples']})", flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
