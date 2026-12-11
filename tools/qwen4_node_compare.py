#!/usr/bin/env python3
"""Compare two Qwen4 node dumps (manifest.json + NNNN.bin) node by node in manifest order.

usage: qwen4_node_compare.py DIR_A DIR_B [--all] [--examples N]
Prints nodes present in only one dump, shape/kind mismatches, the first differing node and every later one
(--all) or the next ten. bf16 differences are in bf16 ulps (difference of the sign-magnitude ordered 16-bit
patterns), f32 differences in f32 ulps (ordered 32-bit patterns), i32 as integers.
"""
import json, os, struct, sys
from array import array

def load(d):
    m = json.load(open(os.path.join(d, "manifest.json")))
    return m

def values(d, e):
    raw = open(os.path.join(d, e["file"]), "rb").read()
    code = {"bf16": "H", "f32": "I", "i32": "i"}[e["kind"]]
    a = array(code)
    a.frombytes(raw)
    return a, raw

def ordered(v, bits):
    sign = 1 << (bits - 1)
    return -(v & (sign - 1)) if v & sign else v

def as_float(v, kind):
    if kind == "bf16":
        return struct.unpack("<f", struct.pack("<I", v << 16))[0]
    if kind == "f32":
        return struct.unpack("<f", struct.pack("<I", v))[0]
    return v

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show_all = "--all" in sys.argv
    examples = 6
    if "--examples" in sys.argv:
        examples = int(sys.argv[sys.argv.index("--examples") + 1])
        args.remove(str(examples))
    da, db = args
    ma, mb = load(da), load(db)
    print(f"A={da} nodes={len(ma)}\nB={db} nodes={len(mb)}")
    ka = [(e["name"], e["first"]) for e in ma]
    kb = [(e["name"], e["first"]) for e in mb]
    same_order = ka == kb
    print("manifest names/order identical:", same_order)
    sa, sb = set(ka), set(kb)
    for k in ka:
        if k not in sb: print("ONLY_A", k)
    for k in kb:
        if k not in sa: print("ONLY_B", k)
    if len(sa) != len(ka) or len(sb) != len(kb):
        print("note: duplicate (name, first) keys; pairing by occurrence order")
    # pair by occurrence
    from collections import defaultdict
    occ = defaultdict(list)
    for i, k in enumerate(kb): occ[k].append(i)
    used = defaultdict(int)
    differing = []
    identical = 0
    for i, e in enumerate(ma):
        k = ka[i]
        if used[k] >= len(occ[k]): continue
        j = occ[k][used[k]]; used[k] += 1
        f = mb[j]
        if (e["rows"], e["width"], e["kind"]) != (f["rows"], f["width"], f["kind"]):
            print(f"SHAPE {i:4d} {e['name']} A={e['rows']}x{e['width']} {e['kind']} B={f['rows']}x{f['width']} {f['kind']}")
            continue
        va, ra = values(da, e)
        vb, rb = values(db, f)
        if len(va) != e["rows"] * e["width"] or len(vb) != len(va):
            print(f"SIZE {i:4d} {e['name']} A={len(va)} B={len(vb)} want={e['rows']*e['width']}")
            continue
        if ra == rb:
            identical += 1
            continue
        bits = 16 if e["kind"] == "bf16" else 32
        idx = [n for n in range(len(va)) if va[n] != vb[n]]
        if e["kind"] == "i32":
            ulps = [abs(va[n] - vb[n]) for n in idx]
        else:
            ulps = [abs(ordered(va[n], bits) - ordered(vb[n], bits)) for n in idx]
        worst = max(range(len(idx)), key=lambda t: ulps[t])
        differing.append((i, j, e, idx, ulps, worst, va, vb))
    print(f"compared pairs: identical={identical} differing={len(differing)}")
    if not differing:
        print("NO DIFFERENCE in any paired node")
        return
    shown = differing if show_all else differing[:11]
    for n, (i, j, e, idx, ulps, worst, va, vb) in enumerate(shown):
        tag = "FIRST" if n == 0 else "NEXT "
        hist = {}
        for u in ulps: hist[u] = hist.get(u, 0) + 1
        top = sorted(hist.items())[:6]
        print(f"{tag} #{i:04d} {e['name']} [{e['rows']}x{e['width']} {e['kind']}] differing={len(idx)}/{len(va)} max_ulp={ulps[worst]} ulp_hist={top}")
        if n == 0 or show_all:
            for t in idx[:examples] + ([idx[worst]] if idx[worst] not in idx[:examples] else []):
                print(f"        idx={t} A=0x{va[t]:0{bits//4}x} ({as_float(va[t], e['kind'])!r}) B=0x{vb[t]:0{bits//4}x} ({as_float(vb[t], e['kind'])!r})")
    if not show_all and len(differing) > len(shown):
        print(f"... {len(differing) - len(shown)} more differing nodes; last: #{differing[-1][0]:04d} {differing[-1][2]['name']}")

main()
