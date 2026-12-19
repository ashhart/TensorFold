#!/usr/bin/env python3
"""Build a TFEMAP01 binary expert keep map from tf-mistral5 profile-routes JSON.

Uses global normalized-saliency ranking across all target MoE layers so high-entropy
layers automatically receive more experts and low-entropy layers fewer, maximizing
minimum-layer and mean route mass retained for an exact total expert budget!
"""
import argparse, json, struct
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--keep", type=int, required=True, help="Target mean kept experts per target MoE layer (10..512)")
    ap.add_argument("--min-keep", type=int, default=64, help="Minimum experts kept in any single layer")
    ap.add_argument("--edge-min", type=int, default=None, help="Minimum experts kept in first 2 & last 2 edge layers")
    ap.add_argument("--mtp-keep", type=int, default=None, help="Kept experts for MTP layer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.loads(Path(args.stats).read_text())
    layers = d["layers"]
    target_layers = [l for l in layers if l["sublayer"] >= 0]
    mtp_layers = [l for l in layers if l["sublayer"] < 0]
    n_tgt = len(target_layers)

    # Normalize each layer's saliency to sum to 1.0 (equal importance per layer)
    # Give edge layers (first 2 and last 2) a 1.35x importance boost!
    norm_sals = []
    for idx, l in enumerate(target_layers):
        sal = l["saliency"]
        tot = sum(sal) + 1e-12
        boost = 1.35 if (idx < 2 or idx >= n_tgt - 2) else 1.0
        norm_sals.append([(sal[e] / tot) * boost for e in range(len(sal))])

    # Start by keeping min_keep (or edge_min on edges) per layer, then greedily add highest normalized saliency!
    kept_sets = []
    pool = []
    total_budget = args.keep * n_tgt
    used = 0
    for idx, l in enumerate(target_layers):
        is_edge = (idx < 2 or idx >= n_tgt - 2)
        floor_k = args.edge_min if (is_edge and args.edge_min is not None) else args.min_keep
        floor_k = min(512, max(10, floor_k))
        ranked = sorted(range(512), key=lambda e: (-norm_sals[idx][e], e))
        kept_sets.append(set(ranked[:floor_k]))
        used += floor_k
        for e in ranked[floor_k:]:
            pool.append((norm_sals[idx][e], idx, e))

    pool.sort(key=lambda t: (-t[0], t[1], t[2]))
    rem = max(0, total_budget - used)
    for _, idx, e in pool[:rem]:
        kept_sets[idx].add(e)

    entries = []
    masses = []
    ks = []
    for idx, l in enumerate(target_layers):
        kept = sorted(kept_sets[idx])
        ks.append(len(kept))
        sal = l["saliency"]
        tot = sum(sal) + 1e-12
        mass = sum(sal[e] for e in kept) / tot * 100.0
        masses.append(mass)
        entries.append((l["sublayer"], kept))

    mtp_k = min(512, args.mtp_keep if args.mtp_keep is not None else args.keep)
    for l in mtp_layers:
        sal = l["saliency"]
        if sum(sal) <= 0:
            kept = list(range(mtp_k))
        else:
            ranked = sorted(range(512), key=lambda e: (-sal[e], e))
            kept = sorted(ranked[:mtp_k])
        entries.append((l["sublayer"], kept))

    buf = bytearray(b"TFEMAP01")
    buf += struct.pack("<I", len(entries))
    for sub, kept in entries:
        buf += struct.pack("<iI", sub, len(kept))
        for e in kept:
            buf += struct.pack("<H", e)

    Path(args.out).write_bytes(buf)
    print(f"Wrote {args.out}: mean_K={sum(ks)/len(ks):.1f} (min={min(ks)}, max={max(ks)}), mtp={mtp_k} | mass: mean={sum(masses)/len(masses):.2f}% min={min(masses):.2f}% max={max(masses):.2f}%")

if __name__ == "__main__":
    main()
