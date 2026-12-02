#!/usr/bin/env python3
"""Zero-tolerance checks of the one-token-a-round trace. usage: check.py SIM_SERVER_LOG FORCE15_SERVER_LOG W1,W2,..."""
import sys

def requests(path):
    """LONENODES rounds of each request (a request restarts at rounds=1)."""
    reqs = []
    for line in open(path, errors="ignore"):
        if not line.startswith("LONENODES "):
            continue
        f = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            f[k] = v
        r = {"rounds": int(f["rounds"]), "cold": int(f["cold"]), "n": int(f["n"]),
             "path": [int(x) for x in f["path"].strip(",").split(",") if x],
             "par": [int(x) for x in f["par"].strip(",").split(",") if x],
             "own": [float(x) for x in f["own"].strip(",").split(",") if x],
             "ids": [int(x) for x in f.get("ids", "").strip(",").split(",") if x],
             "tok": [int(x) for x in f.get("tok", "").strip(",").split(",") if x]}
        if r["rounds"] == 1:
            reqs.append([])
        reqs[-1].append(r)
    return reqs

sim = requests(sys.argv[1])
s = sim[-1]
answer = [t for r in s for t in r["tok"]]
pos = 0
at = {}  # answer position -> sim round
for r in s:
    at[pos] = r
    pos += len(r["tok"])
print(f"sim: {len(sim)} requests, last {len(s)} rounds, {len(answer)} tokens, "
      f"rounds advancing >1: {sum(len(r['tok']) > 1 for r in s)}, cold rounds: {sum(r['cold'] > 0 for r in s)}")
print("identical across requests:", all([t for r in q for t in r["tok"]] == answer for q in sim))

# check 1: the forced-15 trees at their round starts equal the sim trees there (parents exact, own to 4 decimals)
f15 = requests(sys.argv[2])[-1]
pos, same, diff, miss = 0, 0, [], 0
for r in f15:
    m = at.get(pos)
    if m is None:
        miss += 1
    elif m["par"][:len(r["par"])] == r["par"] and m["own"][:len(r["own"])] == r["own"]:
        same += 1
    else:
        diff.append(pos)
    pos += len(r["path"])
print(f"check 1: forced-15 rounds {len(f15)}, shared positions identical {same}, different {len(diff)} {diff[:10]}, "
      f"not in sim {miss}")

# check 2: a fixed width w simulated over the sim trees
def lands(r, w, p):
    """Rows a width-w prefix of the tree at p accepts: walk down while a child's id is the answer's next token."""
    node, k = -1, 0
    while p + k < len(answer):
        nxt = [i for i in range(min(w, len(r["ids"]))) if r["par"][i] == node and r["ids"][i] == answer[p + k]]
        if not nxt:
            break
        node, k = nxt[0], k + 1
    return k

for w in [int(x) for x in sys.argv[3].split(",")]:
    p, n = 0, 0
    while p < len(answer):
        k = lands(at[p], w, p) if p in at else None
        if k is None:
            print(f"  w={w}: position {p} has no sim tree"); break
        p += k + 1; n += 1
    print(f"check 2: fixed {w}: {n} rounds")
