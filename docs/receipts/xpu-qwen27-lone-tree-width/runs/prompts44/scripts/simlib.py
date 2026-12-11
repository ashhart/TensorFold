"""Exact offline simulation of lone tree widths over one-token-a-round traces."""
import json, math

def parse_kv(line):
    f = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        f[k] = v
    return f

def ints(v): return [int(x) for x in v.strip(",").split(",") if x]
def floats(v): return [float(x) for x in v.strip(",").split(",") if x]

def server_requests(path):
    """Per request (rounds restart at 1): rounds with tree, chances, prices, pick and timing."""
    reqs = []
    cur_price[0] = None
    for line in open(path, errors="ignore"):
        if line.startswith("LONEPRICE "):
            f = parse_kv(line)
            price = {}  # w{i}:e={e},ms={ms}: i drafts, their expected tokens and the price of i + 1 rows (-1: none)
            for tok in line.split()[3:]:
                w, rest = tok.split(":", 1)
                e = float(rest.split(",")[0][2:]); ms = float(rest.split(",")[1][3:])
                price[int(w[1:])] = (e, ms)
            cur_price[0] = (int(f["rounds"]), int(f["pick"]), price)
        elif line.startswith("LONENODES "):
            f = parse_kv(line)
            r = {"rounds": int(f["rounds"]), "cold": int(f["cold"]), "n": int(f["n"]), "path": ints(f["path"]),
                 "par": ints(f["par"]), "own": floats(f["own"]), "ch": floats(f["ch"]),
                 "ids": ints(f.get("ids", "")), "tok": ints(f.get("tok", ""))}
            if r["rounds"] == 1:
                reqs.append([])
            p = cur_price[0]
            r["price"] = p[2] if p and p[0] == r["rounds"] - 1 else None
            r["pick"] = p[1] if p and p[0] == r["rounds"] - 1 else None
            cur_price[0] = None
            reqs[-1].append(r)
        elif line.startswith("LONEROUND "):
            f = parse_kv(line)
            if reqs and reqs[-1] and reqs[-1][-1]["rounds"] == int(f["rounds"]):
                x = reqs[-1][-1]
                x.update(drafted=int(f["drafted"]), accepted=int(f["accepted"]), ms=float(f["ms"]),
                         trial=None if f["trial"] == "null" else int(f["trial"]), skip=f["skip"] == "true")
    return reqs
cur_price = [None]

def bench(path):
    return [json.loads(l) for l in open(path)]

class Landing:
    """core/lanes/draft_tree.zig Landing, greedy table."""
    def __init__(self): self.c = [[0.0, 0.0] for _ in range(16)]
    @staticmethod
    def bin(own): return min(15, int(max(0, math.floor(-own / 0.5))))
    def chance(self, own):
        x = self.c[self.bin(own)]
        return (x[1] + 2 * math.exp(own)) / (x[0] + 2)
    def chances(self, par, own):
        out = []
        for p, o in zip(par, own):
            out.append(self.chance(o) * (out[p] if p >= 0 else 1))
        return out
    def observe_tree(self, par, own, offered, kept):
        for i in range(min(offered, len(par))):
            prow = 0 if par[i] < 0 else par[i] + 1
            if prow in kept:
                x = self.c[self.bin(own[i])]
                x[0] += 1
                if i + 1 in kept: x[1] += 1

def walk(tree, w, answer, p):
    """Rows kept (row 0 the pending token) when the first w nodes of the tree at answer position p are verified."""
    node, k, kept = -1, 0, [0]
    while p + k < len(answer):
        nxt = [i for i in range(min(w, len(tree["ids"]))) if tree["par"][i] == node and tree["ids"][i] == answer[p + k]]
        if not nxt: break
        node, k = nxt[0], k + 1
        kept.append(node + 1)
    return kept

def answer_of(req): return [t for r in req for t in r["tok"]]

def trees_of(req):
    at, pos = {}, 0
    for r in req:
        at[pos] = r; pos += len(r["tok"])
    return at

def rollout(trees, answer, rule, landing, cost, rank_prices=None):
    """One request under `rule(ch, k, prices) -> width`; landing updated in place. Returns (rounds, ms, widths)."""
    p, k, ms, widths = 0, 0, 0.0, []
    while p < len(answer):
        t = trees[p]
        ch = landing.chances(t["par"], t["own"])
        pr = rank_prices[k] if rank_prices and k < len(rank_prices) else None
        w = rule(ch, k, pr, t)
        kept = walk(t, w, answer, p)
        landing.observe_tree(t["par"], t["own"], w, kept)
        ms += cost(w); widths.append(w)
        p += len(kept); k += 1
    return k, ms, widths

def resolve(reqs):
    """Own chances printed at a half-nat edge (4 decimals) sit in either bin: replay the server's Landing and nudge each
    such own to the side whose chance the server recorded. Returns (nudged nodes, rounds still off by > 1e-4)."""
    L, nudged, off = Landing(), 0, 0
    for req in reqs:
        for r in req:
            ch = []
            for i, (p, o) in enumerate(zip(r["par"], r["own"])):
                up = ch[p] if p >= 0 else 1
                if abs(o / 0.5 - round(o / 0.5)) < 1.01e-4 and o < 0:
                    best = min((o + 4.9e-5, o - 4.9e-5), key=lambda x: abs(L.chance(x) * up - r["ch"][i]))
                    if L.bin(best) != L.bin(o): nudged += 1
                    r["own"][i] = o = best
                ch.append(L.chance(o) * up)
            off += max(abs(a - b) for a, b in zip(ch, r["ch"])) > 1e-4
            L.observe_tree(r["par"], r["own"], r["n"], r["path"])
    return nudged, off
