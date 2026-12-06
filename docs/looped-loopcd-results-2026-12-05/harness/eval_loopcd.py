#!/usr/bin/env python3
"""LoopCD-Hidden on FP4-Local: omega 0 identity against the current binary, drafts-vs-none parity at omega > 0, then an
omega sweep at T=3 and T=4 on eval_deep's 39 prompts (greedy). Reuses eval_deep.py's prompts, scorers,
clients and preflight: it REFUSES TO RUN while 18080 listens or anything else holds the GPU, starts its own servers on
free ports from 18090 (never 18080) and stops only what it started.

usage: eval_loopcd.py [--phase identity|sweep|all] [--new BIN] [--old BIN] [--configs T:omega[:prev|first],...] [--max-think N]
                      [--context N] [--dry-run]
  identity  I0 new T=2 (no flag) == committed T=2 refs (G2, as eval_deep)
            I1 old T=3 drafts -> ref;      I2 new T=3 drafts no flag == I1;      I3 new T=3 drafts omega 0 == I1
            I4 old T=3 --no-drafts -> ref; I5 new T=3 --no-drafts omega 0 == I4
            I6 new T=3 omega 0.15 drafts == I7 new T=3 omega 0.15 --no-drafts (verification on the mixed rows)
            I8 new T=3 omega 0.15 != I1 (LoopCD actually changes tokens: a planted negative control)
            I9 new T=2 omega 0.15 ref first == T=2 omega 0.15 ref prev (m_0 is m_{T-2} at two passes)
            I10 new T=3 omega 0.15 ref first drafts == ref first --no-drafts; I11 ref first != ref prev at T=3 (control)
            "old"/base is the same rebased tree without the two LoopCD commits (c56850092), so I2/I3/I5/I0c are bit identity.
            I0 (new) and I0b (base) against the committed T=2 refs are informational only (refs predate the rebase onto main):
            a mismatch there that both share is an upstream-main change, not LoopCD; they do not gate the sweep.
            I0c new T=2 (no flag) == base T=2 gates.
  sweep     each T:omega in --configs over the 39 prompts; divergence against the same T at omega 0
Exit 3 on any identity failure (the sweep is not run).
"""
import argparse, collections, json, os, signal, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_deep as E  # noqa: E402

NEW_BIN = os.environ.get("TFE_NEW_BIN", "loopcd-build/tensorfold-native")
OLD_BIN = os.environ.get("TFE_OLD_BIN", "base-build/tensorfold-native")   # c56850092: the rebased adapter line on main 2f2bd35d6, without LoopCD
say = E.say


class Server(E.Server):
    """eval_deep's server with a label and extra flags (no super().__init__: the command differs)."""

    def __init__(self, binp, T, port, ctx, logdir, label, extra):
        self.T, self.port, self.label, self.log = T, port, label, f"{logdir}/serve-{label}.log"
        cmd = [binp, "serve", E.SNAP, "--name", "flash-next", "--host", "127.0.0.1", "--port", str(port), "--context", str(ctx),
               "--temperature", "0", "--no-thinking", "--prompt-cache-gib", "0", "--no-update-check"]
        cmd += ["--loop-adapter", E.ADAPTER, "--loop-passes", str(T)] if T >= 2 else []
        cmd += extra
        self.cmd = cmd
        say(f"{label}: starting on {port}: {' '.join(cmd[3:])}")
        self.f = open(self.log, "w")
        self.p = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT, start_new_session=True,
                                  env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(binp) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
        t0 = time.time()
        while True:
            if self.p.poll() is not None:
                raise RuntimeError(f"{label} server died during startup:\n{open(self.log).read()[-1500:]}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
                break
            except Exception:
                time.sleep(3)
            if time.time() - t0 > 1800:
                self.stop()
                raise RuntimeError("server startup timed out")
        self.load_s = time.time() - t0
        say(f"{label}: ready after {self.load_s:.0f}s")


def clients(srv, out):
    """client_v06 --pair and client_extra against srv; returns {cell: token ids} or raises."""
    base = f"{out}/{srv.label}"
    for cmd in ([sys.executable, E.CLIENT_V06, str(srv.port), srv.label, base + ".json", "--pair"],
                [sys.executable, E.CLIENT_EXTRA, str(srv.port), srv.label, base + ".extra.json"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        open(f"{base}.clients.log", "a").write(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"{srv.label}: client failed rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
    return E.seqs(base)


def compare(name, A, B, want_equal=True, need=11):
    ks = sorted(set(A) & set(B))
    bad = [f"{k}@{E.fd(A[k], B[k])}" for k in ks if E.fd(A[k], B[k]) is not None]
    empty = [k for k in ks if not A[k] or not B[k]]
    ntok = sum(len(A[k]) for k in ks)
    ok = len(ks) >= need and not empty and ((not bad) if want_equal else bool(bad))
    say(f"{name}: {'PASS' if ok else 'FAIL'} ({len(ks)} cells, {ntok} tokens, {len(bad)} differ{': ' + ' '.join(bad[:8]) if bad else ''})")
    return {"check": name, "pass": ok, "cells": len(ks), "tokens": ntok, "differ": bad, "empty": empty, "want_equal": want_equal}


def run_identity(a, out, meta):
    runs = [  # label, bin, T, extra
        ("I0-new-T2", a.new, 2, []),
        ("I0b-base-T2", a.old, 2, []),
        ("I1-old-T3", a.old, 3, []),
        ("I2-new-T3", a.new, 3, []),
        ("I3-new-T3-w0", a.new, 3, ["--loop-cd-omega", "0"]),
        ("I4-old-T3-nd", a.old, 3, ["--no-drafts"]),
        ("I5-new-T3-w0-nd", a.new, 3, ["--no-drafts", "--loop-cd-omega", "0"]),
        ("I6-new-T3-w0.15", a.new, 3, ["--loop-cd-omega", "0.15"]),
        ("I7-new-T3-w0.15-nd", a.new, 3, ["--no-drafts", "--loop-cd-omega", "0.15"]),
        ("I9a-new-T2-w0.15-prev", a.new, 2, ["--loop-cd-omega", "0.15", "--loop-cd-ref", "prev"]),
        ("I9b-new-T2-w0.15-first", a.new, 2, ["--loop-cd-omega", "0.15", "--loop-cd-ref", "first"]),
        ("I10a-new-T3-w0.15-first", a.new, 3, ["--loop-cd-omega", "0.15", "--loop-cd-ref", "first"]),
        ("I10b-new-T3-w0.15-first-nd", a.new, 3, ["--no-drafts", "--loop-cd-omega", "0.15", "--loop-cd-ref", "first"]),
    ]
    S = {}
    for label, binp, T, extra in runs:
        srv = None
        try:
            srv = Server(binp, T, E.free_port(), a.context, out, label, extra)
            meta["servers"][label] = {"load_s": round(srv.load_s), "log_lines": srv.memory_lines() + [l.strip()[:260] for l in open(srv.log, errors="replace") if "LoopCD" in l][:3]}
            S[label] = clients(srv, out)
        finally:
            if srv:
                srv.stop()
    ok, msg = E.refs_checksum_ok()
    checks = [{"check": "refs SHA256SUMS", "pass": ok, "why": msg, "gate": False}] if not ok else []
    checks += [
        dict(compare("I0 (info) new T=2 == committed pre-rebase T=2 refs", S["I0-new-T2"], E.seqs(E.REF_T2)), gate=False),
        dict(compare("I0b (info) base T=2 == committed pre-rebase T=2 refs", S["I0b-base-T2"], E.seqs(E.REF_T2)), gate=False),
        compare("I0c new T=2 (no flag) == base T=2", S["I0-new-T2"], S["I0b-base-T2"]),
        compare("I2 new T=3 (no flag) == base T=3", S["I2-new-T3"], S["I1-old-T3"]),
        compare("I3 new T=3 omega 0 == base T=3", S["I3-new-T3-w0"], S["I1-old-T3"]),
        compare("I5 new T=3 omega 0 no-drafts == base T=3 no-drafts", S["I5-new-T3-w0-nd"], S["I4-old-T3-nd"]),
        compare("I6 omega 0.15 drafts == omega 0.15 no-drafts", S["I6-new-T3-w0.15"], S["I7-new-T3-w0.15-nd"]),
        compare("I8 control: omega 0.15 differs from omega 0", S["I6-new-T3-w0.15"], S["I1-old-T3"], want_equal=False),
        compare("I9 T=2 omega 0.15: ref first == ref prev", S["I9b-new-T2-w0.15-first"], S["I9a-new-T2-w0.15-prev"]),
        compare("I10 ref first at T=3: drafts == no-drafts", S["I10a-new-T3-w0.15-first"], S["I10b-new-T3-w0.15-first-nd"]),
        compare("I11 control: T=3 ref first differs from ref prev", S["I10a-new-T3-w0.15-first"], S["I6-new-T3-w0.15"], want_equal=False),
    ]
    meta["identity"] = checks
    return all(c["pass"] for c in checks if c.get("gate", True))


def aggregate(results):
    table = {}
    for label, rows in results.items():
        T = rows[0]["T"] if rows else None
        ref = {r["item"]["id"]: r for r in results.get(f"T{T} w0", [])}
        t = {}
        for key, sel in (("all", lambda r: True),) + tuple((f"{c}/{m}", (lambda r, c=c, m=m: r["item"]["cat"] == c and r["item"]["mode"] == m))
                                                         for c in ("math", "qa", "code", "json") for m in ("nothink", "think")):
            rs = [r for r in rows if sel(r) and r["resp"]["status"] == 200]
            if not rs:
                continue
            sc = [r["score"] for r in rs]
            toks = [r["resp"]["token_ids"] for r in rs]
            tps = [r["resp"]["tok_s"] for r in rs if r["resp"].get("tok_s") and len(r["resp"]["token_ids"]) >= 64]
            same = sum(1 for r in rs if r["item"]["id"] in ref and E.fd(r["resp"]["token_ids"], ref[r["item"]["id"]]["resp"]["token_ids"]) is None)
            t[key] = {"n": len(rs), "accuracy": round(sum(1 for s in sc if s["correct"]) / len(sc), 4),
                      "mean_tokens": round(statistics.mean(len(x) for x in toks), 1), "distinct2": E.mean([s["d2"] for s in sc]),
                      "loop_rate": round(sum(1 for s in sc if s["loop"]) / len(sc), 4), "truncated_rate": round(sum(1 for s in sc if s["truncated"]) / len(sc), 4),
                      "decode_tok_s_median": round(statistics.median(tps), 2) if tps else None, "same_as_w0": same}
        table[label] = t
    return table


def write(out, results, table, meta):
    json.dump({"meta": meta, "table": table}, open(f"{out}/summary.json", "w"), indent=1, default=str)
    L = [f"# LoopCD-Hidden eval {meta['run']}", "", f"new `{meta['new']}` ({meta['new_sha256'][:12]}), old `{meta['old']}` ({meta['old_sha256'][:12]}); FP4-Local, greedy, think max {meta['max_think']}", ""]
    for c in meta.get("identity") or []:
        L.append(f"- {c['check']}: **{'PASS' if c['pass'] else 'FAIL'}**{'' if c.get('gate', True) else ' (informational)'} ({c.get('cells')} cells, {c.get('tokens')} tokens, differ {len(c.get('differ') or [])})")
    L += ["", "| config | slice | n | accuracy | mean tok | distinct-2 | loop | truncated | decode tok/s | == same-T omega 0 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for label in table:
        for key in ["all"] + [k for k in table[label] if k != "all"]:
            v = table[label].get(key)
            if v:
                L.append(f"| {label} | {key} | {v['n']} | {v['accuracy']:.2f} | {v['mean_tokens']} | {v['distinct2']} | {v['loop_rate']:.2f} | {v['truncated_rate']:.2f} | {v['decode_tok_s_median']} | {v['same_as_w0']} |")
    open(f"{out}/summary.md", "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["identity", "sweep", "all"])
    ap.add_argument("--new", default=NEW_BIN)
    ap.add_argument("--old", default=OLD_BIN)
    ap.add_argument("--configs", default="3:0,3:0.1,3:0.15,3:0.25,4:0,4:0.1,4:0.15,4:0.25,"
                                         "3:0.1:first,3:0.15:first,3:0.25:first,4:0.1:first,4:0.15:first,4:0.25:first")
    ap.add_argument("--max-think", type=int, default=3072)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    configs = []
    for x in a.configs.split(","):
        f = x.split(":")
        if len(f) not in (2, 3) or (len(f) == 3 and f[2] not in ("prev", "first")):
            sys.exit(f"bad --configs entry {x!r}: T:omega or T:omega:prev|first")
        configs.append((int(f[0]), float(f[1]), f[2] if len(f) == 3 else "prev"))
    run = time.strftime("%Y%m%d-%H%M%S")
    out = os.environ.get("TFE_OUT", "results") + f"/{run}"
    items = E.build_items("full", False)
    for it in items:
        if it["mode"] == "think":
            it["max"] = a.max_think
    E.preflight(a.new, [3], a.dry_run)
    sha = lambda p: subprocess.run(["sha256sum", p], capture_output=True, text=True).stdout.split()[0]
    if a.dry_run:
        say(f"dry run: phase {a.phase}; {len(items)} items x {len(configs)} configs {configs}; new {a.new} {sha(a.new)[:12]}; old {a.old} {sha(a.old)[:12]}; out {out}")
        return 0
    os.makedirs(out, exist_ok=True)
    meta = {"run": run, "new": a.new, "old": a.old, "new_sha256": sha(a.new), "old_sha256": sha(a.old), "max_think": a.max_think,
            "configs": configs, "servers": {}, "mem_before": E.meminfo()}
    results = {}
    if a.phase in ("identity", "all"):
        ok = run_identity(a, out, meta)
        write(out, results, {}, meta)
        if not ok:
            say("IDENTITY FAILED: the sweep is not run")
            return 3
    if a.phase in ("sweep", "all"):
        for T, w, ref in sorted(configs, key=lambda c: (c[0], c[1] != 0, c[2] == "first", c[1])):
            label = f"T{T} w{w:g}" + (" first" if ref == "first" else "")
            srv = None
            try:
                srv = Server(a.new, T, E.free_port(), a.context, out, label.replace(" ", "-"), ["--loop-cd-omega", f"{w:g}", "--loop-cd-ref", ref])
                mid = json.load(urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/v1/models"))["data"][0]["id"]
                meta["servers"][label] = {"load_s": round(srv.load_s), "log_lines": srv.memory_lines()}
                E.ask(srv, mid, dict(items[0], max=8))
                E.ask(srv, mid, dict(items[0], max=8))
                rows = []
                with open(f"{out}/raw-{label.replace(' ', '-')}.jsonl", "w") as raw:
                    for n, it in enumerate(items):
                        r = E.ask(srv, mid, it)
                        sc = E.score_item(it, r) if r["status"] == 200 else {"correct": False, "n": 0, "loop": False, "truncated": False, "d1": None, "d2": None, "d3": None}
                        rows.append({"T": T, "item": it, "resp": r, "score": sc})
                        raw.write(json.dumps({"label": label, "id": it["id"], "resp": r, "score": sc}, default=str) + "\n")
                        raw.flush()
                        say(f"{label} [{n + 1}/{len(items)}] {it['id']:5s} {sc['n']:5d} tok {r.get('tok_s')} tok/s finish={r.get('finish')} correct={sc['correct']}")
                results[label] = rows
            finally:
                if srv:
                    srv.stop()
            write(out, results, aggregate(results), meta)
    say(f"done: {out}/summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
