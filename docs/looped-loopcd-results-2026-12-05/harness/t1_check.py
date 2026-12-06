#!/usr/bin/env python3
"""T=1 identity: --loop-passes 1 must be the stock model whatever LoopCD flags are given.

T1a: the LoopCD binary, --loop-adapter --loop-passes 1 --loop-cd-omega 0.15 --loop-cd-ref first
T1b: the baseline binary (no LoopCD commits), --loop-adapter --loop-passes 1
Gate: T1a == T1b, token for token, on the committed 11-cell corpus.

Uses eval_loopcd.py's server and clients. Paths come from TFE_* (see eval_loopcd.py).
The harness starts its own server on a free port from 18090 and refuses to run while
anything else holds the GPU. It never targets reserved ports.

usage: python3 t1_check.py [--new BIN] [--old BIN] [--dry-run]
"""
import argparse, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_loopcd as L  # noqa: E402

E = L.E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=L.NEW_BIN)
    ap.add_argument("--old", default=L.OLD_BIN)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    runs = [
        ("T1a-new-T1-w0.15-first", a.new, ["--loop-adapter", E.ADAPTER, "--loop-passes", "1", "--loop-cd-omega", "0.15", "--loop-cd-ref", "first"]),
        ("T1b-base-T1", a.old, ["--loop-adapter", E.ADAPTER, "--loop-passes", "1"]),
    ]
    E.preflight(a.new, [1], a.dry_run)
    if a.dry_run:
        L.say("dry run: %s" % [(r[0], r[1]) for r in runs])
        return 0
    out = os.environ.get("TFE_OUT", "results") + "/t1-" + time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(out, exist_ok=True)
    S = {}
    for label, binp, extra in runs:
        srv = None
        try:
            srv = L.Server(binp, 1, E.free_port(), a.context, out, label, extra)
            S[label] = L.clients(srv, out)
        finally:
            if srv:
                srv.stop()
    c = L.compare("T1 new (omega 0.15, ref first) == base, both --loop-passes 1", S["T1a-new-T1-w0.15-first"], S["T1b-base-T1"])
    return 0 if c["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
