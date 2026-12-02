#!/usr/bin/env python3
"""Exactness of the simulation against a measured fixed arm: rounds of each measured request (server `done` lines,
matched by token sha) against the simulated fixed width. usage: RUNS=... fixedcheck.py ARM REGIME WIDTH"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib, analyze as an
arm, g, w = sys.argv[1], sys.argv[2], int(sys.argv[3])
f0, prompts, warm = an.regime_data(g)
by_sha = {x["token_sha256"][:12]: x for x in prompts}
done = re.findall(r"done \S+ prompt=\d+ .*?sha=(\w+) .*?rounds=(\d+)", open(f"{an.RUNS}/{arm}.server.log").read())
rows = simlib.bench(f"{an.RUNS}/{arm}.jsonl")
ok = bad = 0
for (sha, rounds), row in zip(done, rows):
    if row["role"] != "measure": continue
    p = by_sha.get(sha)
    if p is None: print(row["id"], "sha", sha, "not in f0"); bad += 1; continue
    pos = n = 0
    while pos < len(p["answer"]):
        pos += len(simlib.walk(p["trees"][pos], w, p["answer"], pos)); n += 1
    same = n == int(rounds); ok += same; bad += not same
    if not same: print(row["id"], "measured", rounds, "sim", n)
print(f"{arm}: fixed {w}, {ok} exact, {bad} off")
