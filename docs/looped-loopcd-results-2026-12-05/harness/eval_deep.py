#!/usr/bin/env python3
"""Loop-depth eval: the same prompts at --loop-passes 1, 2, 3, 4 on FP4-Local, greedy.

Starts its OWN tensorfold-native server per depth on a free port (18090 up; never 18080), stops it after,
and REFUSES TO RUN while anything else holds the GPU (18080 listening, a tensorfold server on 18080, or nvidia-smi
compute apps). It never stops a server it did not start.

Sanity gates (before T=3/T=4 are scored; a failure stops the run, exit 3):
  G1  T=1 (--loop-passes 1) tokens == the committed stock-main reference (parity/main-T1-mtp*.json), 11 cells
  G2  T=2 tokens == the committed refs (refs/pr-T2-mtp*.json, checked against refs/SHA256SUMS), 11 cells
Both gates replay the committed parity clients (client_v06.py --pair, client_extra.py) against the depth's server.

usage: eval_deep.py [--passes 1,2,3,4] [--profile quick|full] [--smoke] [--bin PATH] [--out DIR] [--no-gates]
                    [--context N] [--dry-run]
  quick  no-thinking only (math, QA, code, JSON), max 1024 new tokens
  full   quick + thinking mode on the math set and two code items, max 3072 new tokens (default)
  --smoke  T=2 only, 4 prompts, short, no gates: checks the harness end to end
"""
import argparse, collections, json, math, os, re, shutil, signal, socket, statistics, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as P

env = os.environ.get
GPU = env("TFE_GPU_DIR", "gpu")                           # holds refs/ (committed T=2 refs) and parity/ (stock T=1 refs)
SNAP = env("TFE_MODEL_DIR", "")                           # nvidia/Qwen3.8-Flash-Next-FP4-Local snapshot b9ce18a6887e18c089fdea8509a33e63429a3300
ADAPTER = env("TFE_ADAPTER", "ckpt_final.safetensors")    # alesha-pro/Looped-Qwen3.8-Flash-Next at 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec
DEFAULT_BIN = env("TFE_BIN", "tensorfold-native")
CLIENT_V06 = env("TFE_CLIENT_V06", f"{HERE}/client_v06.py")
CLIENT_EXTRA = env("TFE_CLIENT_EXTRA", f"{HERE}/client_extra.py")
REF_T2 = f"{GPU}/refs/pr-T2-mtp"           # + .json / .extra.json
REF_T1 = f"{GPU}/parity/main-T1-mtp"       # stock main, same cells
FORBIDDEN_PORTS = {18080} | {int(x) for x in env("TFE_RESERVED_PORTS", "").split(",") if x}
MIN_AVAIL_GIB = 95


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- preflight
def listening(port):
    s = socket.socket()
    s.settimeout(0.5)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def preflight(binp, passes, dry):
    problems = []
    if listening(18080):
        problems.append("port 18080 is listening: another server holds the GPU on port 18080; stop it first, this script will not")
    ps = subprocess.run(["pgrep", "-af", "tensorfold-native serve"], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        if re.search(r"--port[ =]18080\b", line):
            problems.append("a tensorfold server on 18080 is running: " + line[:120])
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True)
    if q.returncode != 0:
        problems.append("nvidia-smi failed: " + q.stderr.strip()[:120])
    elif q.stdout.strip():
        problems.append("the GPU is busy: " + q.stdout.strip().replace("\n", "; ")[:200])
    avail = 0.0
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            avail = int(line.split()[1]) / 2**20
    if avail < MIN_AVAIL_GIB:
        problems.append(f"MemAvailable {avail:.0f} GiB < {MIN_AVAIL_GIB} GiB (the model needs ~74 GiB plus KV; unified memory)")
    for p in (binp, SNAP, ADAPTER, CLIENT_V06, CLIENT_EXTRA, REF_T2 + ".json", REF_T1 + ".json"):
        if not os.path.exists(p):
            problems.append("missing " + p)
    if problems:
        say("REFUSING TO RUN:")
        for p in problems:
            say("  -", p)
        if not dry:
            sys.exit(2)
    else:
        say(f"preflight ok: 18080 free, GPU idle, MemAvailable {avail:.0f} GiB")


def free_port(start=18090):
    for p in range(start, start + 100):
        if p not in FORBIDDEN_PORTS and not listening(p):
            return p
    sys.exit("no free port")


# ---------------------------------------------------------------- server
class Server:
    def __init__(self, binp, T, port, ctx, logdir):
        self.T, self.port, self.log = T, port, f"{logdir}/serve-T{T}.log"
        cmd = [binp, "serve", SNAP, "--name", "flash-next", "--host", "127.0.0.1", "--port", str(port), "--context", str(ctx),
               "--temperature", "0", "--no-thinking", "--prompt-cache-gib", "0", "--no-update-check"]
        cmd += ["--loop-adapter", ADAPTER, "--loop-passes", str(T)] if T >= 2 else []
        self.cmd = cmd
        say(f"T={T}: starting server on {port}: {' '.join(cmd[:2])} ... {' '.join(cmd[3:])}")
        self.f = open(self.log, "w")
        self.p = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT, start_new_session=True,
                                  env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(binp) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
        t0 = time.time()
        while True:
            if self.p.poll() is not None:
                tail = open(self.log).read()[-1500:]
                raise RuntimeError(f"T={T} server died during startup:\n{tail}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
                break
            except Exception:
                time.sleep(3)
            if time.time() - t0 > 1800:
                self.stop()
                raise RuntimeError("server startup timed out")
        self.load_s = time.time() - t0
        say(f"T={T}: ready after {self.load_s:.0f}s")

    def memory_lines(self):
        keys = ("loop adapter", "memory", "GiB", "KV", "kv ", "reserve")
        out = []
        for l in open(self.log, errors="replace"):
            if any(k in l for k in keys) and "loaded layer" not in l:
                out.append(l.strip()[:260])
        return out[:12]

    def stop(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait(30)
        self.f.close()
        say(f"T={self.T}: server stopped")
        time.sleep(8)


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        d[k] = int(v.split()[0]) / 2**20
    return {"MemTotal_GiB": round(d["MemTotal"], 1), "MemAvailable_GiB": round(d["MemAvailable"], 1)}


# ---------------------------------------------------------------- gates
def fd(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def seqs(base):
    out = {}
    if os.path.exists(base + ".json"):
        r = json.load(open(base + ".json"))
        for f in ("identity", "speed"):
            for i, e in enumerate(r.get(f) or []):
                out[f"{f}{i}"] = e.get("token_ids") or []
    if os.path.exists(base + ".extra.json"):
        x = json.load(open(base + ".extra.json"))
        for e in x["seeded"]:
            out[f"seeded{e['prompt']}s{e['seed']}"] = e.get("token_ids") or []
        for i, e in enumerate(x["long"]):
            out[f"long{i}"] = e.get("token_ids") or []
    return out


def run_gate(name, srv, ref_base, outdir, need_cells=11):
    tag = f"deep-T{srv.T}"
    base = f"{outdir}/{tag}"
    env = dict(os.environ)
    say(f"gate {name}: replaying client_v06 --pair and client_extra on T={srv.T}")
    for cmd in ([sys.executable, CLIENT_V06, str(srv.port), tag, base + ".json", "--pair"],
                [sys.executable, CLIENT_EXTRA, str(srv.port), tag, base + ".extra.json"]):
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        open(f"{outdir}/{tag}.clients.log", "a").write(r.stdout + r.stderr)
        if r.returncode != 0:
            return {"gate": name, "pass": False, "why": f"client failed rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}"}
    A, B = seqs(base), seqs(ref_base)
    ks = sorted(set(A) & set(B))
    bad = [f"{k}@{fd(A[k], B[k])}" for k in ks if fd(A[k], B[k]) is not None]
    empty = [k for k in ks if not A[k] or not B[k]]
    ntok = sum(len(A[k]) for k in ks)
    ok = len(ks) >= need_cells and not bad and not empty
    res = {"gate": name, "pass": ok, "cells": len(ks), "tokens": ntok, "differ": bad, "empty": empty, "ref": ref_base}
    say(f"gate {name}: {'PASS' if ok else 'FAIL'} ({len(ks)} cells, {ntok} tokens{', differ ' + ' '.join(bad) if bad else ''})")
    return res


def refs_checksum_ok():
    r = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=f"{GPU}/refs", capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[:300]


# ---------------------------------------------------------------- items
def build_items(profile, smoke):
    items = []
    for i, q, a in P.MATH:
        items.append(dict(id=i, cat="math", mode="nothink", sys=P.MATH_SYS, user=q + P.MATH_FMT, gold=a))
    for i, q, a in P.QA:
        items.append(dict(id=i, cat="qa", mode="nothink", sys=P.QA_SYS, user=q + P.QA_FMT, gold=a))
    for i, q, fn, t in P.CODE:
        items.append(dict(id=i, cat="code", mode="nothink", sys=P.CODE_SYS, user=q + P.CODE_FMT, gold=(fn, t)))
    for i, q, ck in P.JSON_T:
        items.append(dict(id=i, cat="json", mode="nothink", sys=P.JSON_SYS, user=q + P.JSON_FMT, gold=ck))
    for it in items:
        it["max"] = 1024
    if profile == "full":
        think = []
        for it in items:
            if it["cat"] == "math" or it["id"] in ("c02", "c05"):
                t = dict(it, mode="think", max=3072, id=it["id"] + "t")
                think.append(t)
        items += think
    if smoke:
        items = [it for it in items if it["id"] in ("m01", "q01", "c03", "j02")]
        for it in items:
            it["max"] = 384
    return items


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:300]}


def ask(srv, mid, it):
    body = {"model": mid, "messages": [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}],
            "max_tokens": it["max"], "temperature": 0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": it["mode"] == "think"}}
    t0 = time.time()
    code, r = post(srv.port, body)
    secs = time.time() - t0
    if code != 200:
        return {"status": code, "error": r.get("error"), "token_ids": [], "text": "", "secs": secs}
    ch = r["choices"][0]
    msg = ch["message"]
    tf = r.get("tensorfold") or {}
    return {"status": 200, "token_ids": tf.get("token_ids") or [], "text": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "", "finish": ch.get("finish_reason"),
            "completion_tokens": (r.get("usage") or {}).get("completion_tokens"), "tok_s": tf.get("tokens_per_second"),
            "ttft_s": tf.get("time_to_first_token"), "secs": secs}


# ---------------------------------------------------------------- scoring
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def last_number(s):
    m = NUM.findall(s)
    return float(m[-1].replace(",", "")) if m else None


def score_math(text, gold):
    m = re.findall(r"final answer\s*[:\-]?\s*\**\s*\$?\\?\(?\s*(-?[\d,]*\.?\d+)", text, re.I)
    v = float(m[-1].replace(",", "")) if m else None
    fmt = v is not None
    if v is None:
        v = last_number(text[-200:])
    return v is not None and abs(v - gold) < 1e-6, fmt


def score_qa(text, gold):
    t = text.lower()
    if gold == ["w"]:
        return re.search(r"(?<![a-z])w(?![a-z])", t) is not None
    return any(g in t for g in gold)


def extract_code(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m[0]
    return None


def score_code(text, gold):
    code = extract_code(text)
    if code is None:
        return False, "no code block"
    fn, tests = gold
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.py", "w").write(code + "\n\n" + tests + "\nprint('OK')\n")
        try:
            r = subprocess.run([sys.executable, f"{d}/t.py"], capture_output=True, text=True, timeout=20, cwd=d)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return (r.returncode == 0 and "OK" in r.stdout), (r.stderr.strip().splitlines() or [""])[-1][:160]


def strip_fence(s):
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n?```$", s, re.S)
    return m.group(1) if m else s


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def check_json(ck, v):
    if ck == "j01":
        return isinstance(v, dict) and set(v) == {"name", "age", "city", "state", "job"} and v["name"] == "Maria Lopez" and v["age"] == 34 and is_int(v["age"]) \
            and v["city"] == "Austin" and v["state"] == "TX" and str(v["job"]).lower() == "nurse"
    if ck == "j02":
        return v == [2, 3, 5, 7, 11, 13] and all(is_int(x) for x in v)
    if ck == "j03":
        return isinstance(v, dict) and list(v) == ["items"] and v["items"] == [{"sku": "A1", "qty": 4}, {"sku": "B2", "qty": 10}, {"sku": "C3", "qty": 1}] \
            and all(is_int(i["qty"]) for i in v["items"])
    if ck == "j04":
        return isinstance(v, dict) and set(v) == {"title", "tags", "published"} and v["title"] == "Zero to Hero" and v["tags"] == ["go", "systems", "perf"] and v["published"] is True
    return False


def score_json(text, ck):
    strict = False
    try:
        strict = check_json(ck, json.loads(text.strip())) and not text.strip().startswith("```")
    except Exception:
        strict = False
    lenient = False
    try:
        lenient = check_json(ck, json.loads(strip_fence(text)))
    except Exception:
        lenient = False
    return strict, lenient


def distinct(ts, n):
    if len(ts) < n:
        return None
    g = [tuple(ts[i:i + n]) for i in range(len(ts) - n + 1)]
    return len(set(g)) / len(g)


def tail_loop(ts):
    """True when the end of the reply is one block repeated: period p tokens at least max(4, 16 / p) times over."""
    n = len(ts)
    for p in range(1, 257):
        reps = max(4, -(-16 // p))
        if n >= reps * p and all(ts[n - 1 - i] == ts[n - 1 - i - p] for i in range((reps - 1) * p)):
            return True
    return False


def score_item(it, r):
    text = r["text"]
    o = {}
    if it["cat"] == "math":
        ok, fmt = score_math(text, it["gold"])
        o.update(correct=ok, formatted=fmt)
    elif it["cat"] == "qa":
        o.update(correct=score_qa(text, it["gold"]))
    elif it["cat"] == "code":
        ok, why = score_code(text, it["gold"])
        o.update(correct=ok, why=why)
    else:
        s, l = score_json(text, it["gold"])
        o.update(correct=s, lenient=l)
    ts = r["token_ids"]
    o.update(d1=distinct(ts, 1), d2=distinct(ts, 2), d3=distinct(ts, 3), loop=tail_loop(ts), truncated=r.get("finish") == "length", n=len(ts))
    return o


# ---------------------------------------------------------------- aggregate
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def aggregate(results, passes):
    """results[T] = list of rows {item, resp, score}; returns the table and divergence vs T=2."""
    ref = {row["item"]["id"]: row for row in results.get(2, [])}
    table = {}
    for T, rows in results.items():
        t = {}
        for key, sel in (("all", lambda r: True),) + tuple((f"{c}/{m}", (lambda r, c=c, m=m: r["item"]["cat"] == c and r["item"]["mode"] == m))
                                                         for c in ("math", "qa", "code", "json") for m in ("nothink", "think")):
            rs = [r for r in rows if sel(r) and r["resp"]["status"] == 200]
            if not rs:
                continue
            sc = [r["score"] for r in rs]
            toks = [r["resp"]["token_ids"] for r in rs]
            tps = [r["resp"]["tok_s"] for r in rs if r["resp"].get("tok_s") and len(r["resp"]["token_ids"]) >= 64]
            div, same = [], 0
            for r in rs:
                b = ref.get(r["item"]["id"])
                if b and b["resp"]["status"] == 200:
                    i = fd(r["resp"]["token_ids"], b["resp"]["token_ids"])
                    if i is None:
                        same += 1
                    else:
                        div.append(i / max(1, min(len(r["resp"]["token_ids"]), len(b["resp"]["token_ids"]))))
            t[key] = {
                "n": len(rs), "accuracy": round(sum(1 for s in sc if s["correct"]) / len(sc), 4),
                "json_lenient_acc": mean([1.0 if s.get("lenient") else 0.0 for s in sc if "lenient" in s]),
                "mean_tokens": round(statistics.mean(len(x) for x in toks), 1), "median_tokens": statistics.median(len(x) for x in toks),
                "distinct1": mean([s["d1"] for s in sc]), "distinct2": mean([s["d2"] for s in sc]), "distinct3": mean([s["d3"] for s in sc]),
                "loop_rate": round(sum(1 for s in sc if s["loop"]) / len(sc), 4), "truncated_rate": round(sum(1 for s in sc if s["truncated"]) / len(sc), 4),
                "finish": dict(collections.Counter(r["resp"].get("finish") for r in rs)),
                "decode_tok_s_median": round(statistics.median(tps), 2) if tps else None,
                "vs_T2_identical": same if T != 2 else None, "vs_T2_first_divergence_frac_mean": mean(div) if T != 2 else None,
            }
        table[T] = t
    return table


def write_reports(out, results, table, meta):
    json.dump({"meta": meta, "table": table}, open(f"{out}/summary.json", "w"), indent=1, default=str)
    L = [f"# Loop-depth eval {meta['run']}", "", f"binary `{meta['bin_rev']}`, base FP4-Local, greedy, adapter `ckpt_final`, profile `{meta['profile']}`", ""]
    g = meta.get("gates") or []
    for x in g:
        L.append(f"- gate {x['gate']}: **{'PASS' if x['pass'] else 'FAIL'}** " + (f"({x.get('cells')} cells, {x.get('tokens')} tokens)" if 'cells' in x else x.get('why', '')))
    L += ["", "| T | slice | n | accuracy | mean tok | distinct-2 | loop | truncated | decode tok/s | == T2 tokens | divergence vs T2 (frac of reply before first diff) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for T in sorted(table):
        for key in ["all"] + [k for k in table[T] if k != "all"]:
            v = table[T].get(key)
            if v:
                L.append(f"| {T} | {key} | {v['n']} | {v['accuracy']:.2f} | {v['mean_tokens']} | {v['distinct2']} | {v['loop_rate']:.2f} | {v['truncated_rate']:.2f} | {v['decode_tok_s_median']} | {v['vs_T2_identical']} | {v['vs_T2_first_divergence_frac_mean']} |")
    L += ["", f"memory / startup per T: `{json.dumps(meta.get('servers'), default=str)}`"]
    open(f"{out}/summary.md", "w").write("\n".join(L) + "\n")
    S = ["# Sample outputs (same prompt, each depth)", ""]
    ids = {}
    for T in sorted(results):
        for row in results[T]:
            ids.setdefault(row["item"]["id"], {})[T] = row
    for iid, byT in ids.items():
        it = next(iter(byT.values()))["item"]
        S += [f"## {iid} ({it['cat']}, {it['mode']}) gold: {it['gold'] if it['cat'] != 'code' else it['gold'][0]}", "", "> " + it["user"][:400].replace("\n", " "), ""]
        for T in sorted(byT):
            row = byT[T]
            r = row["resp"]
            S += [f"**T={T}** correct={row['score']['correct']} tokens={row['score']['n']} finish={r.get('finish')} loop={row['score']['loop']}", "```", (r["text"] or "")[:700], "```", ""]
    open(f"{out}/samples.md", "w").write("\n".join(S))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", default="1,2,3,4")
    ap.add_argument("--profile", default="full", choices=["quick", "full"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--dry-run", action="store_true", help="preflight and item count only; starts nothing")
    a = ap.parse_args()
    passes = [2] if a.smoke else [int(x) for x in a.passes.split(",")]
    if any(t < 1 or t > 8 for t in passes):
        sys.exit("passes must be 1..8")
    run = time.strftime("%Y%m%d-%H%M%S")
    out = a.out or f"{HERE}/results/{run}{'-smoke' if a.smoke else ''}"
    items = build_items(a.profile, a.smoke)
    preflight(a.bin, passes, a.dry_run)
    if a.dry_run:
        say(f"dry run: {len(items)} items x {len(passes)} depths; out {out}")
        return 0
    os.makedirs(out, exist_ok=True)
    gates_on = not a.no_gates and not a.smoke
    meta = {"run": run, "profile": a.profile, "bin": a.bin, "bin_sha256": subprocess.run(["sha256sum", a.bin], capture_output=True, text=True).stdout.split()[0],
            "bin_rev": open(f"{HERE}/logs/build.rev").read().strip() if os.path.exists(f"{HERE}/logs/build.rev") else "?", "context": a.context,
            "passes": passes, "items": len(items), "gates": [], "servers": {}, "mem_before": meminfo()}
    if gates_on:
        ok, msg = refs_checksum_ok()
        meta["refs_sha256_ok"] = ok
        say("refs/SHA256SUMS:", "ok" if ok else "MISMATCH " + msg)
        if not ok:
            say("committed T=2 refs do not match their checksums: stopping")
            json.dump(meta, open(f"{out}/GATE_FAIL.json", "w"), indent=1)
            return 3
    results = {}
    # gates first, so a failing T=1 or T=2 stops the run before the deeper depths cost any time
    order = sorted(passes, key=lambda t: (t > 2, t))
    for T in order:
        srv = None
        try:
            srv = Server(a.bin, T, free_port(), a.context, out)
            mid = json.load(urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/v1/models"))["data"][0]["id"]
            meta["servers"][T] = {"load_s": round(srv.load_s), "mem_after_load": meminfo(), "log_lines": srv.memory_lines()}
            if gates_on and T in (1, 2):
                g = run_gate("G1 T=1 == stock main" if T == 1 else "G2 T=2 == committed refs", srv, REF_T1 if T == 1 else REF_T2, out)
                meta["gates"].append(g)
                if not g["pass"]:
                    json.dump(meta, open(f"{out}/GATE_FAIL.json", "w"), indent=1, default=str)
                    say("GATE FAILED: stopping before any deeper depth")
                    srv.stop()
                    return 3
            ask(srv, mid, dict(items[0], max=8))   # warm-up (graphs capture on a slot's second run)
            ask(srv, mid, dict(items[0], max=8))
            rows = []
            say(f"T={T}: {len(items)} prompts")
            with open(f"{out}/raw-T{T}.jsonl", "w") as raw:
                for n, it in enumerate(items):
                    r = ask(srv, mid, it)
                    sc = score_item(it, r) if r["status"] == 200 else {"correct": False, "n": 0, "loop": False, "truncated": False, "d1": None, "d2": None, "d3": None}
                    rows.append({"item": it, "resp": r, "score": sc})
                    raw.write(json.dumps({"T": T, "id": it["id"], "mode": it["mode"], "resp": r, "score": sc}, default=str) + "\n")
                    raw.flush()
                    say(f"T={T} [{n + 1}/{len(items)}] {it['id']:5s} {sc['n']:5d} tok  {r.get('tok_s')} tok/s  finish={r.get('finish')}  correct={sc['correct']} loop={sc['loop']}")
            results[T] = rows
            meta["servers"][T]["mem_after_run"] = meminfo()
        finally:
            if srv:
                srv.stop()
        table = aggregate(results, passes)
        write_reports(out, results, table, meta)   # rewritten after every depth, so a partial run still reports
    say(f"done. report: {out}/summary.md  samples: {out}/samples.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
