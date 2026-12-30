#!/usr/bin/env python3
"""Fail when the server binary's size, --version, --help or a fresh serve start passes a committed ceiling."""
import argparse
import contextlib
import datetime
import http.client
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time

MB = 1_000_000
SCHEMA = 1  # of the ceilings file
BUDGETS = Path(__file__).with_name("bench_startup_budgets.json")
PREFIX, TRACE_SCHEMA = b"boot-trace ", 1  # zig/src/server/boot_trace.zig, zig/src/core/boot_profile.zig
PHASES = ("cli_parse", "model_probe", "weights_map", "tokenizer_init", "gpu_pipeline_compile", "kv_pool_alloc", "server_bind", "first_token")
SPAN = ("start_ns", "end_ns", "busy_ns", "calls", "open")
COMMAND = ("wall_ms", "peak_rss_mb")
METRICS = {
    "size": ("file_mb",),
    "version": COMMAND,
    "help": COMMAND,
    "serve": ("launch_ms", "ready_ms", "ready_rss_mb", "peak_rss_mb", "before_main_ms", *(f"{p}_ms" for p in PHASES), "other_ms"),
}
REQUIRED = {"size": ("file_mb",), "version": COMMAND, "help": COMMAND, "serve": ("ready_ms", "ready_rss_mb", "peak_rss_mb")}
SAYS = {"version": "tensorfold-native ", "help": "usage: tensorfold-native"}
KEPT = ("PATH", "TMPDIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "WSL_DISTRO_NAME",
        "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
NAME = "startup-gate"
STOP_SECONDS = 30


class Unmeasured(Exception):
    """A number the gate needs is missing, so it can neither pass nor be over budget."""


def _object(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is repeated")
    return out


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def load_budgets(path):
    """Every profile's ceilings, refusing any entry a typo could turn into a ceiling nobody checks."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(doc, dict) or set(doc) != {"schema", "profiles"} or doc["schema"] != SCHEMA or not isinstance(doc["profiles"], dict):
        raise ValueError(f"needs schema {SCHEMA} and profiles")
    for profile, cases in doc["profiles"].items():
        if not isinstance(cases, dict) or not cases:
            raise ValueError(f"{profile}: needs at least one case")
        for case, limits in cases.items():
            if case not in METRICS or not isinstance(limits, dict):
                raise ValueError(f"{profile}.{case}: unknown case")
            for metric, limit in limits.items():
                where = f"{profile}.{case}.{metric}"
                if metric not in METRICS[case]:
                    raise ValueError(f"{where}: unknown metric")
                if not isinstance(limit, dict) or set(limit) != {"max", "basis", "note"} or not _number(limit["max"]):
                    raise ValueError(f"{where}: needs a max above 0, a basis and a note")
                if limit["basis"] not in ("measured", "target") or not isinstance(limit["note"], str) or not limit["note"].strip():
                    raise ValueError(f"{where}: basis is measured or target, and the note says where the max is from")
            missing = [m for m in REQUIRED[case] if m not in limits]
            if missing:
                raise ValueError(f"{profile}.{case}: no ceiling for {', '.join(missing)}")
    return doc["profiles"]


def environment(home, **extra):
    """An empty home and only KEPT of the caller's settings: any other could change a start without showing."""
    return {**{k: os.environ[k] for k in KEPT if k in os.environ}, "HOME": str(home), **extra}


@contextlib.contextmanager
def child(argv, env, stdout, stderr):
    """Our own process, never left running."""
    proc = subprocess.Popen([str(a) for a in argv], env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
    try:
        yield proc
    finally:
        if proc.returncode is None:
            proc.kill()
            proc.wait()


def reap(proc, seconds):
    """Our child's exit code and peak resident MB; past `seconds` it is killed and nothing is measured."""
    deadline = time.monotonic() + seconds
    expired = False
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            break
        if not expired and time.monotonic() > deadline:
            os.kill(proc.pid, signal.SIGKILL)  # still ours: only the wait above frees the number
            expired = True
        time.sleep(0.0002)
    proc.returncode = os.waitstatus_to_exitcode(status)
    if expired:
        raise Unmeasured(f"still running after {seconds:g} s")
    return proc.returncode, usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024) / MB


def run_command(binary, case, timeout):
    """One --version or --help from launch to exit."""
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryFile() as out:
        start = time.perf_counter()
        with child([binary, f"--{case}"], environment(home), out, subprocess.STDOUT) as proc:
            code, peak = reap(proc, timeout)
        wall = (time.perf_counter() - start) * 1000
        out.seek(0)
        text = out.read(1 << 16).decode(errors="replace")
    if code != 0 or SAYS[case] not in text:
        raise Unmeasured(f"exit {code}, output {text[-200:]!r}")
    return {"wall_ms": wall, "peak_rss_mb": peak}


def trace_record(line, event):
    """The boot trace in one stderr line when it reports `event`, else None."""
    if not line.startswith(PREFIX):
        return None
    try:
        record = json.loads(line[len(PREFIX):], object_pairs_hook=_object)
        if not isinstance(record, dict) or set(record) != {"schema", "event", "port", "ready_ns", "unattributed_ns", "phases"}:
            raise ValueError
        if type(record["schema"]) is not int or record["schema"] != TRACE_SCHEMA:
            raise ValueError
        phases, kind, port = record["phases"], record["event"], record["port"]
        if not isinstance(phases, dict) or set(phases) != set(PHASES):
            raise ValueError
        if kind == "ready":
            if type(port) is not int or not 0 < port < 65536:
                raise ValueError
        elif kind != "first_token" or port is not None or phases["first_token"] is None:
            raise ValueError
        ready, other = record["ready_ns"], record["unattributed_ns"]
        if type(ready) is not int or type(other) is not int or not 0 <= other <= ready < 2**64:
            raise ValueError
        for phase, span in phases.items():
            if span is None:
                continue
            if not isinstance(span, dict) or set(span) != set(SPAN) or any(type(n) is not int for n in span.values()):
                raise ValueError
            start, end, busy, calls, opened = (span[k] for k in SPAN)
            # Repeated spans may have gaps; a single span fills its interval.
            if not 0 <= start <= end < 2**64 or not 0 <= busy <= end - start:
                raise ValueError
            if not 1 <= calls < 2**32 or not 0 <= opened <= calls or (calls == 1 and busy != end - start):
                raise ValueError
            # Boot spans are frozen at ready, but the first token may land later.
            if phase == "first_token":
                if calls != 1 or opened or (kind == "ready" and end > ready):
                    raise ValueError
            elif end > ready or (opened and end != ready):
                raise ValueError
        return record if kind == event else None
    except (ValueError, RecursionError):
        raise Unmeasured(f"a boot trace this gate cannot read: {line[:200]!r}") from None


def wait_record(proc, path, event, deadline):
    """The server's `event` record, as soon as its whole line is in the file."""
    while True:
        ended = proc.poll() is not None
        text = path.read_bytes()
        for line in text[: text.rfind(b"\n") + 1].splitlines():
            record = trace_record(line, event)
            if record is not None:
                return record
        if ended:
            raise Unmeasured(f"the server stopped before {event}: {text[-300:].decode(errors='replace')!r}")
        if time.monotonic() > deadline:
            raise Unmeasured(f"no {event} record in time")
        time.sleep(0.001)


def resident_mb(pid):
    got = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False)
    if not got.stdout.strip().isdigit():
        raise Unmeasured("ps did not report the server's memory")
    return int(got.stdout) * 1024 / MB


def ask_one_token(port, timeout):
    """One greedy token: a start counts only once the server answers."""
    body = json.dumps({"model": NAME, "prompt": "The capital of France is", "max_tokens": 1, "temperature": 0})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        reply = conn.getresponse()
        reply.read()
        if reply.status != 200:
            raise Unmeasured(f"the first request got HTTP {reply.status}")
    except (OSError, http.client.HTTPException) as e:
        raise Unmeasured(f"the first request failed: {type(e).__name__}") from None
    finally:
        conn.close()


def run_serve(binary, model, timeout):
    """One fresh server from launch to its first token, then stopped."""
    with tempfile.TemporaryDirectory() as scratch:
        home, errors = Path(scratch, "home"), Path(scratch, "stderr")
        home.mkdir()
        env = environment(home, TF_BOOT_TRACE="json", TENSORFOLD_NO_LIVE="1")
        argv = [binary, "serve", model, "--host", "127.0.0.1", "--port", "0", "--name", NAME, "--no-pull", "--no-update-check",
                "--trace-boot"]  # TF_BOOT_TRACE picks JSON; a binary without the flag refuses it at once
        with open(Path(scratch, "stdout"), "wb") as out, open(errors, "wb") as err:
            start = time.perf_counter()
            deadline = time.monotonic() + timeout
            with child(argv, env, out, err) as proc:
                ready = wait_record(proc, errors, "ready", deadline)
                launch = (time.perf_counter() - start) * 1000
                resident = resident_mb(proc.pid)
                ask_one_token(ready["port"], max(deadline - time.monotonic(), 1))
                token = wait_record(proc, errors, "first_token", deadline)
                proc.terminate()
                _, peak = reap(proc, STOP_SECONDS)
    return serve_metrics(ready, token, launch, resident, peak)


def serve_metrics(ready, token, launch, resident, peak):
    """One start's numbers; a phase that never ran is left out, so a ceiling on it cannot pass."""
    ready_ms = ready["ready_ns"] / 1e6
    got = {"launch_ms": launch, "ready_ms": ready_ms, "ready_rss_mb": resident, "peak_rss_mb": peak,
           "before_main_ms": max(launch - ready_ms, 0)}
    for phase in PHASES:
        span = (token if phase == "first_token" else ready)["phases"][phase]
        if span is not None:
            got[f"{phase}_ms"] = span["busy_ns"] / 1e6
    return {**got, "other_ms": ready["unattributed_ns"] / 1e6}


def combine(runs):
    """The median time and the largest size over the runs; a metric any run lacks is left out."""
    return {m: (statistics.median if m.endswith("_ms") else max)(r[m] for r in runs)
            for m in runs[0] if all(m in r for r in runs)}


def measure(case, binary, model, runs, timeout):
    """Every counted run of a case, after one uncounted run that brings its files into the page cache."""
    if case == "size":
        return [{"file_mb": binary.stat().st_size / MB}]
    once = (lambda: run_serve(binary, model, timeout)) if case == "serve" else (lambda: run_command(binary, case, timeout))
    once()
    return [once() for _ in range(runs)]


def judge(case, limits, got):
    """One row a metric: ok, OVER, MISSING for a ceiling with nothing to compare, or no ceiling."""
    rows = []
    for metric in METRICS[case]:
        value, limit = got.get(metric), limits.get(metric)
        if limit is None and value is None:
            continue
        verdict = "no ceiling" if limit is None else "MISSING" if value is None else "OVER" if value > limit["max"] else "ok"
        rows.append({"case": case, "metric": metric, "value": value, "limit": limit, "verdict": verdict})
    return rows


def show(rows):
    for r in rows:
        value = "-" if r["value"] is None else f"{r['value']:.2f}"
        most = "" if r["limit"] is None else f"max {r['limit']['max']:g} {r['limit']['basis']}"
        print(f"{r['case']:8}{r['metric']:24}{value:>10}  {most:18}{r['verdict']}")


def proposal(results, percent, runs, model):
    """Ceilings this far above the run, and never closer than 2 ms or 2 MB, for a person to review and commit."""
    note = f"{runs} runs on {datetime.date.today()}, plus {percent:g}%"
    notes = {"serve": f"{note}, {Path(model).resolve().name}"} if model else {}  # a profile is per checkpoint
    return {case: {m: {"max": math.ceil(max(v * (1 + percent / 100), v + 2) * 10) / 10, "basis": "measured", "note": notes.get(case, note)}
                   for m, v in got.items()} for case, got in results.items()}


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, epilog="Exit 0: every number is within its ceiling. 1: one is over. "
                                "2: something could not be measured or has no ceiling.")
    p.add_argument("binary", type=Path, help="tensorfold-native")
    p.add_argument("--model", help="a local checkpoint: also start a server on it, ask for one token and stop it")
    p.add_argument("--cases", help=f"comma-separated, from {', '.join(METRICS)} (default: all, serve only with --model)")
    p.add_argument("--runs", type=int, default=5, help="counted runs a case, after one uncounted (default 5)")
    p.add_argument("--timeout", type=float, default=600, help="seconds one run may take (default 600)")
    p.add_argument("--profile", default=f"{platform.system()}-{platform.machine()}".lower(), help="ceilings to use (default %(default)s)")
    p.add_argument("--budgets", type=Path, default=BUDGETS, help="the ceilings file (default tools/bench_startup_budgets.json)")
    p.add_argument("--propose", type=float, metavar="PERCENT", help="print ceilings this far above the run instead of judging it")
    p.add_argument("--output", type=Path, help="write every run and verdict to this new JSON file")
    args = p.parse_args(argv)
    args.no_serve = args.cases is None and args.model is None
    args.cases = args.cases.split(",") if args.cases is not None else [c for c in METRICS if c != "serve" or args.model is not None]
    if not args.cases or len(set(args.cases)) != len(args.cases) or not set(args.cases) <= set(METRICS):
        p.error(f"--cases takes each of {', '.join(METRICS)} at most once")
    if "serve" in args.cases and not (args.model and Path(args.model).exists()):
        p.error("serve needs --model with an existing local checkpoint")
    if args.cases != ["size"] and not hasattr(os, "wait4"):
        p.error("peak memory needs macOS or Linux; --cases size works everywhere")
    if args.runs < 1 or not 0 < args.timeout <= 3600 or (args.propose is not None and not 0 < args.propose <= 1000):
        p.error("--runs is at least 1, --timeout above 0 and at most 3600, --propose above 0 and at most 1000")
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        p.error(f"not an executable file: {args.binary}")
    if args.output is not None and (args.output.exists() or not args.output.parent.is_dir()):
        p.error("--output must be a new file in an existing folder")
    args.binary = args.binary.resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    limits = {}
    if args.propose is None:
        try:
            profiles = load_budgets(args.budgets)
        except (OSError, ValueError) as e:
            print(f"startup gate: {args.budgets}: {e}", file=sys.stderr)
            return 2
        limits = profiles.get(args.profile, {})
    results, runs, rows, unmeasured = {}, {}, [], []
    for case in args.cases:
        if args.propose is None and case not in limits:
            unmeasured.append(f"{case}: no ceilings in profile {args.profile}; --propose PERCENT prints some to review")
        try:
            runs[case] = measure(case, args.binary, args.model, args.runs, args.timeout)
        except (Unmeasured, OSError) as e:
            unmeasured.append(f"{case}: {e}")
            continue
        results[case] = combine(runs[case])
        rows += judge(case, limits.get(case, {}), results[case])
    if args.propose is None:
        print(f"startup gate: profile {args.profile}, median time and largest memory of {args.runs} runs a case")
        show(rows)
        if args.no_serve:
            print("serve   not run: no --model")
    else:
        print(json.dumps({args.profile: proposal(results, args.propose, args.runs, args.model)}, indent=2))
    over = [f"{r['case']} {r['metric']} {r['value']:.2f} > {r['limit']['max']:g} ({r['limit']['basis']}: {r['limit']['note']})"
            for r in rows if r["verdict"] == "OVER"]
    unmeasured += [f"{r['case']}: no {r['metric']} to compare" for r in rows if r["verdict"] == "MISSING"]
    code = 1 if over else 2 if unmeasured else 0
    if args.output is not None:
        result = {"profile": args.profile, "exit": code, "runs": runs, "rows": rows, "unmeasured": unmeasured}
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    for label, found in (("OVER BUDGET", over), ("NOT MEASURED", unmeasured)):
        for text in found:
            print(f"{label}: {text}", file=sys.stderr)
    if args.propose is None and code == 0:
        print("startup gate: PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
