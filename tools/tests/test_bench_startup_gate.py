"""The startup gate: no typo disables a ceiling, no missing number passes and no child is left running."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import bench_startup_gate as gate

PLANTED = dict.fromkeys(("TF_STARTUP_RECEIPT", "TENSORFOLD_API_KEY", "HF_TOKEN", "GLM_CHUNK", "XDG_CACHE_HOME", "SOME_LATER_SETTING"), "1")
FAKE = '''\
#!{python}
import json, os, signal, sys, time
mode = {mode!r}
leaked = sorted(k for k in os.environ if k in {planted!r} or k.startswith(("TENSORFOLD_", "TF_")))
seen = os.path.join(os.environ["HOME"], "seen")
if os.environ["HOME"] == {home!r} or os.path.exists(seen):
    sys.exit("not a fresh home")
open(seen, "w").close()
if sys.argv[1:] == ["--version"]:
    if leaked:
        sys.exit("leaked " + " ".join(leaked))
    if mode == "slow":
        time.sleep(0.4)
    if mode == "hang":
        time.sleep(60)
    print("some-other-program 1.0" if mode == "stranger" else "tensorfold-native 9.9.9")
    if mode == "crash":
        sys.exit(3)
elif sys.argv[1:] == ["--help"]:
    hog = bytearray(120_000_000 if mode == "hog" else 0)
    hog[::4096] = b"x" * len(hog[::4096])
    print("usage: tensorfold-native --version")
elif sys.argv[1] == "serve":
    from http.server import BaseHTTPRequestHandler
    from socketserver import TCPServer  # HTTPServer looks up the host's name first, which can take seconds
    with open({log!r}, "a") as log:
        seen = dict(pid=os.getpid(), argv=sys.argv[2:], env=leaked, trace=os.environ["TF_BOOT_TRACE"], gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
        print(json.dumps(seen), file=log)
    if mode == "refuse" and "--trace-boot" in sys.argv:
        sys.exit("tensorfold serve: error: unrecognized arguments: --trace-boot")
    def span(start, busy):
        return dict(start_ns=start, end_ns=start + busy, busy_ns=busy, calls=1, open=0)
    phases = dict.fromkeys({phases!r})
    phases.update(cli_parse=span(0, 1_000_000), weights_map=span(2_000_000, 7_000_000), server_bind=span(9_000_000, 500_000))
    record = dict(schema=1, event="ready", port=None, ready_ns=10_000_000, unattributed_ns=1_500_000, phases=phases)
    def emit(**change):
        text = json.dumps(dict(record, **change))
        if mode == "duplicate":
            text = text.replace('"ready_ns":', '"ready_ns": 12000000, "ready_ns":')
        sys.stderr.write("boot-trace " + text + "\\n")
        sys.stderr.flush()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(500 if mode == "broken" else 200)
            self.end_headers()
            if self.path == "/v1/completions" and asked["max_tokens"] == 1:
                emit(event="first_token", phases=dict(phases, first_token=span(20_000_000, 3_000_000)))
        def log_message(self, *args):
            pass
    server = TCPServer(("127.0.0.1", 0), Handler)
    print("an ordinary log line", file=sys.stderr, flush=True)
    if mode == "mute":
        time.sleep(60)
    if mode == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    emit(port=server.server_address[1])
    server.serve_forever()
'''


def limit(most, basis="measured"):
    return {"max": most, "basis": basis, "note": "a test"}


def loose():
    """Ceilings the fake server is far below."""
    command = {"wall_ms": limit(30_000), "peak_rss_mb": limit(4_000)}
    return {"size": {"file_mb": limit(1)}, "version": command, "help": dict(command),
            "serve": {"ready_ms": limit(11), "ready_rss_mb": limit(4_000), "peak_rss_mb": limit(4_000)}}


def span(busy, start=0):
    return {"start_ns": start, "end_ns": start + busy, "busy_ns": busy, "calls": 1, "open": 0}


def record(event="ready", **change):
    phases = dict.fromkeys(gate.PHASES)
    phases["cli_parse"] = span(2_000_000)
    if event == "first_token":
        phases["first_token"] = span(3_000_000, 20_000_000)
    return {"schema": 1, "event": event, "port": 8080 if event == "ready" else None, "ready_ns": 9_000_000,
            "unattributed_ns": 7_000_000, "phases": phases, **change}


def line(value):
    return gate.PREFIX + json.dumps(value).encode()


class Ceilings(unittest.TestCase):
    def load(self, profiles, top=()):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "budgets.json")
            path.write_text(json.dumps({"schema": 1, "profiles": profiles, **dict(top)}))
            return gate.load_budgets(path)

    def test_the_committed_file_is_valid_and_covers_the_model_free_cases(self):
        profile = gate.load_budgets(gate.BUDGETS)["darwin-arm64"]
        self.assertLessEqual({"size", "version", "help"}, set(profile))

    def test_a_typo_is_refused_instead_of_dropping_a_ceiling(self):
        self.assertEqual(self.load({"p": loose()}), {"p": loose()})
        def edit(case, metric, value):
            cases = loose()
            cases[case] = {**cases[case], metric: value}
            return cases
        bad = {
            "unknown case": {**loose(), "verison": {}},
            "unknown metric": edit("version", "wal_ms", limit(1)),
            "no required metric": {"serve": {"ready_ms": limit(1), "peak_rss_mb": limit(1)}},
            "empty case": {"help": {}},
            "empty profile": {},
            "no basis": edit("version", "wall_ms", {"max": 1, "note": "x"}),
            "unknown basis": edit("version", "wall_ms", limit(1, "guess")),
            "blank note": edit("version", "wall_ms", {**limit(1), "note": " "}),
            "extra key": edit("version", "wall_ms", {**limit(1), "maximum": 2}),
            **{f"max {v!r}": edit("version", "wall_ms", limit(v)) for v in (0, -1, True, "5", None, float("inf"), float("nan"))},
        }
        for name, profile in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.load({"p": loose(), "other": profile})
        for top in ({"schema": 2}, {"profiles": []}, {"extra": 1}):
            with self.subTest(top=top), self.assertRaises(ValueError):
                self.load({"p": loose()}, top)

    def test_a_repeated_key_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "budgets.json")
            path.write_text('{"schema": 1, "profiles": {"p": {"size": {"file_mb": {"max": 1, "max": 9, "basis": "target", "note": "x"}}}}}')
            with self.assertRaisesRegex(ValueError, "repeated"):
                gate.load_budgets(path)


class Judging(unittest.TestCase):
    def verdicts(self, limits, got):
        return {r["metric"]: r["verdict"] for r in gate.judge("serve", limits, got)}

    def test_a_ceiling_is_the_last_passing_value(self):
        self.assertEqual(self.verdicts({"ready_ms": limit(10)}, {"ready_ms": 10}), {"ready_ms": "ok"})
        self.assertEqual(self.verdicts({"ready_ms": limit(10)}, {"ready_ms": 10.001}), {"ready_ms": "OVER"})

    def test_a_ceiling_with_nothing_to_compare_is_missing_and_a_number_without_one_is_shown(self):
        self.assertEqual(self.verdicts({"kv_pool_alloc_ms": limit(10)}, {"ready_ms": 5}),
                         {"ready_ms": "no ceiling", "kv_pool_alloc_ms": "MISSING"})

    def test_times_are_medians_memory_is_the_largest_and_a_metric_one_run_lacks_is_dropped(self):
        runs = [{"wall_ms": 1, "peak_rss_mb": 5, "ready_ms": 1}, {"wall_ms": 90, "peak_rss_mb": 7}, {"wall_ms": 3, "peak_rss_mb": 6, "ready_ms": 1}]
        self.assertEqual(gate.combine(runs), {"wall_ms": 3, "peak_rss_mb": 7})

    def test_a_proposal_keeps_room_above_tiny_numbers_and_loads_as_ceilings(self):
        got = gate.proposal({"serve": {"cli_parse_ms": 0.1, "ready_ms": 100.0, "ready_rss_mb": 50.0, "peak_rss_mb": 60.0}}, 20, 5, "/models/tiny")
        self.assertEqual({m: v["max"] for m, v in got["serve"].items()},
                         {"cli_parse_ms": 2.1, "ready_ms": 120.0, "ready_rss_mb": 60.0, "peak_rss_mb": 72.0})
        self.assertIn("tiny", got["serve"]["ready_ms"]["note"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "budgets.json")
            path.write_text(json.dumps({"schema": 1, "profiles": {"p": got}}))
            self.assertEqual(gate.load_budgets(path), {"p": got})


class Records(unittest.TestCase):
    def test_the_gate_and_the_recorder_name_the_same_phases_fields_and_schema(self):
        source = (ROOT / "zig/src/core/boot_profile.zig").read_text(encoding="utf-8")
        phases = re.search(r"pub const Phase = enum \{ (.*?) \};", source).group(1).split(", ")
        self.assertEqual(tuple(phases), gate.PHASES)
        self.assertEqual(int(re.search(r"pub const schema = (\d+);", source).group(1)), gate.TRACE_SCHEMA)
        written = source[source.index("pub fn json("):source.index("fn ms(")]
        keys = re.findall(r'\\"(\w+)\\"', written)
        self.assertEqual(keys, ["schema", "event", "port", "ready_ns", "unattributed_ns", "phases", *gate.SPAN])
        printer = (ROOT / "zig/src/server/boot_trace.zig").read_text(encoding="utf-8")
        self.assertIn(f'"{gate.PREFIX.decode()}{{s}}\\n"', printer)

    def test_only_the_asked_event_is_returned_and_ordinary_lines_are_skipped(self):
        self.assertIsNone(gate.trace_record(b"[tensorfold] serving", "ready"))
        self.assertIsNone(gate.trace_record(line(record("first_token")), "ready"))
        self.assertEqual(gate.trace_record(line(record()), "ready"), record())

    def test_a_record_the_gate_cannot_read_is_not_measured(self):
        missing = {k: v for k, v in record()["phases"].items() if k != "weights_map"}
        for bad in (record(schema=2), record(phases=missing), record(ready_ns=-1), record(ready_ns=1.5), record(port=None),
                    record(port=0), record(phases=None), record(phases=dict(record()["phases"], cli_parse={"busy_ns": 1})), []):
            with self.subTest(bad=bad), self.assertRaises(gate.Unmeasured):
                gate.trace_record(line(bad), "ready")
        for payload in (b'{"schema": 1', b'[' * 2000 + b']' * 2000):
            with self.subTest(prefix=payload[:10]), self.assertRaises(gate.Unmeasured):
                gate.trace_record(gate.PREFIX + payload, "ready")

    def test_repeated_phase_names_and_timing_fields_are_ambiguous(self):
        for key, value in ((b'"cli_parse":', b'null'), (b'"busy_ns":', b'12000000')):
            with self.subTest(key=key), self.assertRaises(gate.Unmeasured):
                gate.trace_record(line(record()).replace(key, key + value + b',' + key), "ready")

    def test_the_record_and_its_counters_have_the_writers_types_and_ranges(self):
        for change in (dict(phases=list(gate.PHASES)), dict(schema=True), dict(schema=1.0), dict(extra=0),
                       dict(event="other"), dict(ready_ns=1 << 64), dict(unattributed_ns=9_000_001)):
            with self.subTest(change=change), self.assertRaises(gate.Unmeasured):
                gate.trace_record(line(record(**change)), "ready")
        for change in (dict(extra=0), dict(open=False), dict(calls=0), dict(calls=1 << 32), dict(open=2),
                       dict(start_ns=2_000_001), dict(busy_ns=2_000_001), dict(busy_ns=0), dict(open=1),
                       dict(start_ns=8_000_000, end_ns=10_000_000)):
            sample = record()
            sample["phases"]["cli_parse"].update(change)
            with self.subTest(change=change), self.assertRaises(gate.Unmeasured):
                gate.trace_record(line(sample), "ready")

    def test_first_token_has_a_null_port_and_one_finished_span(self):
        token = record("first_token")
        for sample in (dict(token, port=8080), {k: v for k, v in token.items() if k != "port"}):
            with self.subTest(port=sample.get("port", "missing")), self.assertRaises(gate.Unmeasured):
                gate.trace_record(line(sample), "first_token")
        for timing in (None, dict(span(0), calls=2), dict(span(0), open=1)):
            token["phases"]["first_token"] = timing
            with self.subTest(timing=timing), self.assertRaises(gate.Unmeasured):
                gate.trace_record(line(token), "first_token")

    def test_overlapping_repeated_and_still_open_phases_and_an_early_token_are_measurable(self):
        sample = record(unattributed_ns=1_000_000)
        phases = sample["phases"]
        phases["weights_map"] = dict(span(7_000_000, 1_000_000), end_ns=9_000_000, calls=3, open=2)
        phases["first_token"] = span(0, 9_000_000)
        self.assertEqual(gate.trace_record(line(sample), "ready"), sample)

    def test_a_phase_that_never_ran_has_no_number(self):
        token = record("first_token")
        got = gate.serve_metrics(record(), token, 12.0, 40.0, 50.0)
        self.assertEqual(got, {"launch_ms": 12.0, "ready_ms": 9.0, "ready_rss_mb": 40.0, "peak_rss_mb": 50.0, "before_main_ms": 3.0,
                               "cli_parse_ms": 2.0, "first_token_ms": 3.0, "other_ms": 7.0})
        self.assertLessEqual(set(got), set(gate.METRICS["serve"]))


@unittest.skipUnless(hasattr(os, "wait4"), "peak memory needs os.wait4")
class Runs(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        self.log = self.dir / "serves"
        self.model = self.dir / "tiny-model"
        self.model.mkdir()

    def fake(self, mode="ok"):
        path = self.dir / f"fake-{mode}"
        path.write_text(FAKE.format(python=sys.executable, mode=mode, home=os.environ.get("HOME", ""), log=str(self.log),
                                    phases=gate.PHASES, planted=tuple(PLANTED)))
        path.chmod(0o755)
        return path

    def run_gate(self, binary, *flags, limits=None, runs="1"):
        budgets = self.dir / "budgets.json"
        budgets.write_text(json.dumps({"schema": 1, "profiles": {"p": loose() if limits is None else limits}}))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = gate.main([str(binary), "--profile", "p", "--budgets", str(budgets), "--runs", runs, *flags])
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def run_script(self, binary, case, limits):
        """The gate as its own small process: on Linux a child's peak memory is never below its launcher's."""
        budgets = self.dir / "script.json"
        budgets.write_text(json.dumps({"schema": 1, "profiles": {"p": limits}}))
        argv = [sys.executable, str(ROOT / "tools/bench_startup_gate.py"), str(binary), "--profile", "p", "--budgets", str(budgets)]
        got = subprocess.run([*argv, "--runs", "1", "--cases", case], capture_output=True, text=True, timeout=60, check=False)
        return got.returncode, got.stdout, got.stderr

    def serves(self):
        return [json.loads(text) for text in self.log.read_text().splitlines()]

    def assert_stopped(self):
        for run in self.serves():
            with self.assertRaises(ProcessLookupError):
                os.kill(run["pid"], 0)

    def test_every_case_within_its_ceilings_passes(self):
        output = self.dir / "result.json"
        with mock.patch.dict(os.environ, {**PLANTED, "CUDA_VISIBLE_DEVICES": "3"}):
            code, out, err = self.run_gate(self.fake(), "--model", str(self.model), "--output", str(output), runs="2")
        self.assertEqual((code, err), (0, ""), out)
        self.assertIn("startup gate: PASS", out)
        saved = json.loads(output.read_text())
        self.assertEqual({case: len(runs) for case, runs in saved["runs"].items()}, {"size": 1, "version": 2, "help": 2, "serve": 2})
        serve = saved["runs"]["serve"][0]
        self.assertEqual((serve["ready_ms"], serve["weights_map_ms"], serve["first_token_ms"]), (10.0, 7.0, 3.0))
        self.assertGreater(serve["launch_ms"], 10.0)
        self.assertGreater(serve["ready_rss_mb"], 1)
        self.assertLess(serve["ready_rss_mb"], 110)
        started = self.serves()
        self.assertEqual(len(started), 3)  # one uncounted
        self.assertEqual(started[0]["argv"][0], str(self.model))
        self.assertEqual((started[0]["env"], started[0]["trace"], started[0]["gpu"]), (["TENSORFOLD_NO_LIVE", "TF_BOOT_TRACE"], "json", "3"))
        self.assert_stopped()

    def test_each_kind_of_regression_fails_with_exit_1(self):
        tight = loose()
        tight["size"] = {"file_mb": limit(0.001)}
        slow, long = loose(), loose()
        slow["version"]["wall_ms"] = limit(350)
        long["serve"] = {**long["serve"], "weights_map_ms": limit(6.9)}
        serve = ("--model", str(self.model))
        for mode, case, limits, flags, said in (("ok", "size", tight, (), "size file_mb"),
                                                ("slow", "version", slow, (), "version wall_ms"),
                                                ("ok", "serve", long, serve, "serve weights_map_ms 7.00 > 6.9")):
            with self.subTest(case=case):
                code, out, err = self.run_gate(self.fake(mode), "--cases", case, *flags, limits=limits)
                self.assertEqual(code, 1, out + err)
                self.assertIn(f"OVER BUDGET: {said}", err)
                self.assertNotIn("PASS", out)

    def test_the_script_s_exit_code_is_the_verdict_and_its_memory_is_in_megabytes(self):
        limits = loose()
        limits["help"]["peak_rss_mb"] = limit(110)
        code, out, err = self.run_script(self.fake("hog"), "help", limits)
        self.assertEqual((code, "OVER BUDGET: help peak_rss_mb" in err), (1, True), out + err)
        code, out, err = self.run_script(self.fake(), "help", limits)
        self.assertEqual((code, err), (0, ""), out)

    def test_what_cannot_be_measured_exits_2_and_never_passes(self):
        serve = ("--cases", "serve", "--model", str(self.model))
        unrun = loose()
        unrun["serve"] = {**unrun["serve"], "kv_pool_alloc_ms": limit(5)}
        for mode, flags, limits, said in (("crash", ("--cases", "version"), None, "exit 3"),
                                          ("stranger", ("--cases", "version"), None, "some-other-program"),
                                          ("refuse", serve, None, "unrecognized arguments: --trace-boot"),
                                          ("broken", serve, None, "HTTP 500"),
                                          ("duplicate", serve, None, "a boot trace"),
                                          ("ok", serve, unrun, "no kv_pool_alloc_ms to compare"),
                                          ("ok", serve, {"size": loose()["size"]}, "no ceilings in profile p")):
            with self.subTest(mode=mode, said=said):
                code, out, err = self.run_gate(self.fake(mode), *flags, limits=limits)
                self.assertEqual(code, 2, out + err)
                self.assertIn("NOT MEASURED: ", err)
                self.assertIn(said, err)
                self.assertNotIn("PASS", out)
        self.assert_stopped()

    def test_a_hung_run_is_stopped_at_the_timeout(self):
        started = time.monotonic()
        code, _, err = self.run_gate(self.fake("hang"), "--cases", "version", "--timeout", "0.5")
        self.assertEqual((code, "still running after 0.5 s" in err), (2, True), err)
        code, _, err = self.run_gate(self.fake("mute"), "--cases", "serve", "--model", str(self.model), "--timeout", "1")
        self.assertEqual((code, "no ready record in time" in err), (2, True), err)
        with mock.patch.object(gate, "STOP_SECONDS", 0.5):
            code, _, err = self.run_gate(self.fake("stubborn"), "--cases", "serve", "--model", str(self.model))
        self.assertEqual((code, "still running after 0.5 s" in err), (2, True), err)
        self.assertLess(time.monotonic() - started, 30)
        self.assert_stopped()

    def test_over_budget_wins_over_not_measured(self):
        limits = loose()
        limits["size"] = {"file_mb": limit(0.001)}
        code, _, err = self.run_gate(self.fake("crash"), "--cases", "size,version", limits=limits)
        self.assertEqual(code, 1)
        self.assertIn("OVER BUDGET: size", err)
        self.assertIn("NOT MEASURED: version", err)

    def test_without_a_model_the_output_says_serve_was_not_run(self):
        code, out, _ = self.run_gate(self.fake())
        self.assertEqual(code, 0)
        self.assertIn("serve   not run: no --model", out)

    def test_a_proposal_prints_ceilings_and_judges_nothing(self):
        code, out, err = self.run_gate(self.fake(), "--propose", "20", "--model", str(self.model), limits={"size": {"file_mb": limit(0.001)}})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(set(json.loads(out)["p"]), {"size", "version", "help", "serve"})

    def test_bad_arguments_are_refused_before_anything_runs(self):
        fake = self.fake()
        used = self.dir / "used.json"
        used.write_text("{}")
        plain = self.dir / "plain"
        plain.write_text("not executable")
        for binary, flags in ((fake, ("--cases", "serve")), (fake, ("--model", "")), (fake, ("--model", str(self.dir / "absent"))),
                              (fake, ("--cases", "sise")), (fake, ("--cases", "size,size")), (fake, ("--cases", "")), (fake, ("--runs", "0")),
                              (fake, ("--timeout", "nan")), (fake, ("--propose", "-5")), (fake, ("--output", str(used))),
                              (fake, ("--output", str(self.dir / "absent" / "result.json"))),
                              (plain, ()), (self.dir / "absent", ())):
            with self.subTest(binary=binary.name, flags=flags):
                self.assertEqual(self.run_gate(binary, *flags)[0], 2)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
