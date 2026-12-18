"""Untrusted native diagnostics never become private receipt content."""
import argparse
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from ek_fixture import ek_cells, ek_parse, sample
import test_bench_ek_lifecycle as lifecycle
import ek_run

PRIVATE = ("/private/dummy-checkpoint/weights", "C:\\private\\dummy-bin.exe", "dummy-host.invalid", "dummy-api-key")
DIAGNOSTIC = " ".join(PRIVATE)
STARTUP = "Qwen4: MTP drafting is off (" + DIAGNOSTIC + "); copied drafts remain\n"
PROFILE = "[round-profile] n=1 rows=5 offers=4 kept=3 held=0.50 fwd=2.00 keep=0.10 absorb=0.25 hold=0.25\n"


class Privacy(unittest.TestCase):
    def assert_private_absent(self, text):
        for value in PRIVATE:
            for spelling in (value, json.dumps(value)[1:-1]):
                self.assertTrue(spelling not in text, "private diagnostic value persisted")

    def test_streamed_server_errors_are_safe_before_rows_are_written(self):
        for wire in [["data: " + json.dumps(dict(error=DIAGNOSTIC))],
                     ["data: " + json.dumps(dict(error=dict(message=DIAGNOSTIC)))]]:
            got = ek_cells.read_stream(wire)
            got.update(sent=9, finished=12, expected_tokens=6)
            self.assertTrue(got["error"])
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "rows.jsonl"
                ek_cells.write(dest, [ek_cells.row(dict(cell="gate"), 0, "json-4096", got)])
                self.assert_private_absent(dest.read_text())

    def fixture(self, tmp):
        root, env, _ = lifecycle.Lifecycle().fixture(tmp, "invalid")
        plan = "SERVER test 1 4096 mtp\nCELL test gate --batch 1 --context 4096 --draft off --label solo-plain"
        args = argparse.Namespace(out=root / "out", plan_text=plan, model=str(root), bin=str(root / "server"),
                                  prompts=root / "prompts.json", contexts="4096", long=4096, port="18610",
                                  drafter=None, reference=None)
        return root, env, args

    @unittest.skipUnless(os.name == "posix", "the CUDA campaign supervisor requires POSIX process groups")
    def test_invalid_executable_error_is_safe_in_campaign_summary_and_console(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env, args = self.fixture(tmp)
            Path(args.bin).write_bytes(b"invalid executable format\n")
            error = OSError(8, DIAGNOSTIC, args.bin)
            start = ek_run.Children.start
            def fail(children, argv, **kw):
                if argv[0] == args.bin:
                    raise error
                return start(children, argv, **kw)
            console = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ek_run.Children, "start", fail), redirect_stdout(console):
                self.assertEqual(ek_run.run(args, ek_run.Children()), 1)
            for name in ["campaign.json", "summary.json"]:
                text = (args.out / name).read_text()
                self.assert_private_absent(text)
                self.assertTrue(args.bin not in text, "absolute executable path persisted")
                self.assertIn("ENOEXEC", text)
            self.assert_private_absent(console.getvalue())

    def test_outer_error_formatter_never_prints_private_text(self):
        with mock.patch("sys.argv", ["ek_run.py", "--model", "m", "--bin", "b", "--plan-text", "p",
                                    "--contexts", "4096", "--port", "18610", "--long", "4096", "--out", "o"]):
            console = io.StringIO()
            with mock.patch.object(ek_run, "run", side_effect=OSError(8, DIAGNOSTIC)), redirect_stdout(console):
                self.assertEqual(ek_run.main(), 1)
            self.assert_private_absent(console.getvalue())
            self.assertIn("ENOEXEC", console.getvalue())

    @unittest.skipUnless(os.name == "posix", "the CUDA campaign supervisor requires POSIX process groups")
    def test_native_logs_and_sanitized_offsets_preserve_startup_and_cell_facts(self):
        cases = [(STARTUP, "Qwen4: MTP drafting is off; copied drafts remain", True, "copies only"),
                 ("serving " + DIAGNOSTIC + " (drafts: MTP + copies; context: 4096)",
                  "serving ek (drafts: MTP + copies;)", False, "MTP + copies"),
                 ("serving ek (drafts: DFlash2 (" + DIAGNOSTIC + ") + copies; context: 4096)",
                  "serving ek (drafts: DFlash2 + copies;)", False, "DFlash2 + copies")]
        for startup_text, canonical, off, drafter in cases:
            with self.subTest(drafter=drafter), tempfile.TemporaryDirectory() as tmp:
                self.check_native_capture(tmp, startup_text, canonical, off, drafter)

    def check_native_capture(self, tmp, startup_text, canonical, off, drafter):
        root, env, args = self.fixture(tmp)
        server = Path(args.bin)
        marker = root / "decode"
        server.write_text("#!" + os.sys.executable + "\nimport time\nfrom pathlib import Path\nprint(" +
                          repr(startup_text) + ", flush=True)\nwhile not Path(" + repr(str(marker)) +
                          ").exists(): time.sleep(.01)\nprint(" + repr(PROFILE + DIAGNOSTIC) +
                          ", flush=True)\ntime.sleep(30)\n")
        children = ek_run.Children()
        def command(argv, **kw):
            if argv[0] == "curl":
                until = time.monotonic() + 3
                while not (args.out / "test.log").stat().st_size and time.monotonic() < until:
                    children.check()
                    time.sleep(.01)
                kw["stdout"].write("200")
            elif any(str(x).endswith("ek_cells.py") for x in argv):
                row = sample(cell_id="c0000")
                ek_cells.write(args.out / "rows.jsonl", [row])
                marker.touch()
                until = time.monotonic() + 3
                while "[round-profile]" not in (args.out / "test.log").read_text() and time.monotonic() < until:
                    children.check()
                    time.sleep(.01)
            return 0
        console = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(children, "command", command), redirect_stdout(console):
            self.assertEqual(ek_run.run(args, children), 0)
        text = (args.out / "test.log").read_text()
        self.assert_private_absent(text)
        self.assertIn(canonical, text)
        manifest = json.loads((args.out / "campaign.json").read_text())
        startup = manifest["servers"][0]["startup_bytes"]
        self.assertEqual((args.out / "test.log").read_bytes()[:startup].decode().strip(),
                         canonical)
        doc = ek_parse.summarise(args.out, None, 0)
        cell = doc["cells"][0]
        self.assertEqual(cell["startup"]["mtp_off"], off)
        self.assertEqual(cell["startup"]["drafter_in_use"], drafter)
        self.assertFalse(cell["events"]["mtp_off"])
        self.assertEqual(cell["events"]["profiled_rounds"], 1)
        self.assert_private_absent(json.dumps(doc))


if __name__ == "__main__":
    unittest.main()
