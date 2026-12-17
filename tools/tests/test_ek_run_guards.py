"""Regression tests for preflight, drafter, health cleanup, and atomic save guards in tools/boxq/ek_run.py."""
import argparse
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "boxq"))
import ek_prompts
import ek_run


def _write_prompts(path: Path):
    prompts = {
        f"{kind}-{ctx}": {"ids": [1, 2], "sha256": ek_prompts.digest([1, 2])}
        for kind in ("json", "code", "prose", "recall")
        for ctx in (4096, 32768)
    }
    prompts.update(
        tool={"ids": [1, 2], "sha256": ek_prompts.digest([1, 2])},
        **{"admit-16384": {"ids": [1, 2], "sha256": ek_prompts.digest([1, 2])}},
    )
    path.write_text(json.dumps({"schema": 1, "generate": 6, "prompts": prompts}))


class EkRunGuardsTests(unittest.TestCase):
    def _make_args(self, root: Path, **overrides):
        prompts = root / "prompts.json"
        _write_prompts(prompts)
        server_bin = root / "server"
        server_bin.write_bytes(b"stub-server-binary\n")
        plan = "SERVER test 1 4096 mtp\nCELL test gate --batch 1 --context 4096 --draft off --label solo-plain"
        defaults = {
            "out": root / "out",
            "plan_text": plan,
            "model": str(root),
            "bin": str(server_bin),
            "prompts": prompts,
            "contexts": "4096",
            "long": 4096,
            "port": "18610",
            "drafter": None,
            "reference": None,
            "engine_src": None,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_refuses_bad_port_long_contexts_and_missing_model_before_launch(self):
        cases = (
            ("port", "0", "port must be an integer in 1..65535"),
            ("port", "65536", "port must be an integer in 1..65535"),
            ("port", "018610", "port must be an integer in 1..65535"),
            ("port", "18610/evil", "port must be an integer in 1..65535"),
            ("long", 0, "--long must be a positive integer"),
            ("long", -4096, "--long must be a positive integer"),
            ("contexts", "4096,0", "contexts must be positive integers"),
            ("contexts", "abc", "contexts must be positive integers"),
        )
        env = {"EK_HEAD": "a" * 40, "EK_GPU": "0"}
        for field, value, expected in cases:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = self._make_args(root, **{field: value})
                out = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                    ek_run.Children, "start"
                ) as start_mock, redirect_stdout(out):
                    code = ek_run.run(args, ek_run.Children())
                self.assertEqual(code, 1)
                start_mock.assert_not_called()
                summary = json.loads((args.out / "summary.json").read_text())
                self.assertEqual(summary["reason"], expected)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._make_args(root, model=str(root / "missing-model"))
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                ek_run.Children, "start"
            ) as start_mock, redirect_stdout(out):
                code = ek_run.run(args, ek_run.Children())
            self.assertEqual(code, 1)
            start_mock.assert_not_called()
            summary = json.loads((args.out / "summary.json").read_text())
            self.assertEqual(summary["reason"], "model directory does not exist")

    def test_refuses_dflash2_plan_without_drafter_before_launch(self):
        env = {"EK_HEAD": "b" * 40, "EK_GPU": "0"}
        plan = "SERVER test 1 4096 dflash2\nCELL test gate --batch 1 --context 4096 --draft on --label solo-dflash"
        for label, overrides in (
            ("explicit-prompts", {"drafter": None}),
            ("auto-pin-no-prompts", {"prompts": None, "drafter": None}),
            ("auto-pin-blank-drafter", {"prompts": None, "drafter": "   "}),
        ):
            with self.subTest(route=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = self._make_args(root, plan_text=plan, **overrides)
                out = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                    ek_run.Children, "start"
                ) as start_mock, redirect_stdout(out):
                    code = ek_run.run(args, ek_run.Children())
                self.assertEqual(code, 1)
                start_mock.assert_not_called()
                summary = json.loads((args.out / "summary.json").read_text())
                self.assertEqual(summary["reason"], "--drafter is required when the plan uses dflash2")

    def test_save_rejects_non_finite_json_and_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            existing = '{"schema": 2}\n'
            (out / "campaign.json").write_text(existing, encoding="utf-8")
            with self.assertRaises(ValueError):
                ek_run.save(out, {"bad": float("nan")})
            self.assertEqual((out / "campaign.json").read_text(encoding="utf-8"), existing)
            self.assertEqual(list(out.glob(".campaign*")), [])

    def test_health_probe_cleans_dot_health_and_requires_zero_curl_exit(self):
        class FakeProcess:
            def __init__(self, exit_after_polls=None, exit_code=1):
                self.pid = 4242
                self.polls = 0
                self.exit_after_polls = exit_after_polls
                self.exit_code = exit_code
                self.returncode = None

            def poll(self):
                self.polls += 1
                if self.exit_after_polls is not None and self.polls >= self.exit_after_polls:
                    self.returncode = self.exit_code
                return self.returncode

        class FakeChildren(ek_run.Children):
            def __init__(self, curl_codes, proc):
                super().__init__()
                self.curl_codes = list(curl_codes)
                self.curl_calls = 0
                self.proc = proc
                self.stopped = False

            def start(self, argv, **kw):
                return FakeProcess(exit_after_polls=1, exit_code=0)

            def capture(self, argv, path, append=False, **kw):
                Path(path).touch()
                if argv and argv[0] == "nvidia-smi":
                    return FakeProcess(exit_after_polls=1, exit_code=0)
                return self.proc

            def command(self, argv, **kw):
                stdout = kw.get("stdout")
                if argv and argv[0] == "curl":
                    self.curl_calls += 1
                    if stdout is not None:
                        stdout.write("200")
                        stdout.flush()
                    return self.curl_codes.pop(0) if self.curl_codes else 28
                return 0

            def stop(self, processes=None):
                self.stopped = True

        env = {"EK_HEAD": "c" * 40, "EK_GPU": "0"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._make_args(root)
            children = FakeChildren([28, 0], FakeProcess())
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                ek_run.time, "sleep"
            ), mock.patch.object(
                ek_run.subprocess, "Popen", side_effect=AssertionError("unexpected subprocess")
            ), redirect_stdout(io.StringIO()):
                code = ek_run.run(args, children)
            self.assertEqual(code, 0)
            self.assertEqual(children.curl_calls, 2)
            self.assertTrue(children.stopped)
            self.assertFalse((args.out / ".health").exists())
            manifest = json.loads((args.out / "campaign.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["servers"][0]["status"], "ready")
            self.assertEqual(manifest["cells"][0]["status"], "complete")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._make_args(root)
            children = FakeChildren([7], FakeProcess(exit_after_polls=2))
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                ek_run.time, "sleep"
            ), mock.patch.object(
                ek_run.subprocess, "Popen", side_effect=AssertionError("unexpected subprocess")
            ), redirect_stdout(io.StringIO()):
                code = ek_run.run(args, children)
            self.assertEqual(code, 0)
            self.assertEqual(children.curl_calls, 1)
            self.assertTrue(children.stopped)
            self.assertFalse((args.out / ".health").exists())
            manifest = json.loads((args.out / "campaign.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["servers"][0]["status"], "startup_failed")
            self.assertEqual(manifest["cells"][0]["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
