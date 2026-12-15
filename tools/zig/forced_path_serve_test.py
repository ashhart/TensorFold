"""Host tests for forced-path device orchestration without a device or server."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import forced_path_serve as sweep


SHA = hashlib.sha256(b"4,7").hexdigest()

def reply(ids: list[int]) -> dict:
    return {"ids": ids, "sha256": SHA}


class SweepTest(unittest.TestCase):
    def setUp(self) -> None:
        port = patch.object(sweep, "free_port", return_value=18080)
        port.start()
        self.addCleanup(port.stop)

    def test_sampling_arm_uses_its_matched_reference(self) -> None:
        switches = [{"family": "inkling2", "backend": "metal", "name": "DRAW_MODE",
                     "alternatives": [{"value": "full", "baseline": {"value": "full", "reference": True}}]}]
        calls = []
        def visit(switch, case):
            calls.append(case)
            return reply([9] if case.get("value") == "full" else [1])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, sweep.run_switches(switches, visit))
        self.assertEqual([{"value": "full", "reference": True},
                          {"value": "full", "baseline": {"value": "full", "reference": True}}], calls)

    def test_changed_kernel_output_fails_even_when_top_tokens_match(self) -> None:
        switch = {"family": "qwen35", "backend": "vulkan", "name": "PROJECT_TILED"}
        base = {**reply([4, 7]), "witness": "a" * 64}
        other = {**reply([4, 7]), "witness": "b" * 64}
        line, ok = sweep.result_line(switch, {"value": "projectTiled"}, base, other)
        self.assertFalse(ok)
        self.assertIn("kernel output", line)

    def test_cache_policy_rows_require_real_pressure_and_equal_tokens(self) -> None:
        document = json.loads((Path(__file__).parent / "forced_path_qwen35.json").read_text())
        for name in ["TF_CACHE_EVICT", "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", "TF_QWEN_REQUEST_STARTS"]:
            switch = next(x for x in document["switches"] if x["name"] == name)
            self.assertEqual("cache-victims", switch["requires"]["scenario"])
            self.assertTrue(all(c.get("expect", "equal") == "equal" for c in switch["alternatives"]))

    def test_first_difference_includes_suffix_and_exact_ids(self) -> None:
        self.assertIsNone(sweep.first_difference([4, 5], [4, 5]))
        self.assertEqual(1, sweep.first_difference([4, 5], [4, 7]))
        self.assertEqual(2, sweep.first_difference([4, 5], [4, 5, 9]))
        switch = {"family": "qwen35", "backend": "cuda", "name": "TF_TEST"}
        line, ok = sweep.result_line(switch, {"value": "1"}, reply([4, 5]), reply([4, 7]))
        self.assertFalse(ok)
        self.assertIn("DIFFERENT first=1 default=5 alternative=7 UNEXPECTED", line)

    def test_every_alternative_runs_with_clean_forced_environment(self) -> None:
        switches = [
            {"family": "qwen35", "backend": "cuda", "name": "TF_KEEP", "alternatives": [{"value": "1"}]},
            {"family": "qwen35", "backend": "cuda", "name": "TF_BAD", "alternatives": [{"value": "1"}]},
            {"family": "qwen35", "backend": "cuda", "name": "TF_DRAFTS",
             "alternatives": [{"value": "2", "expect": "different", "reason": "documented draft"}]},
        ]
        calls = []

        def visit(switch: dict, case: dict) -> dict:
            calls.append((switch.get("name"), case.get("value")))
            if case.get("value") is None or switch["name"] == "TF_KEEP":
                return reply([1, 2, 3])
            return reply([1, 9, 3])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = sweep.run_switches(switches, visit)
        self.assertEqual(1, status)
        self.assertEqual([("TF_KEEP", None), ("TF_KEEP", "1"), ("TF_BAD", None), ("TF_BAD", "1"),
                          ("TF_DRAFTS", None), ("TF_DRAFTS", "2")], calls)
        self.assertIn("TF_BAD=1 DIFFERENT first=1 default=2 alternative=9 UNEXPECTED", output.getvalue())
        self.assertIn("TF_DRAFTS=2 DIFFERENT first=1 default=2 alternative=9 expected=documented draft", output.getvalue())
        self.assertIn("3 alternatives, 1 failures", output.getvalue())

    def test_documented_difference_must_actually_differ(self) -> None:
        switches = [{"family": "inkling2", "backend": "metal", "name": "TF_DRAFTS",
                     "alternatives": [{"value": "2", "expect": "different", "reason": "documented"}]}]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = sweep.run_switches(switches, lambda switch, case: reply([7]))
        self.assertEqual(1, status)
        self.assertIn("equal UNEXPECTED: documented difference absent", output.getvalue())

    def test_default_failure_does_not_hide_switch_rows(self) -> None:
        switches = [{"family": "qwen35", "backend": "cuda", "name": name, "alternatives": [{"value": "1"}]}
                    for name in ("TF_A", "TF_B")]

        def unavailable(switch: dict, case: dict) -> dict:
            raise RuntimeError("no device")

        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = sweep.run_switches(switches, unavailable)
        self.assertEqual(1, status)
        self.assertEqual(2, output.getvalue().count("DIFFERENT first=unavailable error=default: no device"))

    def test_case_environment_drops_unrelated_switches(self) -> None:
        case = {"value": "1"}
        with patch.dict(os.environ, {"TF_OTHER": "stray", "USER": "test"}, clear=True):
            env = sweep.forced_environment(case, {"name": "TF_CASE"})
        self.assertEqual("1", env["TF_CASE"])
        self.assertNotIn("TF_OTHER", env)
        self.assertEqual("test", env["USER"])

    def test_unset_alternative_removes_the_switch(self) -> None:
        with patch.dict(os.environ, {"TF_CASE": "1"}, clear=True):
            env = sweep.forced_environment({"value": None}, {"name": "TF_CASE"})
        self.assertNotIn("TF_CASE", env)

    def test_native_reply_requires_token_ids_not_text_alone(self) -> None:
        native = {"tensorfold": {"token_ids": [4, 7], "token_sha256": SHA}, "usage": {"completion_tokens": 2}}
        self.assertEqual([4, 7], sweep.parse_reply(native)["ids"])
        mismatched = json.loads(json.dumps(native))
        mismatched["tensorfold"]["token_sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            sweep.parse_reply(mismatched)
        native["tensorfold"].pop("token_ids")
        with self.assertRaisesRegex(RuntimeError, "invalid native token reply"):
            sweep.parse_reply(native)

    def test_table_requires_reason_for_token_difference(self) -> None:
        document = {"version": 1, "switches": [{"family": "qwen35", "backend": "cuda", "name": "TF_X",
                    "backends": ["cuda"], "alternatives": [{"value": "1", "expect": "different"}]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.json"
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "without a reason"):
                sweep.selected_switches(path, "qwen35", "cuda")
            with self.assertRaisesRegex(ValueError, "no qwen35 switches"):
                sweep.selected_switches(path, "qwen35", "metal")


    def test_prerequisites_match_each_selectors_baseline(self) -> None:
        switches = [{"family": "qwen35", "backend": "cuda", "name": "TF_X",
                     "requires": {"request": {"seed": 9}, "args": ["--fixed"], "env": {"TF_X": "0", "FIXTURE": "yes"}},
                     "alternatives": [{"value": "1", "request": {"top_k": 1}, "args": ["--forced"]}]}]
        calls = []
        def visit(switch: dict, case: dict) -> dict:
            calls.append(case)
            return reply([4])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, sweep.run_switches(switches, visit))
        self.assertEqual({"request": {"seed": 9}, "args": ["--fixed"], "env": {"TF_X": "0", "FIXTURE": "yes"}}, calls[0])
        self.assertEqual({"value": "1", "request": {"seed": 9, "top_k": 1},
                          "args": ["--fixed", "--forced"], "env": {"TF_X": "0", "FIXTURE": "yes"}}, calls[1])
        with patch.dict(os.environ, {}, clear=True):
            env = sweep.forced_environment(calls[1], switches[0])
        self.assertEqual(("1", "yes"), (env["TF_X"], env["FIXTURE"]))

    def test_generated_scrub_and_family_forcing_do_not_fake_an_environment_switch(self) -> None:
        with patch.dict(os.environ, {"GLM_TEST": "stray", "USER": "test"}, clear=True):
            env = sweep.forced_environment({"value": "decode"},
                {"name": "inkling2.attention", "kind": "family", "scrub_env": ["GLM_TEST"]})
        self.assertNotIn("GLM_TEST", env)
        self.assertNotIn("inkling2.attention", env)
        self.assertEqual("test", env["USER"])
        lenient_env = sweep.forced_environment({"value": "narrow"}, {"kind": "lenient", "name": "TF_RAW"})
        self.assertEqual("narrow", lenient_env["TF_RAW"])

    def test_family_selector_without_real_server_forcing_is_rejected(self) -> None:
        document = {"version": 1, "switches": [{"family": "inkling2", "name": "attention.decode",
                    "kind": "family", "backends": ["metal"], "alternatives": [{"value": "decode_gqa"}]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.json"
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "no real server forcing"):
                sweep.selected_switches(path, "inkling2", "metal")
            selected = sweep.selected_switches(path, "inkling2", "metal", direct=True)
            self.assertTrue(selected[0]["direct"])

    def test_direct_runner_requires_matching_real_dispatch_receipt(self) -> None:
        args = sweep.arguments(["--family", "inkling2", "--backend", "metal", "--checkpoint", "model",
                                "--device-root", "device-runner"])
        switch = {"family": "inkling2", "name": "attention.decode", "backend": "metal", "kind": "family",
                  "default": "decode", "direct": True}
        native = {"tensorfold": {"token_ids": [4, 7], "token_sha256": SHA, "forced_switch": "attention.decode",
                  "forced_value": "decode", "dispatch": "decode"}, "usage": {"completion_tokens": 2}}
        result = sweep.subprocess.CompletedProcess([], 0, stdout=json.dumps(native) + "\n", stderr="")
        with patch.object(sweep.subprocess, "run", return_value=result) as run:
            self.assertEqual([4, 7], sweep.DirectRunner(args).call(switch, {})["ids"])
        command = run.call_args.args[0]
        self.assertIn("--max-tokens", command)
        self.assertNotIn("--value", command)
        self.assertEqual("device-runner", command[0])
        mismatched = json.loads(json.dumps(native))
        mismatched["tensorfold"]["forced_value"] = "decode_gqa"
        bad_result = sweep.subprocess.CompletedProcess([], 0, stdout=json.dumps(mismatched) + "\n", stderr="")
        with patch.object(sweep.subprocess, "run", return_value=bad_result):
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                sweep.DirectRunner(args).call(switch, {})
        unset_native = json.loads(json.dumps(native))
        unset_native["tensorfold"]["forced_value"] = None
        unset_native["tensorfold"]["dispatch"] = "decode_gqa"
        unset_result = sweep.subprocess.CompletedProcess([], 0, stdout=json.dumps(unset_native) + "\n", stderr="")
        with patch.object(sweep.subprocess, "run", return_value=unset_result) as unset_run:
            sweep.DirectRunner(args).call(switch, {"value": None})
        self.assertIn("--unset", unset_run.call_args.args[0])

    def test_table_selection_binds_the_requested_backend(self) -> None:
        document = {"version": 1, "switches": [
            {"family": "qwen35", "name": "TF_CUDA", "backends": ["cuda"], "alternatives": [{"value": "1"}]},
            {"family": "qwen35", "name": "TF_METAL", "backends": ["metal"], "alternatives": [{"value": "1"}]},
        ]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.json"
            path.write_text(json.dumps(document))
            selected = sweep.selected_switches(path, "qwen35", "cuda")
        self.assertEqual([("TF_CUDA", "cuda")], [(row["name"], row["backend"]) for row in selected])

if __name__ == "__main__":
    unittest.main()


class Tfq6ReferenceTest(unittest.TestCase):
    def test_cuda_tfq6_matches_its_checkpoint_reference_without_altering_metal(self):
        table = Path(__file__).resolve().parents[2] / "zig/tests/fixtures/forced-path-sweep.json"
        results = {}
        for backend in ("cuda", "metal"):
            switches = sweep.selected_switches(table, "inkling2", backend, True)
            switch = next(row for row in switches if row["name"] == "INKLING2_EXPERT_PRECISION")
            case = next(row for row in switch["alternatives"] if row["value"] == "tfq6")
            results[backend] = case
        self.assertEqual(results["cuda"]["expect"], "equal")
        self.assertEqual(results["cuda"]["baseline"], {"value": "tfq6", "reference": True})
        self.assertEqual(results["metal"]["expect"], "different")
        switch = {"family": "inkling2", "backend": "cuda", "name": "INKLING2_EXPERT_PRECISION"}
        good = {**reply([4, 7]), "witness": "abc"}
        self.assertTrue(sweep.result_line(switch, results["cuda"], good, good)[1])
        self.assertFalse(sweep.result_line(switch, results["cuda"], good, {**good, "witness": "bad"})[1])
