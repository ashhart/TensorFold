"""Focused regression tests for bench_warm_turns streaming, comparison, and CLI guards."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_warm_turns as bwt  # noqa: E402


class FakeResponse:
    def __init__(self, payload):
        self._lines = payload if isinstance(payload, list) else [payload]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self):
        return b"".join(self._lines)


class BenchWarmTurnsTests(unittest.TestCase):
    def test_stream_chat_handles_null_choices_and_rejects_error_or_malformed_events(self):
        good_stream = [
            b'data: {"choices": null, "usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}}\n',
            b'data: {"choices": [{"delta": {"content": "READY"}, "finish_reason": "stop"}], '
            b'"tensorfold": {"token_sha256": "' + b"a" * 64 + b'"}}\n',
            b"data: [DONE]\n",
        ]
        with mock.patch.object(bwt.urllib.request, "urlopen", return_value=FakeResponse(good_stream)):
            out = bwt.stream_chat("http://127.0.0.1:8080", "demo", [], 8, 1234)
        self.assertTrue(out["complete"])
        self.assertEqual(out["_content"], "READY")
        self.assertEqual(out["cached_tokens"], 0)

        bad_streams = [
            [b'data: {"error": {"message": "boom"}}\n', b"data: [DONE]\n"],
            [b"data: [1, 2]\n", b"data: [DONE]\n"],
            [b'data: {"choices": [null]}\n', b"data: [DONE]\n"],
            [b'data: {"choices": [{"delta": {"content": 123}}]}\n', b"data: [DONE]\n"],
            [b'data: {"usage": "bad"}\n', b"data: [DONE]\n"],
        ]
        for index, lines in enumerate(bad_streams):
            with self.subTest(index=index):
                with mock.patch.object(bwt.urllib.request, "urlopen", return_value=FakeResponse(lines)):
                    with self.assertRaises(ValueError):
                        bwt.stream_chat("http://127.0.0.1:8080", "demo", [], 8, 1234)

    def test_compare_rejects_missing_output_hashes_and_non_bool_cold_cached_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            compare_path = Path(folder) / "ref.json"
            compare_path.write_text(
                json.dumps({"first_turn": {"token_sha256": "a" * 64}, "continuation": {"token_sha256": "b" * 64}}),
                encoding="utf-8",
            )
            args = mock.MagicMock(
                base="http://127.0.0.1:8080",
                model="demo",
                phase="cold",
                case_id="4k",
                repeat_lines=2,
                max_tokens=4,
                seed=1234,
                warm_delay_ms=0.0,
                warm_timeout=1.0,
                compare_file=str(compare_path),
                output=None,
            )
            fake_first = {
                "prompt_tokens": 4,
                "cached_tokens": False,
                "completion_tokens": 1,
                "token_sha256": "a" * 64,
                "output_sha256": None,
                "complete": True,
                "_content": "READY",
            }
            fake_cont = {
                "prompt_tokens": 6,
                "cached_tokens": 0,
                "completion_tokens": 1,
                "token_sha256": "b" * 64,
                "output_sha256": None,
                "complete": True,
                "_content": "OK",
            }
            models_calls = 0

            def fake_request_json(_base, path, _body=None):
                nonlocal models_calls
                if path == "/v1/tokenize":
                    return {"tokens": [1, 2, 3, 4] if _body and len(_body["messages"]) == 1 else [1, 2, 3, 4, 5, 6]}
                if path == "/v1/load":
                    return {"requests_started": 1, "running": 0, "background_yields": 0}
                if path == "/v1/models":
                    models_calls += 1
                    return {"data": []}
                raise AssertionError(path)

            stdout = io.StringIO()
            with mock.patch.object(bwt, "request_json", side_effect=fake_request_json), \
                 mock.patch.object(bwt, "stream_chat", side_effect=[dict(fake_first), dict(fake_cont)]), \
                 contextlib.redirect_stdout(stdout):
                code = bwt.run(args)
            report = json.loads(stdout.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(models_calls, 1)
            self.assertFalse(report["assertions"]["first_turn_starts_cold"])
            self.assertFalse(report["assertions"]["continuation_cache_requirement"])
            self.assertFalse(report["comparison"]["first_output_equal"])
            self.assertFalse(report["comparison"]["continuation_output_equal"])
            self.assertFalse(report["assertions"]["comparison_exact_when_requested"])

    def run_phase(self, phase, running, *, timeout=1, change_at=None, cached=4096):
        prefix = list(range(4096))
        tokens = [prefix[:-1], prefix + [2], prefix + [3], prefix + [4]]
        if change_at is not None:
            tokens[1][change_at] = 9999
        first = {"prompt_tokens": 4095, "cached_tokens": 0, "complete": True, "_content": "READY"}
        continuation = {"prompt_tokens": 4097, "cached_tokens": cached, "complete": True}
        started = 1 if phase == "cold" else 2
        state = {"requests_started": started, "running": running}
        after = {"requests_started": started + 1, "running": 0, "background_yields": int(phase == "yield")}
        loads = [{"requests_started": 0}, {"requests_started": 1, "background_yields": 0}]
        if phase == "ready" and timeout:
            loads.append(state)
        loads.extend([state, after])

        stdout = io.StringIO()
        with mock.patch.object(bwt, "time") as clock, \
             mock.patch.object(bwt, "load", side_effect=loads), \
             mock.patch.object(bwt, "tokenize", side_effect=tokens), \
             mock.patch.object(bwt, "stream_chat", side_effect=[first, continuation]), \
             mock.patch.object(bwt, "request_json", return_value={"data": []}), \
             contextlib.redirect_stdout(stdout):
            clock.perf_counter.return_value = 0

            def reach_deadline(_seconds):
                clock.perf_counter.return_value = timeout

            clock.sleep.side_effect = reach_deadline
            code = bwt.main(["http://127.0.0.1:8080", "demo", "--phase", phase, "--warm-timeout", str(timeout)])
        return code, json.loads(stdout.getvalue())

    def test_actual_continuation_must_share_the_grid_boundary(self):
        for phase, running in (("ready", 0), ("yield", 1)):
            for index, expected in ((4095, 1), (4096, 0)):
                with self.subTest(phase=phase, index=index):
                    code, report = self.run_phase(phase, running, change_at=index)
                    self.assertEqual(code, expected)
                    self.assertEqual(report["shared_prefix_tokens_tokenizer"], index)
                    self.assertEqual(report["assertions"]["warm_prefix_crosses_4096_grid"], index == 4096)

    def test_cache_hit_cannot_exceed_the_continuation(self):
        for cached, expected in ((4095, 1), (4097, 0), (4098, 1)):
            with self.subTest(cached=cached):
                code, report = self.run_phase("ready", 0, cached=cached)
                self.assertEqual(code, expected)
                self.assertEqual(report["assertions"]["continuation_cache_requirement"], expected == 0)

    def test_ready_timeout_rejects_a_cache_hit_without_observed_readiness(self):
        for running, timeout in ((1, 1), (None, 1), (False, 1), (0, 0)):
            with self.subTest(running=running, timeout=timeout):
                code, report = self.run_phase("ready", running, timeout=timeout)
                self.assertEqual(code, 1)
                self.assertFalse(report["qualified"])
                self.assertFalse(report["warm_ready_observed"])
                failed = [key for key, passed in report["assertions"].items() if not passed]
                self.assertEqual(failed, ["ready_observed_when_requested"])

    def test_only_ready_phase_requires_observed_readiness(self):
        for phase, running in (("ready", 0), ("cold", 0), ("yield", 1)):
            with self.subTest(phase=phase):
                code, report = self.run_phase(phase, running)
                self.assertEqual(code, 0)
                self.assertTrue(report["qualified"])
                self.assertEqual(report["warm_ready_observed"], phase == "ready")

    def test_main_rejects_nonfinite_delays(self):
        for flag, value in (("--warm-delay-ms", "nan"), ("--warm-delay-ms", "inf"), ("--warm-timeout", "nan")):
            with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    bwt.main(["http://127.0.0.1:8080", "demo", "--phase", "cold", flag, value])
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
