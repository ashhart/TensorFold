"""Regression tests for bench_burst verification, capture, and resume validation."""
import contextlib
import copy
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_burst as burst


def sample_reply(**overrides):
    usage = {
        "prompt_tokens": 9,
        "completion_tokens": 2,
        "total_tokens": 11,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    base = {
        "item": 1,
        "request_sha": "req",
        "reply_sha": "rep",
        "ids": [1, 2],
        "finish": "stop",
        "first": 0.05,
        "usage": usage,
    }
    base.update(overrides)
    return base


def sample_group(phase="control", **reply_overrides):
    return {"phase": phase, "replies": [sample_reply(**reply_overrides)]}


class BenchBurstGuardTests(unittest.TestCase):
    def test_verify_rejects_bool_int_confusion_missing_usage_and_malformed_shapes(self):
        control = sample_group()
        for bad_control, bad_group in (
            ("not-a-dict", control),
            (control, "not-a-dict"),
            ({"phase": "c", "replies": "bad"}, control),
            (control, {"phase": "g", "replies": ["bad"]}),
            (control, {"replies": [sample_reply()]}),
        ):
            with self.subTest(bad=(bad_control, bad_group)), self.assertRaises(ValueError):
                burst.verify(bad_control, bad_group)

        for field, value in (("ids", [True, 2]), ("ids", [1.0, 2]), ("item", True)):
            other = sample_group("prepared", **{field: value})
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                burst.verify(control, other)

        missing_left = sample_group()
        missing_right = sample_group("prepared")
        del missing_left["replies"][0]["usage"]["prompt_tokens"]
        del missing_right["replies"][0]["usage"]["prompt_tokens"]
        with self.assertRaises(ValueError):
            burst.verify(missing_left, missing_right)

        for bad_cached in (False, None, 0.0, "0"):
            bad_ctrl = copy.deepcopy(control)
            bad_ctrl["replies"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = bad_cached
            with self.subTest(control_cached=bad_cached), self.assertRaises(ValueError):
                burst.verify(bad_ctrl, control)

        for bad_cached in (-1, True, False, "5", 1.0, None):
            bad_grp = copy.deepcopy(control)
            bad_grp["replies"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = bad_cached
            with self.subTest(group_cached=bad_cached), self.assertRaises(ValueError):
                burst.verify(control, bad_grp)

    def test_capture_rejects_empty_items_and_bad_timings(self):
        args = types.SimpleNamespace(rows=90)
        with self.assertRaises(ValueError):
            burst.capture("unused", args, [], 0, "control")

        for bad_first in (True, float("nan"), float("inf"), 10**400, "0.1"):
            reply = sample_reply(first=bad_first)
            with self.subTest(first=bad_first), \
                    patch.object(burst.client, "measure", return_value=reply), \
                    self.assertRaises(ValueError):
                burst.capture("unused", args, [11], 0, "control")

        with patch.object(burst.client, "preload", return_value={"seconds": float("inf")}), \
                patch.object(burst.client, "measure", return_value=sample_reply()), \
                self.assertRaises(ValueError):
            burst.capture("unused", args, [11], 1, "prepared")

    def test_run_requires_positive_int_cached_tokens_for_resumed_phases(self):
        for bad_cached in (True, -1, "5", float("nan")):
            with self.subTest(cached=bad_cached), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                exe = root / "exe"
                exe.write_bytes(b"bin")
                args = types.SimpleNamespace(
                    exe=exe, model=root / "model", revision="rev1", backend="metal", variant=None,
                    context=4096, lanes=2, rows=90, agents=2, trials=1, cache=1.0, disk=1.0, startup=10,
                )

                def fake_capture(_path, _args, _items, _trial, phase, _startup=0, cached_val=bad_cached):
                    cached = 0 if phase in ("control", "simultaneous", "repeat") else cached_val
                    reply = sample_reply()
                    reply["usage"]["prompt_tokens_details"]["cached_tokens"] = cached
                    return {"phase": phase, "trial": _trial, "startup": 0, "wall": 0.1,
                            "preload": None, "replies": [reply]}

                @contextlib.contextmanager
                def fake_server(*_a, root_dir=root, **_k):
                    yield root_dir / "burst.sock", 0.1

                out = io.StringIO()
                with patch.object(burst, "server", side_effect=fake_server), \
                        patch.object(burst, "capture", side_effect=fake_capture), \
                        self.assertRaises(ValueError):
                    burst.run(args, root, io.BytesIO(), out)

    def test_main_rejects_blank_revision(self):
        with patch.object(sys, "argv", ["bench_burst.py", "exe", "model", "out", "--revision", "   "]), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                burst.main()
            self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
