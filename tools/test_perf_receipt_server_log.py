"""Socket-free regression tests for file-backed performance receipt server logs."""
from contextlib import contextmanager, nullcontext
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import perf_receipt as pr  # noqa: E402
import perf_receipt_server as prs  # noqa: E402


@contextmanager
def fake_server(log_file=None):
    """Provide a mock child with an owned, observable binary log."""
    log_file = io.BytesIO() if log_file is None else log_file
    proc = mock.Mock()
    proc.poll.return_value = None
    try:
        with mock.patch.object(prs.tempfile, "TemporaryFile", return_value=log_file), \
                mock.patch.object(prs.subprocess, "Popen", return_value=proc), \
                mock.patch.object(prs.time, "monotonic", return_value=0), \
                mock.patch.object(prs.time, "sleep"), \
                mock.patch.object(prs.urllib.request, "urlopen", side_effect=urllib.error.URLError("not ready")):
            yield proc, log_file
    finally:
        log_file.close()


class GrowingLog(io.BytesIO):
    """Append bytes after the EOF snapshot to expose unbounded tail reads."""
    def __init__(self):
        super().__init__(b"X" * 8192 + b"original-tail")
        self.read_sizes = []
        self.bytes_read = 0

    def read(self, size=-1):
        self.read_sizes.append(size)
        position = self.tell()
        self.seek(0, os.SEEK_END)
        self.write(b"N" * (2 * 1024 * 1024))
        self.seek(position)
        data = super().read(size)
        self.bytes_read += len(data)
        return data


class PerfReceiptServerLogTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch("socket.socket", side_effect=AssertionError("test must not open sockets")))

    def assert_cleaned_up(self, proc, log_file):
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=15)
        self.assertTrue(log_file.closed)
        self.assertIsNone(proc._tf_log_file)

    def test_startup_wait_exceptions_stop_child_and_close_log(self):
        for error in (KeyboardInterrupt(), OSError("wait failed"), RuntimeError("wait failed")):
            with self.subTest(error=type(error).__name__), fake_server() as (proc, log_file):
                with mock.patch.object(prs.time, "sleep", side_effect=error):
                    with self.assertRaises(type(error)) as caught:
                        prs.start_server("unused-server", "unused-model", 1, [])
                self.assertIs(caught.exception, error)
                self.assert_cleaned_up(proc, log_file)

    def test_startup_clock_poll_and_health_exceptions_release_ownership(self):
        for target in ("clock", "poll", "health"):
            with self.subTest(target=target), fake_server() as (proc, log_file):
                error = KeyboardInterrupt() if target == "health" else OSError("startup failed")
                if target == "clock":
                    prs.time.monotonic.side_effect = error
                elif target == "poll":
                    proc.poll.side_effect = error
                else:
                    prs.urllib.request.urlopen.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    prs.start_server("unused-server", "unused-model", 1, [])
                self.assertIs(caught.exception, error)
                self.assert_cleaned_up(proc, log_file)

    def test_spawn_exceptions_close_temp_log(self):
        for error in (OSError("spawn failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__), fake_server() as (proc, log_file):
                prs.subprocess.Popen.side_effect = error
                with self.assertRaises(type(error)):
                    prs.start_server("unused-server", "unused-model", 1, [])
                self.assertTrue(log_file.closed)
                proc.terminate.assert_not_called()

    def test_success_transfers_log_ownership_until_stop(self):
        with fake_server() as (proc, log_file):
            prs.urllib.request.urlopen.side_effect = None
            prs.urllib.request.urlopen.return_value = nullcontext(SimpleNamespace(status=200))
            returned_proc, url = pr._start_server("unused-server", "unused-model", 1, ["--extra-flag"])
            self.assertIs(returned_proc, proc)
            self.assertEqual(url, "http://127.0.0.1:1")
            self.assertIs(proc._tf_log_file, log_file)
            self.assertFalse(log_file.closed)
            proc.terminate.assert_not_called()
            kwargs = prs.subprocess.Popen.call_args.kwargs
            self.assertIs(kwargs["stdout"], log_file)
            self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
            pr._stop_server(proc)
            self.assert_cleaned_up(proc, log_file)

    def test_early_exit_reports_bounded_tail_and_closes_log(self):
        with fake_server(io.BytesIO(b"A" * 8192 + b"fatal-tail-marker-7489")) as (proc, log_file):
            proc.poll.return_value = 7
            proc.returncode = 7
            with self.assertRaisesRegex(RuntimeError, "server exited early \\(7\\):") as caught:
                prs.start_server("unused-server", "unused-model", 1, [])
            message = str(caught.exception)
            self.assertTrue(message.endswith("fatal-tail-marker-7489"))
            self.assertLessEqual(len(message.split(": ", 1)[1]), 600)
            self.assert_cleaned_up(proc, log_file)

    def test_timeout_quiesces_child_before_reading_and_closes_log(self):
        with fake_server(io.BytesIO(b"starting-without-health-7489")) as (proc, log_file):
            original_read = log_file.read

            def read_after_stop(size=-1):
                proc.terminate.assert_called_once_with()
                proc.wait.assert_called_once_with(timeout=15)
                self.assertFalse(log_file.closed)
                self.assertEqual(size, 4096)
                return original_read(size)

            log_file.read = mock.Mock(side_effect=read_after_stop)
            with self.assertRaisesRegex(RuntimeError, "server did not become healthy within 0s:") as caught:
                prs.start_server("unused-server", "unused-model", 1, [], timeout_s=0)
            self.assertTrue(str(caught.exception).endswith("starting-without-health-7489"))
            self.assert_cleaned_up(proc, log_file)

    def test_diagnostic_read_oserror_still_stops_child_and_closes_log(self):
        for early_exit in (False, True):
            with self.subTest(early_exit=early_exit), fake_server() as (proc, log_file):
                proc.poll.return_value = 7 if early_exit else None
                error = OSError("log read failed")
                log_file.read = mock.Mock(side_effect=error)
                with self.assertRaises(OSError) as caught:
                    prs.start_server("unused-server", "unused-model", 1, [], timeout_s=int(early_exit))
                self.assertIs(caught.exception, error)
                log_file.read.assert_called_once_with(4096)
                self.assert_cleaned_up(proc, log_file)

    def test_startup_cleanup_kills_and_waits_after_terminate_timeout(self):
        with fake_server() as (proc, log_file):
            proc.wait.side_effect = [subprocess.TimeoutExpired("unused-server", 15), None]
            with mock.patch.object(prs.time, "sleep", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    prs.start_server("unused-server", "unused-model", 1, [])
            proc.terminate.assert_called_once_with()
            proc.kill.assert_called_once_with()
            self.assertEqual(proc.wait.call_args_list, [mock.call(timeout=15), mock.call(timeout=5)])
            self.assertTrue(log_file.closed)
            self.assertIsNone(proc._tf_log_file)

    def test_shutdown_failure_still_closes_log(self):
        with fake_server() as (proc, log_file):
            proc.wait.side_effect = subprocess.TimeoutExpired("unused-server", 15)
            proc.kill.side_effect = OSError("kill failed")
            with self.assertRaisesRegex(OSError, "kill failed"):
                prs.start_server("unused-server", "unused-model", 1, [], timeout_s=0)
            self.assertTrue(log_file.closed)
            self.assertIsNone(proc._tf_log_file)

    def test_stop_server_wait_failure_still_closes_log(self):
        with fake_server() as (proc, log_file):
            proc._tf_log_file = log_file
            proc.wait.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                prs.stop_server(proc)
            self.assertTrue(log_file.closed)
            self.assertIsNone(proc._tf_log_file)

    def test_growing_oversized_log_enforces_byte_and_character_bounds(self):
        with GrowingLog() as log_file:
            tail = prs.read_log_tail(log_file, max_chars=600, max_bytes=4096)
            self.assertEqual(log_file.read_sizes, [4096])
            self.assertLessEqual(log_file.bytes_read, 4096)
            self.assertLessEqual(len(tail), 600)
            self.assertTrue(tail.endswith("original-tail"))

    def test_read_log_tail_handles_invalid_utf8_and_bounds_length(self):
        with io.BytesIO(b"X" * 8192 + b"\xff\xfe" + b"tail-end") as log_file:
            tail = prs.read_log_tail(log_file, max_chars=32, max_bytes=64)
            self.assertTrue(tail.endswith("\ufffd\ufffdtail-end"))
            self.assertLessEqual(len(tail), 32)


VERBOSE_SERVER_BODY = r"""from pathlib import Path
import sys
import time

ready, proceed, done = map(Path, sys.argv[1:])
noise = b"L" * (1024 * 1024)
for stream in (sys.stdout.buffer, sys.stderr.buffer):
    stream.write(noise)
    stream.write(noise)
    stream.flush()
ready.touch()
while not proceed.exists():
    time.sleep(0.01)
for stream in (sys.stdout.buffer, sys.stderr.buffer):
    stream.write(noise)
    stream.write(noise)
    stream.flush()
done.touch()
time.sleep(60)
"""


class PerfReceiptVerboseChildTests(unittest.TestCase):
    def test_verbose_child_writes_before_and_after_health_without_deadlock(self):
        with mock.patch("socket.socket", side_effect=AssertionError("test must not open sockets")), \
                tempfile.TemporaryDirectory() as tmp:
            ready, proceed, done = (Path(tmp) / name for name in ("ready", "proceed", "done"))
            real_popen = subprocess.Popen
            children = []

            def spawn(cmd, **kwargs):
                self.assertEqual(cmd[1:3], ["serve", "unused-model"])
                child = real_popen([sys.executable, "-c", VERBOSE_SERVER_BODY,
                                    str(ready), str(proceed), str(done)], **kwargs)
                children.append((child, kwargs["stdout"]))
                return child

            def health(url, timeout):
                self.assertEqual(url, "http://127.0.0.1:1/health")
                if not ready.exists():
                    raise urllib.error.URLError("not ready")
                return nullcontext(SimpleNamespace(status=200))

            try:
                with mock.patch.object(prs.subprocess, "Popen", side_effect=spawn), \
                        mock.patch.object(prs.urllib.request, "urlopen", side_effect=health):
                    proc, url = prs.start_server("unused-server", "unused-model", 1, [], timeout_s=10, poll_s=0.01)
                log_file = proc._tf_log_file
                self.assertEqual(url, "http://127.0.0.1:1")
                self.assertIsNone(proc.stdout)
                self.assertFalse(log_file.closed)
                self.assertGreaterEqual(os.fstat(log_file.fileno()).st_size, 4 * 1024 * 1024)
                proceed.touch()
                deadline = time.monotonic() + 10
                while not done.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(done.exists(), "child blocked while writing after health succeeded")
                self.assertGreaterEqual(os.fstat(log_file.fileno()).st_size, 8 * 1024 * 1024)
            finally:
                for child, child_log in children:
                    try:
                        pr._stop_server(child)
                        self.assertTrue(child_log.closed)
                        self.assertIsNone(child._tf_log_file)
                        self.assertIsNotNone(child.returncode)
                    finally:
                        child_log.close()
            self.assertTrue(log_file.closed)
            self.assertIsNone(proc._tf_log_file)
            self.assertIsNotNone(proc.returncode)

    def test_start_server_refuses_lossy_serve_args_before_spawning(self):
        bad_cases = (
            ["--kv-cache", "fp8"],
            ["--kv-cache=int8"],
            ["--kv-cache", "q4"],
            ["--kv-cache"],
            ["--allow-lossy"],
            ["--fast-math"],
            ["--use-fast-math"],
            ["--layer-skip"],
            ["--kv-evict"],
            ["--approx-mode"],
        )
        for extra in bad_cases:
            with self.subTest(extra=extra), mock.patch.object(
                prs.subprocess, "Popen", side_effect=AssertionError("must not spawn")
            ):
                with self.assertRaises(ValueError):
                    prs.start_server("unused-server", "unused-model", 1, extra)

        for good in (
            ["--kv-cache", "bf16", "--context", "32768"],
            ["--kv-cache=fp16", "--parallel", "4"],
            [],
        ):
            with self.subTest(good=good):
                prs.reject_non_exact_args(good)

        for bad_env in (
            {"TF_ANE_COLUMNS": "4"},
            {"TF_NEMOCHONK_MOE_COMPACT": "1"},
            {"TF_NEMOCHONK_ADAPTIVE_TOPK": "1"},
            {"TF_CLEF_FAST_EXPERTS": "1"},
            {"TF_FOO_LOSSY": "1"},
            {"TF_FOO_KV_FP8": "1"},
            {"TF_FOO_FAST_MATH": "1"},
        ):
            with self.subTest(bad_env=bad_env), self.assertRaises(ValueError):
                prs.reject_non_exact_env(bad_env)

        prs.reject_non_exact_env({
            "TF_NEMOCHONK_GRAPHS": "1",
            "TF_QWEN27_SLOT_RESUME": "0",
            "TF_DSV41_KV_SPLIT_COMPACT": "1",
        })

    def test_perf_receipt_cli_refuses_lossy_serve_arg_with_exit_2(self):
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            with self.assertRaises(SystemExit) as ctx:
                pr.main([
                    "run",
                    "--base-url", "http://127.0.0.1:8080",
                    "--head-url", "http://127.0.0.1:8081",
                    "--checkpoint-id", "org/model@rev",
                    "--chip", "gb10",
                    "--claim", "test",
                    "--serve-arg=--kv-cache=fp8",
                    "--out", "/tmp/unused-receipt.json",
                ])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("refused --kv-cache", err.getvalue())


if __name__ == "__main__":
    unittest.main()
