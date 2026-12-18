"""Regression tests for URL, JSON depth, worker error, judge, and report guards in tools/clef_serving.py."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clef_serving


class _FakeSock:
    def __init__(self):
        self.sent = b""
        self.closed = False

    def sendall(self, data):
        self.sent += data

    def setblocking(self, flag):
        pass

    def recv(self, size, flags=0):
        raise BlockingIOError()

    def close(self):
        self.closed = True


class ClefServingGuardsTests(unittest.TestCase):
    def test_post_and_leave_validate_url_port_after_and_close_socket(self):
        with mock.patch.object(clef_serving.urllib.request, "urlopen") as open_mock:
            for bad_url in (
                "file:///etc/hosts",
                "ftp://127.0.0.1:8080",
                "http://127.0.0.1:8080?x=1",
                "http://127.0.0.1:8080\r\nX-Bad: 1",
            ):
                with self.subTest(url=bad_url), self.assertRaises(ValueError):
                    clef_serving.post(bad_url, {"a": 1})
            with self.assertRaises(ValueError):
                clef_serving.post("http://127.0.0.1:8080", {"bad": float("nan")})
            open_mock.assert_not_called()

        with mock.patch.object(clef_serving.socket, "create_connection") as conn_mock:
            for bad_url in ("https://127.0.0.1:8443", "file:///etc/hosts", "http://127.0.0.1:8080\r\nBad: 1"):
                with self.subTest(leave_url=bad_url), self.assertRaises(ValueError):
                    clef_serving.leave(bad_url, {"a": 1}, 0.0)
            for bad_after in (-0.1, float("nan"), float("inf"), True, 10**400):
                with self.subTest(after=bad_after), self.assertRaises(ValueError):
                    clef_serving.leave("http://127.0.0.1:8080", {"a": 1}, bad_after)
            conn_mock.assert_not_called()

        sock = _FakeSock()
        with mock.patch.object(clef_serving.socket, "create_connection", return_value=sock) as conn_mock:
            self.assertTrue(clef_serving.leave("http://127.0.0.1", {"ok": 1}, 0.0))
        conn_mock.assert_called_once_with(("127.0.0.1", 80), timeout=30)
        self.assertTrue(sock.closed)
        self.assertIn(b"Host: 127.0.0.1\r\n", sock.sent)

    def test_lines_guards_json_depth_non_finite_floats_and_non_dict_rows(self):
        deep_line = ('{"a":' * 140) + "1" + ("}" * 140)
        for bad_content in (
            deep_line + "\n",
            '{"kind": "submit", "x": NaN}\n',
            '{"kind": "submit", "x": 1e309}\n',
            "[1, 2, 3]\n",
        ):
            with self.subTest(head=bad_content[:24]), tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace.jsonl"
                trace.write_text(bad_content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    clef_serving.lines(trace)

        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            trace.write_text('{"note": "' + ("[" * 200) + '", "kind": "submit"}\n', encoding="utf-8")
            rows = clef_serving.lines(trace)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]["note"]), 200)

    def test_concurrent_propagates_worker_error_and_judge_validates_bounds_and_types(self):
        with (
            mock.patch.object(clef_serving, "post", side_effect=RuntimeError("boom")),
            mock.patch.object(clef_serving, "STAGGER", 0.0),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            clef_serving.concurrent("http://127.0.0.1:8080", [{"x": 1}])

        valid_trace = [
            {"kind": "submit", "id": 1, "t0_ns": 0, "t1_ns": 10, "rows_to": 8, "ok": True},
            {"kind": "fill", "id": 1, "t0_ns": 20, "t1_ns": 50, "rows_from": 0, "rows_to": 8, "ok": True},
            {"kind": "complete", "id": 1, "t0_ns": 30, "t1_ns": 40, "ok": True},
        ]
        _, passed = clef_serving.judge(valid_trace, [1], [8], lanes=3, piece=16)
        self.assertTrue(passed)

        with self.assertRaises(ValueError):
            clef_serving.judge(valid_trace, [1], [8], lanes=0, piece=16)
        with self.assertRaises(ValueError):
            clef_serving.judge(valid_trace, [1], [8], lanes=True, piece=16)

        reversed_span = [
            valid_trace[0],
            {"kind": "fill", "id": 1, "t0_ns": 50, "t1_ns": 20, "rows_from": 0, "rows_to": 8, "ok": True},
            valid_trace[2],
        ]
        self.assertFalse(clef_serving.judge(reversed_span, [1], [8], lanes=3, piece=16)[1])

        string_ok = [
            valid_trace[0],
            {"kind": "fill", "id": 1, "t0_ns": 20, "t1_ns": 50, "rows_from": 0, "rows_to": 8, "ok": "false"},
            valid_trace[2],
        ]
        self.assertFalse(clef_serving.judge(string_ok, [1], [8], lanes=3, piece=16)[1])

    def test_cli_rejects_bad_lanes_record_traversal_and_atomic_write_preserves_report(self):
        for argv in (
            ["http://127.0.0.1:8080", "rec", "trace.jsonl", "--lanes", "1"],
            ["http://127.0.0.1:8080", "rec", "trace.jsonl", "--piece", "0"],
            ["http://127.0.0.1:8080", "rec", "trace.jsonl", "--short", "../other"],
            ["https://127.0.0.1:8080", "rec", "trace.jsonl"],
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                clef_serving.main(argv)
            self.assertEqual(caught.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.json"
            original = '{"pass": true}\n'
            target.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                clef_serving._write_json_atomic(target, {"bad": float("nan")})
            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob(".clef-serving-*")), [])


if __name__ == "__main__":
    unittest.main()
