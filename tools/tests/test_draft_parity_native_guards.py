import contextlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import draft_parity_native as native


class DraftParityNativeGuardTests(unittest.TestCase):
    def test_read_json_rejects_float_overflow_deep_nesting_and_non_text(self):
        with self.assertRaises(ValueError):
            native.read_json('{"x": 1e309}')
        with self.assertRaises(ValueError):
            native.read_json("[" * 1500 + "0" + "]" * 1500)
        for bad in (None, 42, bytearray(b"{}")):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(ValueError):
                native.read_json(bad)

    def test_save_json_cleans_up_temp_file_on_serialization_or_replace_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "report.json"
            with self.assertRaises(ValueError):
                native.save_json(target, {"bad": float("nan")})
            self.assertEqual(list(root.iterdir()), [])
            with self.assertRaises(OSError):
                native.save_json(root, {"ok": 1})
            self.assertEqual(list(root.iterdir()), [])

    def test_unused_port_and_fetch_validate_bounds_scheme_and_truncation(self):
        for bad_port in (True, False, -1, 65536, "8080"):
            with self.subTest(port=bad_port), self.assertRaises(ValueError):
                native.unused_port(bad_port)

        opener = Mock()
        with self.assertRaises(ValueError):
            native.fetch(opener, "file:///etc/hosts", None, 1)
        for bad_timeout in (True, 0, -1, float("nan"), float("inf"), 10**400, "1"):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                native.fetch(opener, "http://127.0.0.1:8080/health", None, bad_timeout)

        reply = Mock()
        reply.read.return_value = b'{"ok":true}'
        reply.length = 5
        opener.open.return_value = contextlib.nullcontext(reply)
        with self.assertRaisesRegex(OSError, "incomplete|truncated"):
            native.fetch(opener, "http://127.0.0.1:8080/health", None, 1)

    def test_native_server_validates_init_alive_and_request_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                native.NativeServer([], "m", 8080, root, {}, 1, 1)
            for bad_port in (True, 0, -1, 65536):
                with self.subTest(port=bad_port), self.assertRaises(ValueError):
                    native.NativeServer(["bin"], "m", bad_port, root, {}, 1, 1)
            for bad_timeout in (True, 0, -1, float("nan"), float("inf"), 10**400):
                with self.subTest(timeout=bad_timeout):
                    with self.assertRaises(ValueError):
                        native.NativeServer(["bin"], "m", 8080, root, {}, bad_timeout, 1)
                    with self.assertRaises(ValueError):
                        native.NativeServer(["bin"], "m", 8080, root, {}, 1, bad_timeout)

            server = native.NativeServer(["bin"], "m", 8080, root, {}, 1, 1)
            with self.assertRaisesRegex(RuntimeError, "not running"):
                server.alive()
            server.process = Mock()
            server.process.poll.return_value = None
            with self.assertRaises(ValueError):
                server.request(["not", "a", "dict"])


if __name__ == "__main__":
    unittest.main()
