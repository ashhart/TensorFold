"""The quality suite runner against a stand-in server: the Bench's scoring, thinking off, and the receipt's counts."""
import contextlib
import http.client
import http.server
import io
import json
import re
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality_suite
from tensorfold_web import quality


def server(answer, switch=True):
    """A served model that answers each item through `answer(item)`; it keeps every request body it saw."""
    data = quality.load()
    suites = json.loads((quality_suite.WEB / "tensorfold_web" / "data" / "suites.json").read_text(encoding="utf-8"))
    by_prompt = {it["messages"][0]["content"]: it for it in quality.items(data, suites["passages"]["water"] + "\n\n")}
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"data": [{"id": "stand-in", "capabilities": {"thinking_switch": switch}}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            it = by_prompt[req["messages"][0]["content"]]
            self.reply({"choices": [{"message": {"content": answer(it)}, "finish_reason": "stop"}]})

        def log_message(self, format, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, seen


def right(it):
    if it["category"] == "gsm8k":
        return f"Working.\nAnswer: {it['item']['answer']}"
    if it["category"] in ("mmlu", "long_context"):
        return str(it["item"]["answer"])
    return "no"


class QualitySuite(unittest.TestCase):
    def test_catalog_current_digest_matches_the_quality_suite(self):
        catalog = quality_suite.WEB.parent / "zig" / "src" / "cli" / "catalog.zig"
        digest = re.search(r'pub const current_quality_digest = "([a-f0-9]{12})";', catalog.read_text())
        self.assertIsNotNone(digest, "catalog must identify the current quality suite")
        self.assertEqual(digest[1], quality.load()["digest"])

    def run_suite(self, answer, switch=True):
        httpd, seen = server(answer, switch)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "receipt.json"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                code = quality_suite.main([f"http://127.0.0.1:{httpd.server_address[1]}", str(out),
                                           "--checkpoint", "Org/Model@rev"])
            return code, json.loads(out.read_text()), seen

    def test_right_answers_pass_by_the_benchs_scoring_and_thinking_is_turned_off(self):
        code, receipt, seen = self.run_suite(right)
        self.assertEqual(code, 0)
        cats = receipt["quality"]["categories"]
        self.assertEqual((cats["gsm8k"]["passed"], cats["mmlu"]["passed"], cats["long_context"]["passed"]), (100, 100, 8))
        self.assertEqual(receipt["quality"]["overall"]["items"], 228)
        self.assertEqual(receipt["suite"]["digest"], quality.load()["digest"])
        self.assertEqual(receipt["checkpoint"], "Org/Model@rev")
        self.assertEqual(len(seen), 228)
        self.assertTrue(all(r["chat_template_kwargs"] == {"enable_thinking": False} and r["temperature"] == 0.0 for r in seen))

    def test_wrong_answers_fail_and_a_model_without_a_switch_gets_no_off_field(self):
        code, receipt, seen = self.run_suite(lambda it: "I am not sure.", switch=False)
        self.assertEqual(code, 0)
        self.assertEqual(receipt["quality"]["categories"]["mmlu"]["passed"], 0)
        self.assertEqual(receipt["protocol"]["thinking"], "model default")
        self.assertTrue(all("chat_template_kwargs" not in r for r in seen))

    def test_ask_records_unscored_error_on_malformed_payloads_and_disconnect(self):
        item = {"category": "mmlu", "id": "q1", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16, "item": {"answer": "A"}}
        bad_payloads = (
            None,
            {"error": "backend failed"},
            {"choices": None},
            {"choices": [None]},
            {"choices": [{"message": None}]},
            {"choices": [{"message": {"content": 123}}]},
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload), mock.patch.object(quality_suite, "call", return_value=payload):
                row = quality_suite.ask("http://127.0.0.1:1", "m", item, {}, 5.0)
            self.assertIsNone(row["passed"])
            self.assertTrue(row["read"].startswith("error: "))

        with mock.patch.object(quality_suite, "call", side_effect=http.client.RemoteDisconnected("closed")):
            row = quality_suite.ask("http://127.0.0.1:1", "m", item, {}, 5.0)
        self.assertIsNone(row["passed"])
        self.assertTrue(row["read"].startswith("error: "))

        empty = {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}
        with mock.patch.object(quality_suite, "call", return_value=empty):
            row = quality_suite.ask("http://127.0.0.1:1", "m", item, {}, 5.0)
        self.assertFalse(row["passed"])

    def test_main_rejects_nonpositive_and_nonfinite_timeout(self):
        for bad in ("0", "-1", "nan", "inf"):
            with self.subTest(timeout=bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    quality_suite.main(["http://127.0.0.1:1", "out.json", "--timeout", bad])
                self.assertEqual(ctx.exception.code, 2)

    def test_main_tolerates_non_dict_capabilities_on_model_entry(self):
        def fake_call(url, body=None, timeout=30):
            if url.endswith("/v1/models"):
                return {"data": [{"id": "stand-in", "capabilities": ["thinking_switch"]}]}
            return {"choices": [{"message": {"content": "no"}, "finish_reason": "stop"}]}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "receipt.json"
            with mock.patch.object(quality_suite, "call", side_effect=fake_call), \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                code = quality_suite.main(["http://127.0.0.1:1", str(out)])
            receipt = json.loads(out.read_text())
        self.assertEqual(code, 0)
        self.assertEqual(receipt["protocol"]["thinking"], "model default")


if __name__ == "__main__":
    unittest.main()
