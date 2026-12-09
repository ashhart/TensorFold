import copy
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import bench_suite as bs


class _MockOpenAIServer:
    def __init__(self, tamper_concurrent: bool = False):
        self.tamper_concurrent = tamper_concurrent
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests += 1
                msgs = body.get("messages", [])
                joined = "|".join(f"{m['role']}:{m['content']}" for m in msgs)
                digest = bs.canonical_sha256(joined)[:12]
                suffix = f"_{outer.requests}" if outer.tamper_concurrent else ""
                reply = f"deterministic reply {digest}{suffix}"
                words = reply.split(" ")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for idx, word in enumerate(words):
                    tok = word if idx == 0 else " " + word
                    chunk = {
                        "choices": [{"delta": {"content": tok, "token_id": 100 + idx + (outer.requests if outer.tamper_concurrent else 0)}}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                done = {"choices": [], "usage": {"completion_tokens": len(words)}}
                self.wfile.write(f"data: {json.dumps(done)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class BenchSuiteTests(unittest.TestCase):
    def test_incomplete_streams_fail_without_replacing_reports(self):
        text = b'data: {"choices":[{"delta":{"content":"hello","token_id":7}}]}\n\n'
        usage = b'data: {"usage":{"completion_tokens":1}}\n\n'
        done = b"data: [DONE]\n\n"
        cases = {
            "empty": (b"", "ended before [DONE]"),
            "partial": (text + usage, "ended before [DONE]"),
            "usage only": (usage + done, "no output"),
            "error event": (text + b'data: {"error":{"message":"fixture details"}}\n\n' + done, "server sent an error"),
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            markdown = Path(td) / "report.md"
            args = ["run", "--url", "http://unused", "--model", "fixture", "--backend", "cpu",
                    "--checkpoint", "org/model@rev1", "--cells", "concurrent", "--out", str(out),
                    "--markdown-out", str(markdown)]
            for name, (reply, message) in cases.items():
                with self.subTest(stream=name):
                    out.write_bytes(b"existing report")
                    stderr = io.StringIO()
                    with patch.object(bs.urllib.request, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(reply)):
                        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(stderr):
                            self.assertEqual(bs.main(args), 1)
                    self.assertIn(message, stderr.getvalue())
                    self.assertNotIn("fixture details", stderr.getvalue())
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(out.read_bytes(), b"existing report")
                    self.assertFalse(markdown.exists())

    def test_complete_stream_keeps_text_and_token_id_fallbacks(self):
        for delta, expected_text, expected_ids, count in (
            ({"content": "hello world"}, "hello world", [], 2),
            ({"token_id": 7}, "", [7], 1),
        ):
            event = {"choices": [{"delta": delta, "finish_reason": "length"}]}
            reply = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
            with self.subTest(delta=delta), patch.object(bs.urllib.request, "urlopen", return_value=io.BytesIO(reply)):
                result = bs.post_chat_stream("http://unused", "fixture", [], 4)
                self.assertEqual(result["text"], expected_text)
                self.assertEqual(result["token_ids"], expected_ids)
                self.assertEqual(result["completion_tokens"], count)
                self.assertEqual(result["output_sha256"], bs.canonical_sha256({"text": expected_text, "token_ids": expected_ids}))

    def test_v1_pack_verifies_checksums(self):
        pack = bs.load_pack()
        self.assertEqual(pack["schema"], bs.SCHEMA_PACK)
        self.assertEqual(set(pack["categories"].keys()), set(bs.ALL_CELLS))

    def test_tampered_pack_is_rejected(self):
        pack = bs.load_pack()
        pack["categories"]["solo_cold"][0]["prompt"] = "tampered"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text(json.dumps(pack), encoding="utf-8")
            with self.assertRaises(ValueError):
                bs.load_pack(p)

    def test_end_to_end_run_and_compare_passes(self):
        with _MockOpenAIServer() as srv:
            base = bs.run_suite(
                base_url=srv.url,
                model="test-model",
                backend="metal",
                checkpoint="org/model@rev1",
                engine_version="0.9.0",
                flags=["--exact"],
                hardware="apple-m5",
                exact_mode="greedy",
                concurrency=4,
            )
            cand = bs.run_suite(
                base_url=srv.url,
                model="test-model",
                backend="cuda",
                checkpoint="org/model@rev1",
                engine_version="0.9.1",
                flags=["--exact"],
                hardware="rtx-5090",
                exact_mode="greedy",
                concurrency=4,
            )
        self.assertTrue(base["cells"]["concurrent"]["serial_exact_ok"])
        self.assertEqual(base["cells"]["agent_replay"]["count"], 9)
        self.assertEqual(bs.compare_reports(base, cand, max_regression_pct=100.0), [])
        md = bs.format_markdown(base)
        self.assertIn("solo_cold", md)
        self.assertIn("agent_replay", md)

    def test_compare_rejects_mismatched_pack_exactness_and_regression(self):
        with _MockOpenAIServer() as srv:
            base = bs.run_suite(
                base_url=srv.url,
                model="test-model",
                backend="metal",
                checkpoint="org/model@rev1",
                engine_version="0.9.0",
                flags=[],
                hardware="apple-m5",
            )
        bad_pack = copy.deepcopy(base)
        bad_pack["metadata"]["pack_sha256"] = "0" * 64
        self.assertTrue(any("pack_sha256" in e for e in bs.compare_reports(base, bad_pack)))

        bad_exact = copy.deepcopy(base)
        bad_exact["cells"]["solo_cold"]["exactness_sha256"] = "f" * 64
        self.assertTrue(any("exactness" in e for e in bs.compare_reports(base, bad_exact)))

        slower = copy.deepcopy(base)
        slower["cells"]["solo_cold"]["median_tok_s"] = base["cells"]["solo_cold"]["median_tok_s"] * 0.5
        self.assertTrue(any("regressed" in e for e in bs.compare_reports(base, slower, max_regression_pct=5.0)))

    def test_concurrent_divergence_detected(self):
        with _MockOpenAIServer(tamper_concurrent=True) as srv:
            rep = bs.run_suite(
                base_url=srv.url,
                model="test-model",
                backend="metal",
                checkpoint="org/model@rev1",
                engine_version="0.9.0",
                flags=[],
                hardware="apple-m5",
                cells=("concurrent",),
                concurrency=4,
            )
        self.assertFalse(rep["cells"]["concurrent"]["serial_exact_ok"])


if __name__ == "__main__":
    unittest.main()
