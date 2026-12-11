"""Synthetic SSE and receipt assertions; never opens a connection."""
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("receipt_check", Path(__file__).with_name("check.py"))
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def sse(model, top, cached=0, prompt_tokens=300, malformed=None):
    row = dict(token="x", bytes=[120], logprob=-0.25, top_logprobs=[])
    if top is not None:
        row["top_logprobs"] = [dict(token=str(i), bytes=[120] if i == 0 else [i],
                                   logprob=-0.25 - i) for i in range(top)]
    rows = [row] if top is not None else []
    chunk = dict(model=model, choices=[dict(delta=dict(content="x"), logprobs=dict(content=rows))],
                 usage=dict(completion_tokens=1, prompt_tokens=prompt_tokens,
                            prompt_tokens_details=dict(cached_tokens=cached),
                            tensorfold=dict(token_sha256="synthetic-token-hash")))
    if malformed:
        malformed(chunk)
    return io.BytesIO(b"event: message\n" + b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n")


class ReceiptTest(unittest.TestCase):
    def test_sse_logged_zero_and_unlogged(self):
        for top in (5, 0, None):
            with patch.object(check.urllib.request, "urlopen", return_value=sse("public/model", top)) as opened:
                got = check.run("http://example.invalid", "public/model", "prompt", False, top)
            self.assertEqual(len(got["rows"]), int(top is not None))
            self.assertEqual(got["cached"], 0)
            self.assertEqual(got["runtime"]["token_sha256"], got["sha"])
            self.assertEqual(got["response_models"], ["public/model"])
            self.assertFalse(json.loads(opened.call_args.args[0].data)["draft"])
            if top is not None:
                self.assertEqual(len(got["rows"][0]["top_logprobs"]), top)

    def test_rejects_missing_cache_model_and_bad_rows(self):
        bad = [lambda c: c.update(model="wrong/model"),
               lambda c: c["usage"].pop("prompt_tokens_details"),
               lambda c: c["choices"][0]["logprobs"]["content"].clear(),
               lambda c: c["choices"][0]["logprobs"]["content"][0].update(logprob=float("nan"))]
        for mutation in bad:
            with patch.object(check.urllib.request, "urlopen", return_value=sse("public/model", 5, malformed=mutation)):
                with self.assertRaises((AssertionError, KeyError)):
                    check.run("http://example.invalid", "public/model", "prompt", False, 5)

    def receipt(self, fresh_cached=0, retained_cached=256, prompt_tokens=300, mismatch=False, cache_gib=3):
        args = SimpleNamespace(url="http://example.invalid",
                               model="public/model", checkpoint="public/model@revision", head="public-head",
                               ranks=2, cache_gib=cache_gib, min_prefix=256)
        def open_synthetic(req, timeout):
            payload = json.loads(req.data)
            retained = payload["messages"][0]["content"].startswith("Summarize")
            cached = fresh_cached if cache_gib == 0 else retained_cached if retained else 0
            return sse(payload["model"], payload.get("top_logprobs"), cached, prompt_tokens)
        # Two timestamp samples per stream put all synthetic intervals across the same common interval.
        def clock():
            import threading
            return 10 if threading.current_thread().name == "MainThread" else 20
        with patch.object(check.urllib.request, "urlopen", side_effect=open_synthetic), \
                patch.object(check.time, "monotonic", side_effect=clock):
            # Each SSE response has one row; add a second timestamp without changing parsing assertions.
            original = check.run
            def run(*a):
                r = original(*a)
                r["times"].append(r["times"][0] + 1)
                if mismatch and "ThreadPoolExecutor" in __import__("threading").current_thread().name:
                    r["rows"].append({"stale": True})
                return r
            with patch.object(check, "run", side_effect=run):
                return check.collect(args)

    def test_receipt_preserves_full_rows_identity_overlap_and_cache_metadata(self):
        r = self.receipt()
        self.assertEqual(r["metadata"]["ranks"], 2)
        fresh = self.receipt(cache_gib=0)
        self.assertEqual(fresh["fresh_logged"]["cached"], 0)
        self.assertEqual(fresh["metadata"]["cache_mode"], "disabled")
        self.assertEqual(r["metadata"]["cache_mode"], "retained")
        self.assertEqual(r["retained"]["cached"], 256)
        self.assertEqual(r["serial"][0]["rows"], r["shared"][0]["rows"])
        self.assertEqual(r["shared"][1]["rows"][0]["top_logprobs"], [])
        self.assertEqual(r["shared"][2]["rows"], [])
        self.assertGreater(r["common_overlap_seconds"], 0)
        json.dumps(r)

    def test_cache_activation_short_prefix_and_row_mismatch_fail(self):
        for kw in (dict(fresh_cached=1, cache_gib=0), dict(retained_cached=0), dict(prompt_tokens=256), dict(mismatch=True)):
            with self.assertRaises(AssertionError):
                self.receipt(**kw)


if __name__ == "__main__":
    unittest.main()
