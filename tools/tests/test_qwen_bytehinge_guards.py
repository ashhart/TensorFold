"""Regression guards for qwen_bytehinge fixture depth, timing, token-ID, and check bounds."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
MODULE_PATH = TOOLS / "bench" / "qwen_bytehinge.py"
SPEC = importlib.util.spec_from_file_location("qwen_bytehinge_guards_target", MODULE_PATH)
bytehinge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bytehinge)


def _valid_stream_lines(ids=None, runtime_extra=None, usage_extra=None, spec_extra=None):
    ids = list(range(2048)) if ids is None else ids
    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    runtime = {
        "drafts": ["dflash2"], "reasoning_effort": "low", "sampling": "greedy",
        "token_ids": ids, "token_sha256": digest,
        "prefill_seconds": 1.25, "time_to_first_token": 1.3,
        "seconds": 2.5, "tokens_per_second": 819.2,
    }
    if runtime_extra:
        runtime.update(runtime_extra)
    usage = {
        "prompt_tokens": 129024, "completion_tokens": 2048,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    if usage_extra:
        usage.update(usage_extra)
    spec = {"rounds": 100, "drafted": 400, "accepted": 300}
    if spec_extra:
        spec.update(spec_extra)
    chunk = {
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "length"}],
        "usage": usage,
        "tensorfold": runtime,
        "speculative": spec,
    }
    return [b"data: " + json.dumps(chunk).encode("utf-8") + b"\n", b"data: [DONE]\n"]


class QwenBytehingeGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_fixture_rejects_deep_non_finite_non_object_and_allows_bracket_strings(self):
        deep = self.root / "deep.json"
        deep.write_text('{"x":' + "[" * 130 + "0" + "]" * 130 + "}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "depth"):
            bytehinge.fixture(deep)

        for label, payload in (("nan", '{"x": NaN}'), ("inf", '{"x": Infinity}'), ("ovf", '{"x": 1e309}')):
            with self.subTest(label=label):
                bad = self.root / f"{label}.json"
                bad.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    bytehinge.fixture(bad)

        arr = self.root / "arr.json"
        arr.write_text("[1, 2]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON object"):
            bytehinge.fixture(arr)

        brackets = self.root / "brackets.json"
        doc = {"note": "[" * 200 + '"]' * 200, "model": "blackfury-beta"}
        raw_body = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        brackets.write_bytes(raw_body)
        expected_sha = hashlib.sha256(raw_body).hexdigest()
        with mock.patch.object(bytehinge, "FIXTURE_SHA", expected_sha):
            self.assertEqual(bytehinge.fixture(brackets), raw_body)

    def test_allocation_rejects_non_bool_mode_and_non_string_log(self):
        line = ("Qwen CUDA embedding storage=bytehinge table_device_bytes=123 "
                "directory_bytes=456 verified_rows=248320 arena_device_bytes=789")
        self.assertEqual(bytehinge.allocation(line, True)["verified_rows"], 248320)
        with self.assertRaisesRegex(ValueError, "bool"):
            bytehinge.allocation(line, 1)
        with self.assertRaisesRegex(ValueError, "text"):
            bytehinge.allocation(b"bytes", True)

    def test_receipt_rejects_zero_non_finite_bool_timing_and_invalid_tokens_or_counters(self):
        ok_ids, ok_row = bytehinge.receipt(_valid_stream_lines())
        self.assertEqual(len(ok_ids), 2048)
        self.assertGreater(ok_row["prefill_tok_s"], 0)

        for label, extra in (
            ("zero_prefill", {"prefill_seconds": 0}),
            ("neg_prefill", {"prefill_seconds": -1.0}),
            ("bool_prefill", {"prefill_seconds": True}),
            ("huge_prefill", {"prefill_seconds": 10**400}),
            ("zero_ttft", {"time_to_first_token": 0}),
            ("bool_decode", {"seconds": True}),
            ("neg_tps", {"tokens_per_second": -5.0}),
            ("string_ids", {"token_ids": "1" * 2048, "token_sha256": hashlib.sha256(",".join("1" * 2048).encode()).hexdigest()}),
            ("bool_ids", {"token_ids": [True] * 2048, "token_sha256": hashlib.sha256(",".join(["True"] * 2048).encode()).hexdigest()}),
            ("neg_id", {"token_ids": [-1] + [0] * 2047, "token_sha256": hashlib.sha256(",".join(["-1"] + ["0"] * 2047).encode()).hexdigest()}),
        ):
            with self.subTest(label=label), self.assertRaises(ValueError):
                bytehinge.receipt(_valid_stream_lines(runtime_extra=extra))

        for label, u_extra in (
            ("missing_details", {"prompt_tokens_details": None}),
            ("bool_cached", {"prompt_tokens_details": {"cached_tokens": False}}),
        ):
            with self.subTest(label=label), self.assertRaises(ValueError):
                bytehinge.receipt(_valid_stream_lines(usage_extra=u_extra))

        with self.assertRaises(ValueError):
            bytehinge.receipt(_valid_stream_lines(spec_extra={"rounds": True, "drafted": True, "accepted": True}))

    def test_receipt_stream_enforces_depth_and_finite_floats_while_allowing_bracket_strings(self):
        base_lines = _valid_stream_lines()
        raw_chunk = base_lines[0][len(b"data: "):-1].decode("utf-8")

        deep_chunk = (raw_chunk[:-1] + ',"extra":' + "[" * 130 + "0" + "]" * 130 + "}").encode("utf-8")
        with self.assertRaisesRegex(ValueError, "depth"):
            bytehinge.receipt([b"data: " + deep_chunk + b"\n", b"data: [DONE]\n"])

        for label, suffix in (("nan", ',"extra":NaN}'), ("inf", ',"extra":Infinity}'), ("ovf", ',"extra":1e309}')):
            with self.subTest(label=label):
                bad_chunk = (raw_chunk[:-1] + suffix).encode("utf-8")
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    bytehinge.receipt([b"data: " + bad_chunk + b"\n", b"data: [DONE]\n"])

        doc = json.loads(raw_chunk)
        brackets = "[" * 200 + '"]' * 200
        doc["choices"][0]["delta"]["content"] = brackets
        ok_chunk = json.dumps(doc).encode("utf-8")
        ok_ids, ok_row = bytehinge.receipt([b"data: " + ok_chunk + b"\n", b"data: [DONE]\n"])
        self.assertEqual(len(ok_ids), 2048)
        self.assertEqual(ok_row["answer_sha256"], hashlib.sha256(brackets.encode("utf-8")).hexdigest())

    def test_short_check_rejects_bool_cached_short_tokens_and_bool_drafted(self):
        good_tokens = list(range(64))

        def make_reply(cached=0, tokens=None, drafted=10, rounds=5, accepted=4):
            toks = good_tokens if tokens is None else tokens
            return {
                "usage": {"prompt_tokens": 12, "completion_tokens": len(toks),
                          "prompt_tokens_details": {"cached_tokens": cached}},
                "obs": {"tokens": toks, "prompt_tokens": 12, "rounds": rounds, "drafted": drafted, "accepted": accepted},
            }

        def fake_observe(reply, _body, _draft):
            return reply["obs"]

        with mock.patch.object(bytehinge, "observe", side_effect=fake_observe):
            res = bytehinge.short_check(lambda b: make_reply(drafted=10 if b["draft"] else 0))
            self.assertEqual(res["generated_tokens"], 64)

            with self.assertRaisesRegex(ValueError, "prefix"):
                bytehinge.short_check(lambda b: make_reply(cached=False))
            with self.assertRaisesRegex(ValueError, "invalid token IDs"):
                bytehinge.short_check(lambda b: make_reply(tokens=[1, 2]))
            with self.assertRaisesRegex(ValueError, "drafter"):
                bytehinge.short_check(lambda b: make_reply(drafted=True if b["draft"] else 0))


if __name__ == "__main__":
    unittest.main()
