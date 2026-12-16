"""Focused load, fit and tokenization guard tests for tools/boxq/ek_prompts.py."""
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOL = Path(__file__).resolve().parents[1] / "boxq" / "ek_prompts.py"
spec = importlib.util.spec_from_file_location("ek_prompts_guards_mod", TOOL)
ek_prompts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ek_prompts)


class FakeReply:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


class EkPromptsGuardTests(unittest.TestCase):
    def _write_and_load(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            text = payload if isinstance(payload, str) else json.dumps(payload)
            path.write_text(text, encoding="utf-8")
            return ek_prompts.load(path)

    def test_load_rejects_bool_schema_string_ids_empty_ids_and_nonfinite(self):
        valid_ids = [1, 2, 3]
        valid_sha = ek_prompts.digest(valid_ids)
        base = {"schema": 1, "generate": 16, "prompts": {"p": {"ids": valid_ids, "sha256": valid_sha}}}
        self.assertEqual(self._write_and_load(base)["prompts"]["p"]["ids"], valid_ids)
        bad_payloads = [
            "[]",
            '{"schema":1,"generate":16,"prompts":{"p":{"ids":[1],"sha256":"' + ek_prompts.digest([1]) + '","x":NaN}}}',
            "[" * 12000 + "]" * 12000,
            {"schema": True, "generate": 16, "prompts": {"p": {"ids": valid_ids, "sha256": valid_sha}}},
            {"schema": 1, "generate": True, "prompts": {"p": {"ids": valid_ids, "sha256": valid_sha}}},
            {"schema": 1, "generate": 0, "prompts": {"p": {"ids": valid_ids, "sha256": valid_sha}}},
            {"schema": 1, "generate": 16, "prompts": {}},
            {"schema": 1, "generate": 16, "prompts": {"p": "not-a-dict"}},
            {"schema": 1, "generate": 16, "prompts": {"p": {"ids": ["1", "2", "3"], "sha256": valid_sha}}},
            {"schema": 1, "generate": 16, "prompts": {"p": {"ids": [], "sha256": ek_prompts.digest([])}}},
            {"schema": 1, "generate": 16, "prompts": {"p": {"ids": [True, False], "sha256": ek_prompts.digest([True, False])}}},
            {"schema": 1, "generate": 16, "prompts": {"p": {"ids": [-1], "sha256": ek_prompts.digest([-1])}}},
            {"schema": 1, "generate": 16, "prompts": {"p": {"ids": [1 << 32], "sha256": ek_prompts.digest([1 << 32])}}},
        ]
        for index, payload in enumerate(bad_payloads):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self._write_and_load(payload)

    def test_fit_rejects_stalled_tokenizer_and_invalid_bounds(self):
        calls = 0

        def stalled(_text):
            nonlocal calls
            calls += 1
            if calls > 6:
                raise RuntimeError("unbounded_fit_loop")
            return [1, 2, 3]

        with self.assertRaises(ValueError):
            ek_prompts.fit(stalled, "prose", 128)
        self.assertLessEqual(calls, 2)
        for bad_target in (True, 100.5, 63):
            with self.subTest(target=bad_target):
                with self.assertRaises(ValueError):
                    ek_prompts.fit(lambda text: [1] * len(text), "prose", bad_target)
        for bad_low in (0.0, -0.5, 1.5, math.nan, math.inf, True, 10**400):
            with self.subTest(low=bad_low):
                with self.assertRaises(ValueError):
                    ek_prompts.fit(lambda text: [1] * len(text), "prose", 128, low=bad_low)
        with self.assertRaises(ValueError):
            ek_prompts.target_tokens(True, 16)
        with self.assertRaises(ValueError):
            ek_prompts.target_tokens(4096, -1)

    def test_render_rejects_empty_tokens_non_object_and_nonfinite(self):
        for body in (b'{"tokens": []}', b"[]", b'{"tokens": [1], "x": NaN}'):
            with self.subTest(body=body), mock.patch("urllib.request.urlopen", return_value=FakeReply(body)):
                with self.assertRaises(ValueError):
                    ek_prompts.render("http://127.0.0.1:8080", "hello")


if __name__ == "__main__":
    unittest.main()
