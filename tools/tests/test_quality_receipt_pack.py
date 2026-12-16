"""Focused regression tests for quality_receipt prompt-pack validation and needle fitting."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_receipt"))
import qr_pack  # noqa: E402
from qr_receipt import QualityError, digest  # noqa: E402


def valid_pack():
    ids = [10, 20, 30]
    return {
        "schema": qr_pack.PACK_SCHEMA,
        "texts_sha256": qr_pack.texts_sha256(),
        "items": [{"name": "code-1", "kind": "domain", "ids": ids, "sha256": digest(ids), "tokens": 8}],
    }


class QualityReceiptPackTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def write(self, name, payload):
        path = self.tmp / name
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        elif isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_load_rejects_malformed_json_and_non_dict_roots(self):
        cases = [
            ("non_utf8.json", b"\xff\xfe"),
            ("bad_json.json", "{not json"),
            ("nan.json", '{"schema": "tensorfold.quality-receipt.pack/1", "items": [], "x": NaN}'),
            ("list_root.json", []),
            ("null_root.json", None),
        ]
        for filename, payload in cases:
            with self.subTest(case=filename):
                path = self.write(filename, payload)
                with self.assertRaises(QualityError):
                    qr_pack.load(path)

    def test_load_rejects_malformed_items_and_non_int_token_ids(self):
        bad_items = [
            "not-a-dict",
            {"name": "a", "ids": [1, 2]},
            {"name": "a", "sha256": digest([1, 2])},
            {"name": "", "ids": [1, 2], "sha256": digest([1, 2])},
            {"name": 123, "ids": [1, 2], "sha256": digest([1, 2])},
            {"name": "a", "ids": "12", "sha256": digest("12")},
            {"name": "a", "ids": [True, False], "sha256": digest([True, False])},
            {"name": "a", "ids": [-1], "sha256": digest([-1])},
            {"name": "a", "ids": [], "sha256": digest([])},
            {"name": "a", "ids": [1, 2], "sha256": 123},
        ]
        for index, bad in enumerate(bad_items):
            with self.subTest(index=index, item=bad):
                doc = valid_pack()
                doc["items"] = [bad]
                path = self.write(f"bad-{index}.json", doc)
                with self.assertRaises(QualityError):
                    qr_pack.load(path)

    def test_load_rejects_duplicate_item_names(self):
        doc = valid_pack()
        doc["items"].append(dict(doc["items"][0]))
        path = self.write("dup.json", doc)
        with self.assertRaises(QualityError):
            qr_pack.load(path)

    def test_fit_rejects_invalid_bounds_and_non_growing_tokenizer(self):
        calls = 0

        def flat_render(_text):
            nonlocal calls
            calls += 1
            if calls > 20:
                raise RuntimeError("fit did not terminate on constant-length tokenizer")
            return [1, 2, 3]

        with self.assertRaises(QualityError):
            qr_pack.fit(flat_render, 4096, 100, 0.4)

        for kwargs in (
            {"target": 0, "depth": 0.4, "low": 0.9},
            {"target": 100, "depth": -0.1, "low": 0.9},
            {"target": 100, "depth": 1.1, "low": 0.9},
            {"target": 100, "depth": 0.4, "low": 0.0},
            {"target": 100, "depth": 0.4, "low": 1.5},
            {"target": 100, "depth": float("nan"), "low": 0.9},
        ):
            steps = 0

            def bounded_render(text):
                nonlocal steps
                steps += 1
                if steps > 32:
                    raise RuntimeError("fit did not terminate")
                return [1] * len(text.split())

            with self.subTest(kwargs=kwargs), self.assertRaises(QualityError):
                qr_pack.fit(bounded_render, 4096, **kwargs)

    def test_pin_rejects_invalid_token_budgets(self):
        fake_tok = lambda msgs, _tools: [1] * max(1, len(msgs[0]["content"].split()))
        for kwargs in (
            {"tokens": 0, "needle_tokens": 6, "lengths": (700,)},
            {"tokens": 8, "needle_tokens": 0, "lengths": (700,)},
            {"tokens": 8, "needle_tokens": 6, "lengths": (64,)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(QualityError):
                qr_pack.pin(fake_tok, **kwargs)


if __name__ == "__main__":
    unittest.main()
