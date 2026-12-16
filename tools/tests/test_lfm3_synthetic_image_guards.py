"""Regression tests for JSON depth, uint32, pin validation, and atomic write guards in lfm3/synthetic_image.py."""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lfm3"))
import synthetic_image


def _minimal_tokenizer_pair():
    letters = synthetic_image.byte_unicode()
    vocab = {letters[b]: b for b in range(256)}
    tok = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [{"content": "<|im_start|>", "id": 9003}, {"content": "<|im_end|>", "id": 9004}],
    }
    cfg = {"image_token_id": 9000, "vision_start_token_id": 9001, "vision_end_token_id": 9002}
    return tok, cfg


class Lfm3SyntheticImageGuardsTests(unittest.TestCase):
    def test_npy_u4_rejects_booleans_negatives_overflow_and_non_sequences(self):
        for bad in ([True], [False, 1], [-1], [1 << 32], ["7"], "123"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                synthetic_image.npy_u4(bad)
        self.assertTrue(synthetic_image.npy_u4([0, 1, 9000]).startswith(b"\x93NUMPY"))

    def test_load_tokenizer_guards_depth_non_finite_dup_keys_and_types(self):
        tok, cfg = _minimal_tokenizer_pair()
        deep = '{"a":' * 135 + "1" + "}" * 135
        nan_cfg = '{"image_token_id": 9000, "vision_start_token_id": 9001, "vision_end_token_id": 9002, "x": NaN}'
        dup_cfg = '{"image_token_id": 9000, "image_token_id": 9000, "vision_start_token_id": 9001, "vision_end_token_id": 9002}'
        bool_cfg = dict(cfg, image_token_id=True)
        bool_vocab_tok = json.loads(json.dumps(tok))
        bool_vocab_tok["model"]["vocab"]["A"] = True
        bad_merge_tok = json.loads(json.dumps(tok))
        bad_merge_tok["model"]["merges"] = [["only-one"]]

        for label, tok_text, cfg_text, pattern in (
            ("deep_tok", deep, json.dumps(cfg), "depth limit"),
            ("deep_cfg", json.dumps(tok), deep, "depth limit"),
            ("nan_cfg", json.dumps(tok), nan_cfg, "non-finite"),
            ("dup_cfg", json.dumps(tok), dup_cfg, "duplicate JSON key"),
            ("non_dict_tok", "[]", json.dumps(cfg), "JSON object"),
            ("bool_cfg", json.dumps(tok), json.dumps(bool_cfg), "uint32"),
            ("bool_vocab", json.dumps(bool_vocab_tok), json.dumps(cfg), "uint32"),
            ("bad_merge", json.dumps(bad_merge_tok), json.dumps(cfg), "two strings"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                model_dir = pathlib.Path(tmp)
                (model_dir / "tokenizer.json").write_text(tok_text, encoding="utf-8")
                (model_dir / "config.json").write_text(cfg_text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    synthetic_image.load_tokenizer(model_dir)

        bracket_cfg = dict(cfg, note="[" * 200)
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = pathlib.Path(tmp)
            (model_dir / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
            (model_dir / "config.json").write_text(json.dumps(bracket_cfg), encoding="utf-8")
            loaded = synthetic_image.load_tokenizer(model_dir)
        self.assertEqual(loaded.config["image_token_id"], 9000)

    def test_check_png_check_tokens_and_atomic_write_guards(self):
        zero_sha = "0" * 64
        for bad_manifest in (
            {},
            {"image": {"png_sha256": "BAD", "png_bytes": 10, "pixels_sha256": zero_sha}},
            {"image": {"png_sha256": zero_sha, "png_bytes": True, "pixels_sha256": zero_sha}},
            {"image": {"png_sha256": zero_sha, "png_bytes": 0, "pixels_sha256": zero_sha}},
        ):
            with self.subTest(manifest=bad_manifest), self.assertRaises(ValueError):
                synthetic_image.check_png(bad_manifest)

        for bad_tok_manifest in (
            {},
            {"token_fixture": {"tokenizer_json_sha256": "short", "npy_sha256": zero_sha, "count": 90}},
            {"token_fixture": {"tokenizer_json_sha256": zero_sha, "npy_sha256": zero_sha, "count": True}},
        ):
            with self.subTest(manifest=bad_tok_manifest), self.assertRaises(ValueError):
                synthetic_image.check_tokens(bad_tok_manifest, pathlib.Path("."))

        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / "out.png"
            target.write_bytes(b"existing")
            with mock.patch.object(
                synthetic_image.os, "replace", side_effect=OSError("disk full")
            ), self.assertRaises(OSError):
                synthetic_image._write_bytes_atomic(target, b"replacement")
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertEqual(list(pathlib.Path(tmp).glob(".synthetic-image-*")), [])

        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = pathlib.Path(tmp) / "manifest.json"
            bad_manifest.write_text('{"a":' * 135 + "1" + "}" * 135, encoding="utf-8")
            with mock.patch.object(synthetic_image, "MANIFEST", bad_manifest), self.assertRaisesRegex(
                ValueError, "depth limit"
            ):
                synthetic_image.main(["image"])


if __name__ == "__main__":
    unittest.main()
