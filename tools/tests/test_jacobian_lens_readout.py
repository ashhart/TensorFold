"""Known-answer checks for the offline Jacobian lens readout on synthetic safetensors and recordings."""
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jacobian_lens_readout as jl


def bf16_bits(values) -> np.ndarray:
    """The high half of each float32: these fixtures use values BF16 holds exactly."""
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def safetensors(path: str, tensors: dict, metadata: dict | None = None) -> None:
    head, payload, offset = {}, [], 0
    if metadata is not None:
        head["__metadata__"] = metadata
    for name, value in tensors.items():
        arr = np.asarray(value)
        if arr.dtype == np.uint16:
            dtype, raw = "BF16", arr.astype("<u2").tobytes()
        elif arr.dtype == np.float32:
            dtype, raw = "F32", arr.astype("<f4").tobytes()
        elif arr.dtype == np.float64:
            dtype, raw = "F32", arr.astype("<f4").tobytes()
        else:
            raise AssertionError(f"fixture dtype {arr.dtype}")
        head[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        payload.append(raw)
        offset += len(raw)
    text = json.dumps(head, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(payload))


def writing(path: str, rows: list[tuple[int, int]], features) -> str:
    """A recording base: rows are (token, position), features [rows, taps, hidden] float values."""
    features = np.asarray(features, dtype=np.float32)
    base = os.path.splitext(path)[0]
    count = len(rows)
    taps, hidden = features.shape[1], features.shape[2]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"rows": count, "taps": [0, 1], "row_bytes": taps * hidden * 2, "dtype": "bf16",
                   "hidden_size": hidden, "model_id": "Org/Model", "revision": "rev"}, f)
    np.asarray([r[0] for r in rows], dtype="<u4").tofile(base + ".tok")
    np.asarray([r[1] for r in rows], dtype="<u4").tofile(base + ".pos")
    np.zeros(count, dtype="u1").tofile(base + ".kind")
    bf16_bits(features).tofile(base + ".st")
    return base


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.model = os.path.join(self.dir, "model")
        os.mkdir(self.model)
        with open(os.path.join(self.model, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"text_config": {"hidden_size": 2, "num_hidden_layers": 2, "rms_norm_eps": 1e-6}}, f)
        # W_U reads id i: [1, 0], [0, 1], [-1, 0], [0, -1]; identity norm keeps the arithmetic visible.
        safetensors(os.path.join(self.model, "model.safetensors"), {
            "model.norm.weight": np.array([1.0, 1.0], dtype=np.float32),
            "model.language_model.embed_tokens.weight": np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float32),
        })
        self.lens = os.path.join(self.dir, "lens.safetensors")
        safetensors(self.lens, {
            "J.0": bf16_bits([[0.0, 1.0], [1.0, 0.0]]),
            "J.1": bf16_bits([[1.0, 0.0], [0.0, 1.0]]),
        }, {"format": jl.LENS_FORMAT, "model_id": "Org/Model", "revision": "rev", "hidden_size": "2"})
        self.base = writing(os.path.join(self.dir, "0.json"), [(1, 0), (2, 1)], [[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]])

    def tearDown(self):
        self.tmp.cleanup()

    def test_known_top_token_through_a_swapped_lens_layer(self):
        rec = jl.Recording(self.base)
        model = jl.Model(self.model)
        lens = jl.Lens(self.lens)
        rows = jl.readout(rec, model, lens, [0, 1], 4, model.eps)
        # row 0: J.0 swaps [1, 0] to [0, 1], whose best token is id 1; J.1 keeps [1, 0] and reads id 0.
        self.assertEqual([(r["layer"], r["top"][0][0]) for r in rows if r["row"] == 0], [(0, 1), (1, 0)])
        # row 1: J.0 swaps [0, 1] to [1, 0] (id 0); J.1 keeps [0, 1] (id 1).
        self.assertEqual([(r["layer"], r["top"][0][0]) for r in rows if r["row"] == 1], [(0, 0), (1, 1)])
        best = rows[0]["top"][0]
        scale = 1.0 / math.sqrt(0.5 + 1e-6)
        self.assertAlmostEqual(best[1], math.exp(scale) / (math.exp(scale) + 2.0 + math.exp(-scale)), places=12)
        self.assertEqual([r["position"] for r in rows], [0, 1, 0, 1])
        self.assertEqual([r["token"] for r in rows], [1, 2, 1, 2])

    def test_logit_lens_is_the_identity_lens(self):
        rec = jl.Recording(self.base)
        model = jl.Model(self.model)
        plain = jl.readout(rec, model, None, [0, 1], 4, model.eps)
        identity = os.path.join(self.dir, "identity.safetensors")
        safetensors(identity, {
            "J.0": bf16_bits([[1.0, 0.0], [0.0, 1.0]]), "J.1": bf16_bits([[1.0, 0.0], [0.0, 1.0]]),
        }, {"format": jl.LENS_FORMAT, "model_id": "Org/Model", "revision": "rev", "hidden_size": "2"})
        same = jl.readout(rec, model, jl.Lens(identity), [0, 1], 4, model.eps)
        self.assertEqual([(r["layer"], r["top"]) for r in plain], [(r["layer"], r["top"]) for r in same])

    def test_rms_norm_uses_the_epsilon(self):
        nought = jl.rms_norm(np.array([1.0, 0.0]), np.array([2.0, 3.0]), 0.0)
        tiny = jl.rms_norm(np.array([1.0, 0.0]), np.array([2.0, 3.0]), 1e-6)
        self.assertAlmostEqual(nought[0], 2.0 / math.sqrt(0.5), places=12)
        self.assertAlmostEqual(tiny[0], 2.0 / math.sqrt(0.5 + 1e-6), places=12)
        self.assertGreater(abs(nought[0] - tiny[0]), 0.0)

    def test_bf16_rows_are_read_exactly(self):
        base = writing(os.path.join(self.dir, "bf16.json"), [(0, 0), (0, 1)],
                       [[[1.0, 0.5], [0.0, 1.0]], [[0.25, 0.75], [1.0, 0.0]]])
        rec = jl.Recording(base)
        self.assertEqual(rec.layer_matrix(0).tolist(), [[1.0, 0.5], [0.25, 0.75]])
        self.assertEqual(rec.layer_matrix(1).tolist(), [[0.0, 1.0], [1.0, 0.0]])

    def test_top_k_ties_order_by_token_id(self):
        tie_dir = os.path.join(self.dir, "tie")
        os.mkdir(tie_dir)
        tie = os.path.join(tie_dir, "model.safetensors")
        safetensors(tie, {
            "model.norm.weight": np.array([0.0, 0.0], dtype=np.float32),
            "model.language_model.embed_tokens.weight": np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        })
        model = jl.Model(tie_dir)
        probs = jl.softmax(model.head @ jl.rms_norm(np.array([1.0, 0.0]), np.array([1.0, 1.0]), 0.0))
        self.assertEqual([i for i, _ in jl.top_k(probs, 3)], [0, 1, 2])

    def test_mismatches_and_missing_layers_are_refused(self):
        rec = jl.Recording(self.base)
        model = jl.Model(self.model)
        lens = jl.Lens(self.lens)
        wide = os.path.join(self.dir, "wide.safetensors")
        safetensors(wide, {"J.0": bf16_bits(np.eye(4, dtype=np.float32))},
                    {"format": jl.LENS_FORMAT, "model_id": "Org/Model", "revision": "rev", "hidden_size": "4"})
        with self.assertRaises(jl.Refusal):
            rec.check(model, jl.Lens(wide))
        other = os.path.join(self.dir, "other.safetensors")
        safetensors(other, {"J.0": bf16_bits(np.eye(2, dtype=np.float32))},
                    {"format": jl.LENS_FORMAT, "model_id": "Other/Model", "revision": "rev", "hidden_size": "2"})
        with self.assertRaises(jl.Refusal):
            rec.check(model, jl.Lens(other))
        short = os.path.join(self.dir, "short.safetensors")
        safetensors(short, {"J.1": bf16_bits(np.eye(2, dtype=np.float32))},
                    {"format": jl.LENS_FORMAT, "model_id": "Org/Model", "revision": "rev", "hidden_size": "2"})
        with self.assertRaises(jl.Refusal):
            rec.check(model, jl.Lens(short))
        with self.assertRaises(jl.Refusal):
            jl.parse_layers("2", rec.taps)
        with self.assertRaises(jl.Refusal):
            jl.Recording(os.path.join(self.dir, "missing"))

    def test_qwen35_hf_norm_is_one_plus_w(self):
        path = os.path.join(self.dir, "qwen-hf")
        os.mkdir(path)
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model_type": "qwen3_5", "text_config": {"hidden_size": 2, "rms_norm_eps": 1e-6}}, f)
        safetensors(os.path.join(path, "model.safetensors"), {
            "model.language_model.norm.weight": np.array([0.0, 0.0], dtype=np.float32),
            "model.language_model.embed_tokens.weight": np.eye(2, dtype=np.float32),
        })
        model = jl.Model(path)
        self.assertEqual(model.norm.tolist(), [1.0, 1.0])
        self.assertEqual(model.head.shape, (2, 2))

    def test_mlx_norm_is_plain_w(self):
        path = os.path.join(self.dir, "qwen-mlx")
        os.mkdir(path)
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model_type": "qwen3_5", "text_config": {"hidden_size": 2, "rms_norm_eps": 1e-6}}, f)
        safetensors(os.path.join(path, "model.safetensors"), {
            "language_model.model.norm.weight": np.array([2.0, 3.0], dtype=np.float32),
            "language_model.model.embed_tokens.weight": np.eye(2, dtype=np.float32),
        })
        self.assertEqual(jl.Model(path).norm.tolist(), [2.0, 3.0])

    def test_lens_sidecar_names_the_recording_identity(self):
        with open(self.base + ".lens.json", "w", encoding="utf-8") as f:
            json.dump({"model_id": "Org/Model", "revision": "rev", "hidden_size": 2}, f)
        rec = jl.Recording(self.base)
        self.assertEqual((rec.model_id, rec.revision), ("Org/Model", "rev"))

    def test_indexed_shards_are_preferred(self):
        path = os.path.join(self.dir, "indexed")
        os.mkdir(path)
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"text_config": {"hidden_size": 2}}, f)
        safetensors(os.path.join(path, "a.safetensors"), {"model.norm.weight": np.array([1.0, 1.0], dtype=np.float32)})
        safetensors(os.path.join(path, "b.safetensors"), {"model.language_model.embed_tokens.weight": np.eye(2, dtype=np.float32)})
        with open(os.path.join(path, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"weight_map": {"model.norm.weight": "a.safetensors",
                                      "model.language_model.embed_tokens.weight": "b.safetensors"}}, f)
        self.assertEqual(jl.shards(path), [os.path.join(path, "a.safetensors"), os.path.join(path, "b.safetensors")])
        self.assertEqual(jl.Model(path).head.shape, (2, 2))

    def test_added_tokens_extend_the_vocabulary_labels(self):
        tokenizer = os.path.join(self.model, "tokenizer.json")
        with open(tokenizer, "w", encoding="utf-8") as f:
            json.dump({"model": {"vocab": {"a": 0}}, "added_tokens": [{"content": "<x>", "id": 1}]}, f)
        self.assertEqual(jl.Model(self.model).labels, ["a", "<x>"])

    def test_the_command_prints_jsonl_for_every_row_and_layer(self):
        out = os.path.join(self.dir, "out.jsonl")
        argv = ["jacobian_lens_readout", "--recording", self.base, "--model", self.model, "--lens", self.lens,
                "--top-k", "2", "--output", out]
        old = sys.argv
        try:
            sys.argv = argv
            self.assertEqual(jl.main(), 0)
        finally:
            sys.argv = old
        with open(out, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["layer"] for r in rows], [0, 0, 1, 1])
        self.assertEqual(rows[0]["top"][0]["id"], 1)


if __name__ == "__main__":
    unittest.main()
