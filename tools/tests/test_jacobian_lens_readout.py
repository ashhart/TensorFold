"""Known-answer and refusal tests for the offline Jacobian-lens readout CLI."""
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
try: import resource
except ImportError: resource = None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
TOOL = Path(__file__).resolve().parents[1] / "jacobian_lens_readout.py"
NO_METADATA = object()
NO_GAP = object()
E0, E1, E2, E3 = [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]
ZERO, HALF_E1 = [0, 0, 0, 0], [0, 0.5, 0, 0]
HEAD = [E0, E1, E2, E3, E1, [0, -1, 0, 0]]
I4 = [E0, E1, E2, E3]
J0 = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
META = {"model_id": "example/model", "revision": "abc123", "fit_settings": "fictional fit"}
def flat(values):
    for item in values:
        if isinstance(item, (list, tuple)):
            yield from flat(item)
        else:
            yield item
def enc(dtype, values):
    vals = list(flat(values))
    if dtype == "BF16":
        return b"".join(struct.pack("<H", struct.unpack("<H", struct.pack("<f", v)[2:4])[0]) for v in vals)
    if dtype == "F16":
        return struct.pack("<%de" % len(vals), *vals)
    if dtype == "F32":
        return struct.pack("<%df" % len(vals), *vals)
    if dtype == "F64": return struct.pack("<%dd" % len(vals), *vals)
    raise ValueError(dtype)
def write_raw(path, header, payload=b"", n=None):
    raw = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw) if n is None else n) + raw + payload)
def tensor_file(path, entries, metadata=NO_METADATA):
    header, payload = {}, bytearray()
    if metadata is not NO_METADATA:
        header["__metadata__"] = metadata
    for name, dtype, shape, raw in entries:
        begin = len(payload)
        payload += raw
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [begin, len(payload)]}
    write_raw(path, header, bytes(payload))
def lens_entries(dtype="BF16", j0=J0):
    return [("J.2", dtype, [4, 4], enc(dtype, I4)), ("J.0", dtype, [4, 4], enc(dtype, j0))]
def write_lens(path, entries=None, metadata=NO_METADATA):
    if entries is None: entries = lens_entries()
    if metadata is NO_METADATA: metadata = META
    tensor_file(path, entries, metadata)
def write_rec(base, *, rows, first_row, prompt_len, taps, tokens, positions, kinds, features,
              dtype="bf16", top_k=0, gap=NO_GAP, row_bytes=None, summary=None, extra=None):
    base = Path(base)
    summary = {"rows": rows, "first_row": first_row, "prompt_len": prompt_len, "taps": taps,
               "row_bytes": 2 * len(taps) * 4 if row_bytes is None else row_bytes, "dtype": dtype,
               "top_k": top_k, "gap": None if gap is NO_GAP else gap}
    if extra:
        summary.update(extra)
    Path(str(base) + ".json").write_text(json.dumps(summary))
    Path(str(base) + ".tok").write_bytes(struct.pack("<%dI" % len(tokens), *tokens))
    Path(str(base) + ".pos").write_bytes(struct.pack("<%dI" % len(positions), *positions))
    Path(str(base) + ".kind").write_bytes(bytes(kinds))
    raw = features if isinstance(features, bytes) else enc("BF16", features)
    Path(str(base) + ".st").write_bytes(raw)
def build_base(root, *, identity=True, tied=False, norm=(-0.5, 1, 0, 0), head=HEAD, vocab=6,
               eps=0.75, lens=None, lens_meta=NO_METADATA, tower=None):
    root = Path(root)
    model = root / "example" / "model"; model.mkdir(parents=True, exist_ok=True)
    text = {"hidden_size": 4, "num_hidden_layers": 3, "vocab_size": vocab,
            "rms_norm_eps": eps, "tie_word_embeddings": tied}
    if tower:
        text.update(tower)
    cfg = {"model_type": "qwen3_5", "text_config": text}
    if identity:
        cfg.update(model_id="example/model", revision="abc123")
    (model / "config.json").write_text(json.dumps(cfg))
    tensor_file(model / "model.safetensors", [
        ("model.language_model.norm.weight", "BF16", [4], enc("BF16", norm)),
        ("model.language_model.embed_tokens.weight", "BF16", [vocab, 4], enc("BF16", head)),
        ("lm_head.weight", "BF16", [vocab, 4], enc("BF16", head))])
    lens_path = root / "lens.safetensors"
    write_lens(lens_path, lens, lens_meta)
    rows_dir = root / "rows"; rows_dir.mkdir(exist_ok=True)
    write_rec(rows_dir / "2", rows=2, first_row=7, prompt_len=8, taps=[2, 0], tokens=[3, 5],
              positions=[7, 8], kinds=[0, 1], features=[[E3, E0], [ZERO, HALF_E1]])
    write_rec(rows_dir / "10", rows=1, first_row=20, prompt_len=21, taps=[0, 2], tokens=[1],
              positions=[20], kinds=[0], features=[[E0, E3]])
    return types.SimpleNamespace(root=root, model=model, lens=lens_path, rows=rows_dir,
                                 base2=rows_dir / "2", base10=rows_dir / "10")
@unittest.skipUnless(HAS_NUMPY, "NumPy is required for the readout CLI")
class JacobianLensReadoutTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.counter = 0
    def fresh(self, **kwargs):
        self.counter += 1
        return build_base(self.root / ("case%d" % self.counter), **kwargs)
    def cli(self, *args, timeout=30):
        return subprocess.run([sys.executable, "-B", str(TOOL), *[str(a) for a in args]],
                              capture_output=True, text=True, timeout=timeout)
    def run_ok(self, case, *extra, recording=None):
        p = self.cli("--recording", recording or case.rows, "--model", case.model, "--lens", case.lens, *extra)
        self.assertEqual(p.returncode, 0, (p.stdout, p.stderr))
        self.assertNotIn("Traceback", p.stderr)
        return p, [json.loads(line) for line in p.stdout.splitlines()]
    def refuse(self, case, category, *extra, reason=None, recording=None):
        p = self.cli("--recording", recording or case.rows, "--model", case.model, "--lens", case.lens, *extra)
        self.assertEqual(p.returncode, 1, (p.returncode, p.stdout, p.stderr))
        self.assertIn(category, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        self.assertEqual(p.stdout, "")
        if reason:
            self.assertIn(reason, p.stderr)
        return p
    def assert_top(self, row, ids, probs):
        self.assertEqual([pair[0] for pair in row["top"]], ids)
        for pair, want in zip(row["top"], probs):
            self.assertIsInstance(pair[1], float)
            self.assertTrue(math.isfinite(pair[1]))
            self.assertAlmostEqual(pair[1], want, delta=2e-6)
    def test_known_answers_order_schema_filters_single_and_negative_control(self):
        c = self.fresh()
        (c.rows / "2.top").write_bytes(b"ignored garbage")
        (c.rows / "notes.txt").write_text("ignored")
        (c.rows / "unrelated.st").write_bytes(b"ignored")
        p, out = self.run_ok(c, "--top-k", "3")
        self.assertEqual(p.stderr.count("provenance"), 1)
        self.assertEqual([(r["stream"], r["layer"], r["row"]) for r in out], [
            ("2", 0, 0), ("2", 0, 1), ("2", 2, 0), ("2", 2, 1), ("10", 0, 0), ("10", 2, 0)])
        for r in out:
            self.assertEqual(list(r), ["stream", "row", "position", "token", "kind", "layer", "top"])
            self.assertIsInstance(r["stream"], str)
            self.assertEqual(len(r["top"]), 3)
        self.assertEqual([(r["position"], r["token"], r["kind"]) for r in out[:4]],
                         [(7, 3, 0), (8, 5, 1), (7, 3, 0), (8, 5, 1)])
        self.assertEqual((out[4]["position"], out[4]["token"], out[4]["kind"]), (20, 1, 0))
        exp2, z = math.exp(2), 2 * math.exp(2) + 3 + math.exp(-2)
        self.assert_top(out[0], [1, 4, 0], [exp2 / z, exp2 / z, 1 / z])
        l2 = 0.5 / math.sqrt(0.0625 + 0.75)
        p2 = math.exp(l2) / (math.exp(l2) + 5)
        self.assert_top(out[1], [2, 0, 1], [p2, (1 - p2) / 5, (1 - p2) / 5])
        self.assert_top(out[2], [3, 0, 1], [math.e / (math.e + 5), 1 / (math.e + 5), 1 / (math.e + 5)])
        self.assert_top(out[3], [0, 1, 2], [1 / 6] * 3)
        self.assertEqual(out[4]["top"], out[0]["top"])
        # Defaults, numeric ordering, single base/summary paths, filters, full k and full lens with extra layer.
        p, defaults = self.run_ok(c)
        self.assertEqual(len(defaults), 6)
        self.assertTrue(all(len(r["top"]) == 5 for r in defaults))
        self.assertEqual(len(self.run_ok(c, recording=c.base2)[1]), 4)
        self.assertEqual(self.run_ok(c, recording=str(c.base2) + ".json")[1], self.run_ok(c, recording=c.base2)[1])
        filtered = self.run_ok(c, "--layers", "0")[1]
        self.assertEqual([(r["stream"], r["layer"], r["row"]) for r in filtered],
                         [("2", 0, 0), ("2", 0, 1), ("10", 0, 0)])
        every = self.run_ok(c, "--top-k", "6")[1]
        self.assertEqual([p[0] for p in every[3]["top"]], [0, 1, 2, 3, 4, 5])
        self.assert_top(every[3], [0, 1, 2, 3, 4, 5], [1 / 6] * 6)
        p1, one = self.run_ok(c, "--layers", "0", "--top-k", "1", recording=c.base2)
        self.assertEqual(len(one[0]["top"]), 1)
        self.assertEqual(one[0]["top"][0][0], 1)
        self.assertAlmostEqual(one[0]["top"][0][1], exp2 / z, delta=2e-6)
        self.assertNotEqual(one[0]["top"][0][1], 1.0)
        full = self.fresh(lens=lens_entries() + [("J.1", "BF16", [4, 4], enc("BF16", I4))])
        self.assertEqual(len(self.run_ok(full)[1]), 6)
        self.assertNotIn("Traceback", p1.stderr)
        # Planted transposed J.0: winner becomes token 2 instead of 1.
        bad = self.fresh()
        transposed = [[J0[col][row] for col in range(4)] for row in range(4)]
        write_lens(bad.lens, [("J.2", "BF16", [4, 4], enc("BF16", I4)),
                              ("J.0", "BF16", [4, 4], enc("BF16", transposed))])
        wrong = self.run_ok(bad, "--layers", "0", "--top-k", "1", recording=bad.base2)[1]
        self.assertEqual(wrong[0]["top"][0][0], 2)
        self.assertGreater(abs(wrong[0]["top"][0][1] - exp2 / z), 1e-3)
    def test_root_config_without_text_config_and_missing_gap_key(self):
        c = self.fresh()
        cfg = json.loads((c.model / "config.json").read_text())
        tower = cfg.pop("text_config")
        cfg.update(tower)
        (c.model / "config.json").write_text(json.dumps(cfg))
        summary = Path(str(c.base2) + ".json"); doc = json.loads(summary.read_text())
        del doc["gap"]; summary.write_text(json.dumps(doc))
        out = self.run_ok(c, "--top-k", "3")[1]
        self.assertEqual([r["stream"] for r in out], ["2", "2", "2", "2", "10", "10"])
    def test_epsilon_and_nonuniform_gain_change_probabilities(self):
        c = self.fresh()
        base_prob = self.run_ok(c, "--layers", "0", "--top-k", "1", recording=c.base2)[1][1]["top"][0][1]
        cfg = json.loads((c.model / "config.json").read_text())
        cfg["text_config"]["rms_norm_eps"] = 0.25
        (c.model / "config.json").write_text(json.dumps(cfg))
        got = self.run_ok(c, "--layers", "0", "--top-k", "1", recording=c.base2)[1][1]["top"][0][1]
        l2 = 0.5 / math.sqrt(0.0625 + 0.25)
        want = math.exp(l2) / (math.exp(l2) + 5)
        self.assertAlmostEqual(got, want, delta=2e-6)
        self.assertGreater(abs(got - base_prob), 1e-4)
        flat_gain = self.fresh(norm=(0, 0, 0, 0))
        prob = self.run_ok(flat_gain, "--layers", "0", "--top-k", "1", recording=flat_gain.base2)[1][0]["top"][0][1]
        want_flat = math.e / (2 * math.e + 3 + math.exp(-1))
        self.assertAlmostEqual(prob, want_flat, delta=2e-6)
        self.assertGreater(abs(prob - math.exp(2) / (2 * math.exp(2) + 3 + math.exp(-2))), 1e-3)
    def indexed_case(self, **kwargs):
        c = self.fresh(identity=False, tied=True)
        model = c.model
        (model / "model.safetensors").unlink()
        tensor_file(model / "shard-a.safetensors", [
            ("model.language_model.norm.weight", "F32", [4], enc("F32", [-0.5, 1, 0, 0]))])
        tensor_file(model / "shard-b.safetensors", [
            ("model.language_model.embed_tokens.weight", "F16", [6, 4], enc("F16", HEAD))])
        wm = {"model.language_model.norm.weight": "shard-a.safetensors",
              "model.language_model.embed_tokens.weight": "shard-b.safetensors"}
        if kwargs.get("weight_map") is not None:
            wm = kwargs["weight_map"]
        index = {"metadata": {"total_size": 92}, "weight_map": wm}
        raw = kwargs.get("index_raw")
        (model / "model.safetensors.index.json").write_text(
            raw if raw is not None else json.dumps(index, separators=(",", ":")))
        return c
    def test_indexed_tied_split_f16_f32_identity_j_and_missing_identity(self):
        c = self.indexed_case()
        flags = ["--model-id", "example/model", "--revision", "abc123"]
        out = self.run_ok(c, *flags, "--top-k", "3")[1]
        exp2 = math.exp(2)
        z = 2 * exp2 + 3 + math.exp(-2)
        self.assert_top(out[0], [1, 4, 0], [exp2 / z, exp2 / z, 1 / z])
        self.assert_top(out[2], [3, 0, 1], [math.e / (math.e + 5), 1 / (math.e + 5), 1 / (math.e + 5)])
        identity = self.run_ok(c, *flags, "--layers", "2", "--top-k", "1", recording=c.base2)[1]
        self.assert_top(identity[0], [3], [math.e / (math.e + 5)])
        self.assert_top(identity[1], [0], [1 / 6])
        self.refuse(c, "MissingModelIdentity")
        self.refuse(c, "MissingModelIdentity", "--model-id", "example/model")
    def test_high_magnitude_logits_use_stable_softmax(self):
        c = self.fresh(norm=(-0.5, 1, 0, 1024.0))
        p, out = self.run_ok(c, "--layers", "2", "--top-k", "2", recording=c.base2)
        self.assertEqual([pair[0] for pair in out[0]["top"]], [3, 0])
        self.assertAlmostEqual(out[0]["top"][0][1], 1.0, delta=2e-6)
        self.assertAlmostEqual(out[0]["top"][1][1], 0.0, delta=2e-6)
        self.assertNotIn("Infinity", p.stdout)
        self.assertNotIn("NaN", p.stdout)
    def test_vocabulary_crosses_tile_boundary(self):
        head = [[0, 0, 0, 0] for _ in range(4100)]
        head[4096] = [0, 0, 0, 2048]
        c = self.fresh(vocab=4100, norm=(0, 0, 0, 0), head=head)
        _, out = self.run_ok(c, "--layers", "2", "--top-k", "2", recording=c.base2)
        self.assertEqual([pair[0] for pair in out[0]["top"]], [4096, 0])
        self.assertAlmostEqual(out[0]["top"][0][1], 1.0, delta=2e-6)
        self.assertAlmostEqual(out[0]["top"][1][1], 0.0, delta=2e-6)
    def test_lens_refusals(self):
        for kw in [{"metadata": None}, {"metadata": {**META, "fit_settings": ""}},
                   {"metadata": {k: v for k, v in META.items() if k != "fit_settings"}}]:
            c = self.fresh()
            write_lens(c.lens, metadata=kw["metadata"])
            self.refuse(c, "BadLensMetadata")
        for field, value, category in [("model_id", "other/model", "LensModelMismatch"),
                                       ("revision", "other", "LensRevisionMismatch")]:
            c = self.fresh()
            write_lens(c.lens, metadata={**META, field: value})
            self.refuse(c, category)
        c = self.fresh()
        write_lens(c.lens, [])
        self.refuse(c, "EmptyLens")
        for name in ["bad", "J.02", "J.\uff12", "J.4294967296"]:
            c = self.fresh()
            write_lens(c.lens, [("J.2", "BF16", [4, 4], enc("BF16", I4)), (name, "BF16", [4, 4], enc("BF16", I4))])
            self.refuse(c, "BadLensLayerName", reason=name)
        c = self.fresh()
        write_lens(c.lens, [("J.2", "BF16", [4, 4], enc("BF16", I4)),
                            ("J." + "9" * 4301, "BF16", [4, 4], enc("BF16", I4))])
        p = self.refuse(c, "BadLensLayerName")
        self.assertIn(str(c.lens), p.stderr)
        self.assertLess(len(p.stderr), 400)
        c = self.fresh()
        write_raw(c.lens, b'{"__metadata__":{"model_id":"example/model","revision":"abc123",'
                         b'"fit_settings":"f"},"J.0":{"dtype":"BF16","shape":[4,4],'
                         b'"data_offsets":[0,32]},"J.0":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}',
                  enc("BF16", I4))
        self.refuse(c, "BadSafetensors")
        c = self.fresh()
        write_raw(c.lens, b"{not json", b"")
        self.refuse(c, "BadSafetensors")
        c = self.fresh()
        write_lens(c.lens, lens_entries() + [("J.3", "BF16", [4, 4], enc("BF16", I4))])
        self.refuse(c, "LensLayerOutOfRange", "--layers", "0")
        c = self.fresh()
        f16 = enc("F16", I4)
        write_lens(c.lens, [("J.0", "F16", [4, 4], f16)])
        self.refuse(c, "LensDTypeMismatch")
        for shape, vals in [([4], [0] * 4), ([2, 2, 4], [0] * 16), ([2, 8], [0] * 16), ([5, 5], [0] * 25)]:
            c = self.fresh()
            write_lens(c.lens, [("J.0", "BF16", shape, enc("BF16", vals))])
            self.refuse(c, "LensWidthMismatch")
        c = self.fresh()
        write_raw(c.lens, {"__metadata__": META, "J.0": {"dtype": "BF16", "shape": [4, 4],
                  "data_offsets": [0, 31]}}, enc("BF16", I4))
        self.refuse(c, "BadSafetensors")
        c = self.fresh()
        write_raw(c.lens, {"__metadata__": META, "J.0": {"dtype": "BF16", "shape": [4, 4],
                  "data_offsets": [0, 32]}}, enc("BF16", I4)[:31])
        self.refuse(c, "BadSafetensors")
        c = self.fresh()
        c.lens.write_bytes(b"\x01\x00\x00" + b"{}")
        self.refuse(c, "BadSafetensors")
        c = self.fresh()
        write_lens(c.lens, [("J.2", "BF16", [4, 4], enc("BF16", I4))])
        self.refuse(c, "MissingLensLayer", reason="0")
        c = self.fresh()
        write_lens(c.lens, [("J.2", "BF16", [4, 4], enc("BF16", I4)), ("J.1", "BF16", [4, 4], enc("BF16", I4))])
        self.refuse(c, "MissingLensLayer", "--layers", "0", reason="0")
        c = self.fresh()
        write_lens(c.lens, lens_entries() + [("J.1", "BF16", [4, 4], enc("BF16", I4))])
        self.refuse(c, "MissingRecordedLayer", "--layers", "1", reason="1")
    def test_recording_refusals(self):
        for suffix in [".tok", ".pos", ".kind", ".st"]:
            for action in ("short", "trail", "missing"):
                c = self.fresh()
                path = Path(str(c.base2) + suffix)
                if action == "missing":
                    path.unlink()
                elif action == "short":
                    path.write_bytes(path.read_bytes()[:-1])
                else:
                    path.write_bytes(path.read_bytes() + b"\x00")
                self.refuse(c, "BadRecordingSize", reason=suffix)
        c = self.fresh()
        Path(str(c.base2) + ".json").unlink()
        self.refuse(c, "BadRecordingSummary")
        c = self.fresh()
        (c.rows / "5.st").write_bytes(b"orphan")
        self.refuse(c, "BadRecordingSummary")
        c = self.fresh()
        write_rec(c.rows / "3", rows=1, first_row=20, prompt_len=21, taps=[0, 2], tokens=[1],
                  positions=[20], kinds=[0], features=[[E0, E3]])
        (c.rows / "03.st").write_bytes(b"orphan")
        self.refuse(c, "BadRecordingSummary")
        empty = self.root / "empty_run"
        empty.mkdir()
        self.refuse(self.fresh(), "BadRecordingSummary", recording=empty)
        for mutate, category in [
            ({"row_bytes": 15}, "RecordingWidthMismatch"), ({"dtype": "f16"}, "RecordingDTypeMismatch"),
            ({"gap": "a one-token round"}, "RecordingGap"), ({"rows": True}, "BadRecordingSummary"),
            ({"rows": 0}, "BadRecordingSummary"), ({"rows": "2"}, "BadRecordingSummary"),
            ({"taps": [2, 0, 0]}, "BadRecordingSummary"), ({"taps": []}, "BadRecordingSummary"),
            ({"taps": [2, 9]}, "RecordingLayerOutOfRange"),
            ({"pad": json.loads("[" * 128 + "]" * 128)}, "BadRecordingSummary")]:
            c = self.fresh()
            path = Path(str(c.base2) + ".json")
            doc = json.loads(path.read_text())
            doc.update(mutate)
            path.write_text(json.dumps(doc))
            self.refuse(c, category, reason="a one-token round" if "gap" in mutate else None)
        c = self.fresh()
        Path(str(c.base2) + ".json").write_text("{bad")
        self.refuse(c, "BadRecordingSummary")
        for tokens, positions, kinds, category in [
            ([3, 6], [7, 8], [0, 1], "BadRecordingToken"),
            ([3, 5], [7, 9], [0, 1], "BadRecordingPosition"),
            ([3, 5], [7, 8], [0, 0], "BadRecordingKind"),
            ([3, 5], [7, 8], [0, 2], "BadRecordingKind")]:
            c = self.fresh()
            write_rec(c.base2, rows=2, first_row=7, prompt_len=8, taps=[2, 0], tokens=tokens,
                      positions=positions, kinds=kinds, features=[[E3, E0], [ZERO, HALF_E1]])
            self.refuse(c, category)
        for key, value in [("model_id", "other/model"), ("revision", "other"), ("hidden_size", 5)]:
            c = self.fresh()
            path = Path(str(c.base2) + ".json")
            doc = json.loads(path.read_text())
            doc[key] = value
            path.write_text(json.dumps(doc))
            self.refuse(c, "RecordingIdentityMismatch")
        c = self.fresh()
        for base in (c.base2, c.base10):
            path = Path(str(base) + ".json")
            doc = json.loads(path.read_text())
            doc.update(model_id="example/model", revision="abc123", hidden_size=4,
                       pad=json.loads("[" * 127 + "]" * 127))
            path.write_text(json.dumps(doc))
        p, _ = self.run_ok(c)
        self.assertNotIn("provenance", p.stderr)
        bad_second = self.fresh()
        Path(str(bad_second.base10) + ".st").unlink()
        self.refuse(bad_second, "BadRecordingSize", recording=bad_second.rows)
    def test_model_config_identity_and_tensor_refusals(self):
        c = self.fresh(identity=False)
        self.refuse(c, "MissingModelIdentity")
        self.refuse(c, "MissingModelIdentity", "--model-id", "example/model")
        self.refuse(c, "MissingModelIdentity", "--revision", "abc123")
        c = self.fresh()
        self.refuse(c, "ModelIdentityConflict", "--model-id", "other/model")
        self.refuse(c, "ModelIdentityConflict", "--revision", "other")
        self.refuse(c, "MissingModelIdentity", "--model-id", "")
        for eps in [0, -1, "x", True, None, 1e50, 1e-60]:
            c = self.fresh()
            cfg = json.loads((c.model / "config.json").read_text())
            if eps is None:
                del cfg["text_config"]["rms_norm_eps"]
            else:
                cfg["text_config"]["rms_norm_eps"] = eps
            (c.model / "config.json").write_text(json.dumps(cfg))
            self.refuse(c, "BadModelConfig", reason="rms_norm_eps")
        for extra, tower, category, reason in [
            ({"model_type": "llama"}, None, "UnsupportedModel", "model_type"),
            ({"quantization_config": {"quant_method": "gptq"}}, None, "UnsupportedModel", "quantization_config"),
            ({"tie_word_embeddings": True}, None, None, None)]:
            c = self.fresh()
            cfg = json.loads((c.model / "config.json").read_text())
            if extra:
                cfg.update(extra)
            if tower:
                cfg["text_config"].update(tower)
            (c.model / "config.json").write_text(json.dumps(cfg))
            if category:
                self.refuse(c, category, reason=reason)
            else:
                p = self.refuse(c, "BadTiedHead", reason="tie_word_embeddings")
                self.assertIn(str(c.model / "config.json"), p.stderr)
        scale_keys = ("logit_scale", "logits_scale", "logit_scaling", "logits_scaling", "output_multiplier")
        softcap_keys = ("logit_softcap", "logits_softcap", "logit_softcapping", "final_logit_softcap",
                        "final_logit_softcapping", "softcap")
        for keys, value in ((scale_keys, 2), (softcap_keys, 30)):
            for key in keys:
                c = self.fresh()
                cfg = json.loads((c.model / "config.json").read_text())
                cfg["text_config"][key] = value
                (c.model / "config.json").write_text(json.dumps(cfg))
                self.refuse(c, "UnsupportedModel", reason=key)
        c = self.fresh()
        cfg = json.loads((c.model / "config.json").read_text())
        cfg["text_config"].update({key: 1 for key in scale_keys})
        cfg["text_config"].update({key: 0 for key in softcap_keys})
        (c.model / "config.json").write_text(json.dumps(cfg))
        self.run_ok(c)
        c = self.fresh(tied=False)
        tensor_file(c.model / "model.safetensors", [
            ("model.language_model.norm.weight", "BF16", [4], enc("BF16", [-0.5, 1, 0, 0])),
            ("model.language_model.embed_tokens.weight", "BF16", [6, 4], enc("BF16", HEAD))])
        self.refuse(c, "MissingModelTensor", reason="lm_head.weight")
        c = self.fresh()
        tensor_file(c.model / "model.safetensors", [("lm_head.weight", "BF16", [6, 4], enc("BF16", HEAD))])
        self.refuse(c, "MissingModelTensor", reason="norm")
        c = self.fresh(tied=True)
        tensor_file(c.model / "model.safetensors", [
            ("model.language_model.norm.weight", "BF16", [4], enc("BF16", [-0.5, 1, 0, 0])),
            ("lm_head.weight", "BF16", [6, 4], enc("BF16", HEAD))])
        self.refuse(c, "MissingModelTensor", reason="embed_tokens")
        c = self.fresh()
        tensor_file(c.model / "model.safetensors", [
            ("model.language_model.norm.weight", "BF16", [3], enc("BF16", [0, 0, 0])),
            ("lm_head.weight", "BF16", [6, 4], enc("BF16", HEAD))])
        self.refuse(c, "ModelShapeMismatch", reason="norm")
        c = self.fresh()
        tensor_file(c.model / "model.safetensors", [
            ("model.language_model.norm.weight", "BF16", [4], enc("BF16", [-0.5, 1, 0, 0])),
            ("lm_head.weight", "BF16", [6, 5], enc("BF16", [0] * 30))])
        self.refuse(c, "ModelShapeMismatch", reason="lm_head")
        c = self.fresh()
        tensor_file(c.model / "model.safetensors", [
            ("model.language_model.norm.weight", "I32", [4], enc("F32", [0, 0, 0, 0])),
            ("lm_head.weight", "BF16", [6, 4], enc("BF16", HEAD))])
        self.refuse(c, "ModelDTypeMismatch", reason="norm")
        c = self.fresh()
        tensor_file(c.model / "model.safetensors", [
            ("model.language_model.norm.weight", "BF16", [4], enc("BF16", [-0.5, 1, 0, 0])),
            ("lm_head.weight", "F64", [6, 4], enc("F64", [0] * 24))])
        self.refuse(c, "ModelDTypeMismatch", reason="lm_head")
        c = self.fresh()
        (c.model / "model.safetensors").write_bytes(b"\x05\x00\x00")
        self.refuse(c, "BadSafetensors")
        for key, width in (("lm_head.bias", 6), ("model.norm.bias", 4),
                           ("model.language_model.norm.bias", 4),
                           ("model.language_model.lm_head.bias", 6), ("language_model.lm_head.bias", 6)):
            c = self.fresh()
            tensor_file(c.model / "model.safetensors", [
                ("model.language_model.norm.weight", "BF16", [4], enc("BF16", [-0.5, 1, 0, 0])),
                ("lm_head.weight", "BF16", [6, 4], enc("BF16", HEAD)),
                (key, "F32", [width], enc("F32", [0.0] * width))])
            self.refuse(c, "UnsupportedModel", reason=key)
        indexed = self.indexed_case()
        for wm in [{"model.language_model.norm.weight": "../escape.safetensors",
                    "model.language_model.embed_tokens.weight": "shard-b.safetensors"},
                   {"model.language_model.norm.weight": "/abs.safetensors",
                    "model.language_model.embed_tokens.weight": "shard-b.safetensors"},
                   {"model.language_model.norm.weight": "shard-a.safetensors",
                    "model.language_model.embed_tokens.weight": "missing.safetensors"},
                   {"model.language_model.norm.weight": "shard-b.safetensors",
                    "model.language_model.embed_tokens.weight": "shard-b.safetensors"}]:
            c = self.indexed_case(weight_map=wm)
            self.refuse(c, "BadShardIndex", "--model-id", "example/model", "--revision", "abc123")
        c = self.indexed_case(index_raw='{"weight_map":{"a":"s","a":"s"}}')
        self.refuse(c, "BadShardIndex", "--model-id", "example/model", "--revision", "abc123")
        c = self.indexed_case(index_raw="{bad")
        self.refuse(c, "BadShardIndex", "--model-id", "example/model", "--revision", "abc123")
        flags = ["--model-id", "example/model", "--revision", "abc123"]
        c = self.indexed_case(weight_map={
            "model.language_model.norm.weight": "shard-a.safetensors",
            "model.language_model.embed_tokens.weight": "shard-b.safetensors",
            "lm_head.bias": "shard-b.safetensors"})
        self.refuse(c, "UnsupportedModel", *flags, reason="lm_head.bias")
        c = self.indexed_case()
        tensor_file(c.model / "shard-b.safetensors", [
            ("model.language_model.embed_tokens.weight", "F16", [6, 4], enc("F16", HEAD)),
            ("lm_head.bias", "F32", [6], enc("F32", [0.0] * 6))])
        self.refuse(c, "UnsupportedModel", *flags, reason="lm_head.bias")
        for maker in ("lens", "norm", "head", "recording", "overflow"):
            c = self.fresh()
            nan = struct.pack("<H", 0x7fc0)
            norm_entry = ("model.language_model.norm.weight", "BF16", [4], enc("BF16", [-0.5, 1, 0, 0]))
            head_entry = ("lm_head.weight", "BF16", [6, 4], enc("BF16", HEAD))
            if maker == "lens":
                write_lens(c.lens, [("J.2", "BF16", [4, 4], enc("BF16", I4)),
                                    ("J.0", "BF16", [4, 4], nan * 16)])
            elif maker == "norm":
                tensor_file(c.model / "model.safetensors", [norm_entry[:3] + (nan * 4,), head_entry])
            elif maker == "head":
                tensor_file(c.model / "model.safetensors", [norm_entry, head_entry[:3] + (nan * 24,)])
            elif maker == "overflow":
                write_rec(c.base2, rows=2, first_row=7, prompt_len=8, taps=[2, 0], tokens=[3, 5],
                          positions=[7, 8], kinds=[0, 1],
                          features=[[[2.0 ** 70, 0, 0, 0], [2.0 ** 70, 0, 0, 0]], [ZERO, HALF_E1]])
            else:
                Path(str(c.base2) + ".st").write_bytes(nan * 8 + enc("BF16", [ZERO, HALF_E1]))
            p = self.refuse(c, "NonFiniteReadout")
            self.assertNotIn("RuntimeWarning", p.stderr)
    def test_selection_syntax_and_help_refusals(self):
        c = self.fresh()
        for bad in ["", "0,", ",0", "0,0", "01", "-1", "0, 1", "\uff12"]:
            self.refuse(c, "BadLayerFilter", "--layers", bad)
        self.refuse(c, "MissingRecordedLayer", "--layers", "9")
        for bad in ["0", "7", "-1"]:
            self.refuse(c, "BadTopK", "--top-k", bad)
        for args, code in [(["--top-k", "x"], 2), (["--record", "x"], 2), ([], 2)]:
            argv = [sys.executable, "-B", str(TOOL)]
            if args:
                argv += ["--recording", str(c.rows), "--model", str(c.model), "--lens", str(c.lens), *args]
            p = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, code, (argv, p.stderr))
            self.assertEqual(p.stdout, "")
            self.assertNotIn("Traceback", p.stderr)
        p = self.refuse(c, "BadLayerFilter", "--layers", "9" * 4301)
        self.assertLess(len(p.stderr), 400)
        help_run = self.cli("--help")
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("--recording", help_run.stdout)
        self.assertIn("--top-k", help_run.stdout)
    def test_closed_stdout_pipe_exits_cleanly(self):
        c = self.fresh()
        p = subprocess.Popen([sys.executable, "-B", str(TOOL), "--recording", str(c.base10),
                              "--model", str(c.model), "--lens", str(c.lens)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p.stdout.close()
        code = p.wait(timeout=30); err = p.stderr.read(); p.stderr.close()
        self.assertEqual(code, 1, err)
        self.assertNotIn("Traceback", err)
        self.assertNotIn("Exception ignored in", err)
        self.assertIn("BrokenPipe", err)
    def test_closed_stdout_pipe_help_and_late_failure(self):
        c = self.fresh()
        big = [2.0 ** 70, 0, 0, 0]
        write_rec(c.base10, rows=1, first_row=20, prompt_len=21, taps=[0, 2], tokens=[1],
                  positions=[20], kinds=[0], features=[[big, big]])
        base = [sys.executable, "-B", str(TOOL)]
        base_u = [sys.executable, "-B", "-u", str(TOOL)]
        args = ["--recording", str(c.rows), "--model", str(c.model), "--lens", str(c.lens)]
        for argv in (base + ["--help"], base + args, base_u + ["--help"]):
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p.stdout.close()
            code = p.wait(timeout=30); err = p.stderr.read(); p.stderr.close()
            self.assertEqual(code, 1, (argv, err))
            self.assertIn("BrokenPipe", err)
            self.assertNotIn("Traceback", err)
            self.assertNotIn("Exception ignored in", err)
        normal_help = self.cli("--help"); self.assertEqual((normal_help.returncode, normal_help.stderr), (0, ""))
    def test_stdout_file_size_oserror_for_help_and_readout(self):
        if resource is None or not hasattr(resource, "RLIMIT_FSIZE"): self.skipTest("RLIMIT_FSIZE unavailable")
        c = self.fresh()
        envs = (None, {**os.environ, "PYTHONUNBUFFERED": "1"})
        for bound in (0, 1, 32):
            limit = ('import os,sys,signal,resource; signal.signal(signal.SIGXFSZ,signal.SIG_IGN); '
                     'resource.setrlimit(resource.RLIMIT_FSIZE,(%d,%d)); '
                     'os.execv(sys.executable,[sys.executable,"-B"]+sys.argv[1:])' % (bound, bound))
            base = [sys.executable, "-B", "-c", limit, str(TOOL)]
            args = ["--recording", str(c.base10), "--model", str(c.model), "--lens", str(c.lens)]
            for argv in (base + ["--help"], base + args):
                for env in envs:
                    with tempfile.TemporaryFile(dir=self.root) as out:
                        p = subprocess.run(argv, stdout=out, stderr=subprocess.PIPE, text=True, timeout=30, env=env)
                        out.seek(0); data = out.read()
                    self.assertEqual(p.returncode, 1, (bound, env, argv, data, p.stderr))
                    self.assertIn("IOError", p.stderr)
                    self.assertNotIn("Traceback", p.stderr)
                    self.assertNotIn("Exception ignored in", p.stderr)
                    self.assertNotIn(b"\n", data)
if __name__ == "__main__":
    unittest.main()
