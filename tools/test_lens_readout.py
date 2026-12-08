import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import lens_readout

EPS = 1e-6
HEAD = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.5, 0.5, 0, 0], [-1, 0, 0, 0]]
SHIFT = [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
ROWS = [[[4, 2, 1, 0], [1, 0, 4, 2]], [[0, 1, 0, -2], [-1, 0, 2, 0.5]]]
LENS_META = {"model_id": "example/model", "revision": "abc123", "fit_settings": "250 windows"}


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def write_safetensors(path, tensors, metadata=None):
    header, blobs, at = {}, [], 0
    if metadata:
        header["__metadata__"] = metadata
    for name, (dtype, values) in tensors.items():
        array = np.asarray(values, np.float32)
        raw = bf16(array) if dtype == "BF16" else array.astype("<f4").tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def write_model(folder, norm):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"text_config": {"rms_norm_eps": EPS}}))
    write_safetensors(folder / "model.safetensors", {
        "model.language_model.norm.weight": ("BF16", norm),
        "lm_head.weight": ("F32", HEAD),
    })


def write_recording(folder, taps, rows):
    rows = np.asarray(rows, np.float32)
    (folder / "0.tok").write_bytes(np.array([11, 12], "<u4").tobytes())
    (folder / "0.pos").write_bytes(np.array([7, 8], "<u4").tobytes())
    (folder / "0.kind").write_bytes(bytes([0, 1]))
    (folder / "0.st").write_bytes(bf16(rows))
    summary = {"rows": len(rows), "first_row": 0, "prompt_len": 8, "taps": taps,
               "row_bytes": rows.shape[1] * rows.shape[2] * 2, "dtype": "bf16", "top_k": 0, "gap": None}
    (folder / "0.json").write_text(json.dumps(summary))
    return folder / "0.json"


class LensReadoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.lens = self.root / "lens.safetensors"
        write_safetensors(self.lens, {"J.1": ("BF16", np.eye(4)), "J.3": ("BF16", SHIFT)}, LENS_META)
        self.model = self.root / "model"
        write_model(self.model, [1, 1, 1, 1])
        self.recorded = write_recording(self.root, [1, 3], ROWS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_tap_reads_through_its_own_lens_matrix(self):
        result = lens_readout.readout(self.recorded, self.lens, self.model, 2)
        self.assertEqual((result["model_id"], result["revision"], result["top_k"]), ("example/model", "abc123", 2))
        rows = [(r["position"], r["token"], r["reply"]) for r in result["rows"]]
        self.assertEqual(rows, [(7, 11, False), (8, 12, True)])
        ids = [[(layer["layer"], layer["ids"]) for layer in row["layers"]] for row in result["rows"]]
        self.assertEqual(ids, [[(1, [0, 4]), (3, [3, 0])], [(1, [1, 4]), (3, [3, 0])]])
        for row, taps in zip(result["rows"], ROWS):
            for layer, h, matrix in zip(row["layers"], taps, (np.eye(4), SHIFT)):
                lensed = np.asarray(matrix, np.float64) @ np.asarray(h, np.float64)
                logits = np.asarray(HEAD, np.float64) @ (lensed / np.sqrt(np.mean(lensed ** 2) + EPS))
                expected = logits[layer["ids"]] - np.log(np.exp(logits).sum())
                np.testing.assert_allclose(layer["logprobs"], expected, rtol=0, atol=1e-5)

    def test_centred_norm_reads_as_its_baked_scale(self):
        centred = self.root / "centred"
        write_model(centred, [0.5, -0.5, 0, 0.25])
        baked = self.root / "baked"
        write_model(baked, [1.5, 0.5, 1, 1.25])
        expected = lens_readout.readout(self.recorded, self.lens, baked, 3)
        self.assertEqual(lens_readout.readout(self.recorded, self.lens, centred, 3, centred=True), expected)
        self.assertNotEqual(lens_readout.readout(self.recorded, self.lens, centred, 3), expected)

    def test_recordings_the_lens_cannot_read_are_refused_by_name(self):
        missing = self.root / "missing"
        missing.mkdir()
        with self.assertRaisesRegex(ValueError, r"no J\.5 for the recording's tap 5"):
            lens_readout.readout(write_recording(missing, [1, 5], ROWS), self.lens, self.model, 2)
        narrow = self.root / "narrow.safetensors"
        write_safetensors(narrow, {"J.1": ("BF16", np.eye(2)), "J.3": ("BF16", np.eye(2))}, LENS_META)
        with self.assertRaisesRegex(ValueError, r"lens J\.1 is not 4 wide"):
            lens_readout.readout(self.recorded, narrow, self.model, 2)
        cut = self.root / "cut.safetensors"
        cut.write_bytes(self.lens.read_bytes()[:-3])
        with self.assertRaisesRegex(ValueError, r"cut\.safetensors: J\.3 holds 29 bytes, not BF16 \[4, 4\]"):
            lens_readout.readout(self.recorded, cut, self.model, 2)
        cut.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, r"cut\.safetensors is not a safetensors file"):
            lens_readout.readout(self.recorded, cut, self.model, 2)
        self.recorded.with_suffix(".st").write_bytes(bf16(ROWS)[:-2])
        with self.assertRaisesRegex(ValueError, r"0\.st holds 30 bytes, not 2 rows of 16"):
            lens_readout.readout(self.recorded, self.lens, self.model, 2)

    def test_command_line_prints_the_readout(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lens_readout.main([str(self.recorded), "--lens", str(self.lens), "--model", str(self.model),
                               "--top-k", "2"])
        self.assertEqual(json.loads(out.getvalue()), lens_readout.readout(self.recorded, self.lens, self.model, 2))


if __name__ == "__main__":
    unittest.main()
