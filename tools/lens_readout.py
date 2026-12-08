#!/usr/bin/env python3
"""Read a --record stream through a Jacobian lens: each row's top-k next tokens at every recorded tap."""

import argparse
import json
from pathlib import Path
import re
import struct
import sys

import numpy as np

STORED = {"BF16": "bf16", "F16": "f16", "F32": "f32"}
ROW_SIZES = {"bf16": 2, "f16": 2, "f32": 4}
NORMS = ("model.norm.weight", "model.language_model.norm.weight")
HEADS = ("lm_head.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight")
LAYER = re.compile(r"J\.(0|[1-9][0-9]*)")
BLOCK = 128


def floats(raw, dtype):
    if dtype == "bf16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, "<f2" if dtype == "f16" else "<f4").astype(np.float32)


class Safetensors:
    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise ValueError(f"{self.path.name} is not a safetensors file")
            size, = struct.unpack("<Q", raw)
            header = json.loads(f.read(size))
        self.start = 8 + size
        self.metadata = header.pop("__metadata__", None) or {}
        self.entries = header

    def tensor(self, name):
        entry = self.entries[name]
        dtype = STORED.get(entry["dtype"])
        if dtype is None:
            raise ValueError(f"{self.path.name}: {name} is {entry['dtype']}, not a float tensor")
        begin, end = entry["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.start + begin)
            raw = f.read(end - begin)
        if len(raw) != int(np.prod(entry["shape"])) * ROW_SIZES[dtype]:
            raise ValueError(f"{self.path.name}: {name} holds {len(raw)} bytes, not {entry['dtype']} {entry['shape']}")
        return floats(raw, dtype).reshape(entry["shape"])


def lens_layers(lens):
    for key in ("model_id", "revision", "fit_settings"):
        value = lens.metadata.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"the lens names no {key}")
    layers = {}
    for name, entry in lens.entries.items():
        match = LAYER.fullmatch(name)
        if match is None:
            raise ValueError(f"lens tensor {name} is not J.<layer>")
        shape = entry["shape"]
        if entry["dtype"] != "BF16" or len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"lens {name} is {entry['dtype']} {shape}, not a square BF16 matrix")
        layers[int(match.group(1))] = name
    if not layers:
        raise ValueError("the lens holds no matrices")
    return layers


def recording(path):
    path = Path(path)
    summary = json.loads(path.read_text())
    rows, taps, dtype, row_bytes = summary["rows"], summary["taps"], summary["dtype"], summary["row_bytes"]
    if rows == 0:
        raise ValueError(f"{path.name} holds no rows")
    if dtype not in ROW_SIZES or not taps or row_bytes % (len(taps) * ROW_SIZES[dtype]):
        raise ValueError(f"{path.name}: {row_bytes}-byte {dtype} rows do not split into {len(taps)} taps")

    def part(ext, size):
        raw = path.with_suffix(ext).read_bytes()
        if len(raw) != rows * size:
            raise ValueError(f"{path.with_suffix(ext).name} holds {len(raw)} bytes, not {rows} rows of {size}")
        return raw

    width = row_bytes // (len(taps) * ROW_SIZES[dtype])
    return {
        "taps": taps,
        "tokens": np.frombuffer(part(".tok", 4), "<u4"),
        "positions": np.frombuffer(part(".pos", 4), "<u4"),
        "reply": np.frombuffer(part(".kind", 1), "u1") == 1,
        "rows": floats(part(".st", row_bytes), dtype).reshape(rows, len(taps), width),
    }


def model_tensors(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    eps = config.get("rms_norm_eps", (config.get("text_config") or {}).get("rms_norm_eps"))
    if eps is None:
        raise ValueError("config.json names no rms_norm_eps")
    files = {}
    for path in sorted(folder.glob("*.safetensors")):
        file = Safetensors(path)
        files.update((name, file) for name in file.entries)

    def first(names):
        for name in names:
            if name in files:
                return files[name].tensor(name)
        raise ValueError(f"the checkpoint holds none of {', '.join(names)}")

    return first(NORMS), first(HEADS), float(eps)


def top(rows, lens, norm, head, eps, k):
    lensed = rows @ lens.T
    normed = lensed / np.sqrt(np.mean(lensed * lensed, axis=1, keepdims=True) + eps) * norm
    logits = normed @ head.T
    ids = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    picked = np.take_along_axis(logits, ids, axis=1)
    order = np.lexsort((ids, -picked), axis=1)
    ids, picked = np.take_along_axis(ids, order, axis=1), np.take_along_axis(picked, order, axis=1)
    peak = logits.max(axis=1, keepdims=True)
    total = peak + np.log(np.exp(logits - peak).sum(axis=1, keepdims=True))
    return ids, picked - total


def readout(recording_path, lens_path, model, k, centred=False):
    rec = recording(recording_path)
    lens = Safetensors(lens_path)
    layers = lens_layers(lens)
    width = rec["rows"].shape[2]
    for tap in rec["taps"]:
        if tap not in layers:
            raise ValueError(f"the lens has no J.{tap} for the recording's tap {tap}")
        if lens.entries[layers[tap]]["shape"][0] != width:
            raise ValueError(f"lens {layers[tap]} is not {width} wide like the recording's rows")
    norm, head, eps = model_tensors(model)
    if norm.shape != (width,) or head.ndim != 2 or head.shape[1] != width:
        raise ValueError(f"the checkpoint's norm {norm.shape} and head {head.shape} do not read {width}-wide rows")
    if not 1 <= k <= head.shape[0]:
        raise ValueError(f"top-k {k} is outside 1..{head.shape[0]}")
    if centred:
        norm = norm + 1
    out = [{"position": int(p), "token": int(t), "reply": bool(r), "layers": []}
           for p, t, r in zip(rec["positions"], rec["tokens"], rec["reply"])]
    for i, tap in enumerate(rec["taps"]):
        matrix = lens.tensor(layers[tap])
        for start in range(0, len(out), BLOCK):
            ids, logprobs = top(rec["rows"][start:start + BLOCK, i], matrix, norm, head, eps, k)
            for row, a, b in zip(out[start:start + BLOCK], ids.tolist(), logprobs.tolist()):
                row["layers"].append({"layer": tap, "ids": a, "logprobs": b})
    meta = lens.metadata
    return {"model_id": meta["model_id"], "revision": meta["revision"], "top_k": k, "rows": out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="a stream's <n>.json from --record")
    parser.add_argument("--lens", type=Path, required=True, help="safetensors of BF16 J.<layer> matrices")
    parser.add_argument("--model", type=Path, required=True, help="checkpoint folder with config.json and safetensors")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--centred-norm", action="store_true",
                        help="the final norm scales by 1 + w, as Qwen3.5 stores it")
    args = parser.parse_args(argv)
    try:
        result = readout(args.recording, args.lens, args.model, args.top_k, args.centred_norm)
    except (OSError, KeyError, ValueError) as e:
        parser.exit(1, f"lens_readout: {e}\n")
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
