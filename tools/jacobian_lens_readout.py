"""Read a TensorFold --record stream through a Jacobian lens: top-k tokens per layer and position, offline.

NumPy and the Python standard library only; this tool never imports or runs the engine.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

MAX_HEADER = 64 << 20
LENS_FORMAT = "tensorfold-jacobian-lens-v1"


class Refusal(Exception):
    """A recording, lens or model the readout must not mix."""


def bf16_to_float64(bits: np.ndarray) -> np.ndarray:
    """BF16 bit patterns widened exactly: the value is the high half of a float32."""
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def values(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return bf16_to_float64(np.frombuffer(raw, dtype="<u2"))
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float64)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float64)
    raise Refusal(f"unsupported safetensors dtype {dtype!r}; BF16, F16 and F32 are read")


def read_header(path: str) -> tuple[dict, int, int]:
    """The safetensors JSON and the data region's start and end; nothing else is read."""
    size = os.path.getsize(path)
    if size < 8:
        raise Refusal(f"{path}: shorter than a safetensors header")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n == 0 or n > MAX_HEADER or n > size - 8:
            raise Refusal(f"{path}: bad safetensors header length {n}")
        try:
            head = json.loads(f.read(n).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise Refusal(f"{path}: malformed safetensors header ({e})") from e
    if not isinstance(head, dict):
        raise Refusal(f"{path}: safetensors header is not an object")
    return head, 8 + n, size


def entry(head: dict, path: str, name: str) -> tuple[str, tuple, int, int]:
    e = head.get(name)
    if not isinstance(e, dict):
        raise Refusal(f"{path}: no tensor {name}")
    dtype, shape, offs = e.get("dtype"), e.get("shape"), e.get("data_offsets")
    if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offs, list) or len(offs) != 2:
        raise Refusal(f"{path}: tensor {name} has no dtype, shape and data_offsets")
    if not all(isinstance(x, int) and x >= 0 for x in shape + offs):
        raise Refusal(f"{path}: tensor {name} has a non-integer shape or offset")
    return dtype, tuple(shape), offs[0], offs[1]


def tensor(path: str, head: dict, base: int, size: int, name: str, shape: tuple | None = None) -> np.ndarray:
    dtype, got, begin, end = entry(head, path, name)
    if shape is not None and got != shape:
        raise Refusal(f"{path}: tensor {name} is {got}, not {shape}")
    expected = int(np.prod(got)) * {"BF16": 2, "F16": 2, "F32": 4}.get(dtype, 0)
    if end < begin or end - begin != expected or base + end > size:
        raise Refusal(f"{path}: tensor {name} bytes do not fit the file")
    with open(path, "rb") as f:
        f.seek(base + begin)
        raw = f.read(end - begin)
    if len(raw) != end - begin:
        raise Refusal(f"{path}: tensor {name} is truncated")
    return values(raw, dtype).reshape(got)


def shards(model: str) -> list[str]:
    if os.path.isfile(model):
        return [model]
    if not os.path.isdir(model):
        raise Refusal(f"{model}: no such model directory")
    index = os.path.join(model, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, "r", encoding="utf-8") as f:
            doc = json.load(f)
        weight_map = doc.get("weight_map") if isinstance(doc, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise Refusal(f"{index}: no weight_map")
        found = []
        for name in sorted(set(weight_map.values())):
            if not isinstance(name, str) or os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
                raise Refusal(f"{index}: unsafe shard name {name!r}")
            path = os.path.join(model, name)
            if not os.path.isfile(path):
                raise Refusal(f"{path}: the index names a missing shard")
            found.append(path)
        return found
    found = sorted(os.path.join(model, n) for n in os.listdir(model) if n.endswith(".safetensors"))
    if not found:
        raise Refusal(f"{model}: no .safetensors file")
    return found


class Model:
    """The final RMSNorm weight and the unembedding matrix, with optional token labels."""

    NORM = ("model.norm.weight", "model.language_model.norm.weight", "language_model.model.norm.weight", "norm.weight")
    HEAD = ("lm_head.weight", "model.language_model.lm_head.weight", "language_model.lm_head.weight")
    EMBED = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "language_model.model.embed_tokens.weight", "embed_tokens.weight")

    def __init__(self, path: str, vocab: str | None = None):
        self.path = path
        self.index: dict[str, tuple[str, dict, int, int]] = {}
        for shard in shards(path):
            head, base, size = read_header(shard)
            for name in head:
                if name == "__metadata__":
                    continue
                if name in self.index:
                    raise Refusal(f"{name}: the same tensor in two shards")
                self.index[name] = (shard, head, base, size)
        self.hidden = self._hidden()
        self.norm_name = self._name(self.NORM)
        if self.norm_name is None:
            raise Refusal(f"{path}: no final RMSNorm weight")
        self.norm = self._one(self.NORM, (self.hidden,), "final RMSNorm weight")
        if self._zero_centered():
            self.norm = self.norm + 1.0
        self.head = self._one(self.HEAD + self.EMBED, (None, self.hidden), "unembedding matrix", vocab_ok=True)
        if self.head.shape[0] < 1:
            raise Refusal(f"{path}: the unembedding matrix has no rows")
        self.eps = self._eps()
        self.labels = self._labels(vocab)
        self.model_id, self.revision = self._identity()

    def _hidden(self) -> int:
        cfg = self._config()
        hidden = cfg.get("hidden_size")
        if isinstance(hidden, int) and hidden > 0:
            return hidden
        # no usable config: the final norm's one-dimensional weight is the width
        for name in self.NORM:
            if name in self.index:
                shard, head, base, size = self.index[name]
                _, shape, _, _ = entry(head, shard, name)
                if len(shape) == 1:
                    return shape[0]
        raise Refusal(f"{self.path}: no hidden size in config.json or the final norm")

    def _config(self) -> dict:
        doc = self._root_config()
        if isinstance(doc.get("text_config"), dict):
            return doc["text_config"]
        return doc if isinstance(doc, dict) else {}

    def _root_config(self) -> dict:
        cfg_path = os.path.join(self.path, "config.json") if os.path.isdir(self.path) else ""
        if not cfg_path or not os.path.isfile(cfg_path):
            return {}
        with open(cfg_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else {}

    def _model_type(self) -> str:
        kind = self._root_config().get("model_type")
        return kind if isinstance(kind, str) else ""

    def _name(self, names: tuple) -> str | None:
        return next((name for name in names if name in self.index), None)

    def _zero_centered(self) -> bool:
        if self.norm_name == "language_model.model.norm.weight":
            return False
        kind = self._model_type()
        return (kind.startswith("qwen3_5") or kind.startswith("gemma")) and self.norm_name in (
            "model.language_model.norm.weight", "model.norm.weight")

    def _identity(self) -> tuple[str | None, str | None]:
        doc = self._root_config()
        model_id = doc.get("model_id")
        revision = doc.get("revision")
        return (model_id if isinstance(model_id, str) and model_id else None,
                revision if isinstance(revision, str) and revision else None)

    def _eps(self) -> float:
        eps = self._config().get("rms_norm_eps", 1e-6)
        if not isinstance(eps, (int, float)) or eps < 0:
            raise Refusal(f"{self.path}: config.json's rms_norm_eps is not a non-negative number")
        return float(eps)

    def _one(self, names: tuple, shape: tuple, what: str, vocab_ok: bool = False) -> np.ndarray:
        for name in names:
            if name not in self.index:
                continue
            shard, head, base, size = self.index[name]
            got = tensor(shard, head, base, size, name)
            if vocab_ok:
                if got.ndim != 2 or got.shape[1] != shape[1]:
                    raise Refusal(f"{shard}: {name} is {got.shape}, not [vocab, {shape[1]}]")
                return got
            if got.shape != shape:
                raise Refusal(f"{shard}: {name} is {got.shape}, not {shape}")
            return got
        raise Refusal(f"{self.path}: no {what}")

    def _labels(self, vocab: str | None) -> list[str] | None:
        candidates = [vocab] if vocab else [os.path.join(self.path, "tokenizer.json"), os.path.join(self.path, "vocab.json")]
        for path in candidates:
            if not path or not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
            table = doc.get("model", {}).get("vocab") if path.endswith("tokenizer.json") and isinstance(doc.get("model"), dict) else doc
            pairs = list(table.items()) if isinstance(table, dict) else []
            if path.endswith("tokenizer.json") and isinstance(doc.get("added_tokens"), list):
                for extra in doc["added_tokens"]:
                    if isinstance(extra, dict) and isinstance(extra.get("content"), str) and isinstance(extra.get("id"), int):
                        pairs.append((extra["content"], extra["id"]))
            if pairs and all(isinstance(i, int) and i >= 0 for _, i in pairs):
                out = [""] * (max(i for _, i in pairs) + 1)
                for token, i in pairs:
                    out[i] = token
                return out
        return None


class Lens:
    """A J.<layer> BF16 [d, d] matrix a layer, validated against the model it was fitted for."""

    def __init__(self, path: str):
        self.path = path
        head, base, size = read_header(path)
        meta = head.get("__metadata__")
        if not isinstance(meta, dict):
            raise Refusal(f"{path}: no __metadata__")
        if meta.get("format") != LENS_FORMAT:
            raise Refusal(f"{path}: not a {LENS_FORMAT} lens")
        for key in ("model_id", "revision"):
            if not isinstance(meta.get(key), str) or not meta[key]:
                raise Refusal(f"{path}: metadata names no {key}")
        try:
            self.hidden = int(meta.get("hidden_size"))
        except (TypeError, ValueError) as e:
            raise Refusal(f"{path}: metadata names no integer hidden_size") from e
        if self.hidden <= 0:
            raise Refusal(f"{path}: metadata hidden_size is not positive")
        self.model_id = meta["model_id"]
        self.revision = meta["revision"]
        self.layers: dict[int, np.ndarray] = {}
        last = -1
        for name in head:
            if name == "__metadata__":
                continue
            if not name.startswith("J.") or not name[2:].isdigit() or (len(name) > 3 and name[2] == "0"):
                raise Refusal(f"{path}: tensor {name!r} is not J.<layer>")
            layer = int(name[2:])
            if layer <= last:
                raise Refusal(f"{path}: layer {layer} is duplicated or out of order")
            last = layer
            j = tensor(path, head, base, size, name, (self.hidden, self.hidden))
            self.layers[layer] = j
        if not self.layers:
            raise Refusal(f"{path}: names no layer")

    def layer(self, layer: int, hidden: int) -> np.ndarray:
        if hidden != self.hidden:
            raise Refusal(f"the lens is {self.hidden} wide; the model is {hidden}")
        if layer not in self.layers:
            raise Refusal(f"the lens names no layer {layer}")
        return self.layers[layer]


class Recording:
    """One --record stream: its tokens, positions and BF16 tap rows, with the tap layers in order."""

    def __init__(self, base: str):
        summary_path = base + ".json"
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                self.summary = json.load(f)
        except FileNotFoundError as e:
            raise Refusal(f"{summary_path}: no recording summary") from e
        except json.JSONDecodeError as e:
            raise Refusal(f"{summary_path}: malformed recording summary ({e})") from e
        self.base = base
        self.taps = [int(x) for x in self.summary.get("taps", [])]
        self.rows = int(self.summary.get("rows", 0))
        self.row_bytes = int(self.summary.get("row_bytes", 0))
        self.dtype = self.summary.get("dtype", "")
        self.model_id = self.summary.get("model_id")
        self.revision = self.summary.get("revision")
        sidecar = base + ".lens.json"
        if os.path.isfile(sidecar):
            try:
                with open(sidecar, "r", encoding="utf-8") as f:
                    lens_meta = json.load(f)
            except json.JSONDecodeError as e:
                raise Refusal(f"{sidecar}: malformed lens sidecar ({e})") from e
            self.model_id = lens_meta.get("model_id", self.model_id)
            self.revision = lens_meta.get("revision", self.revision)
            self.summary["hidden_size"] = lens_meta.get("hidden_size", self.summary.get("hidden_size"))
        self.gap = self.summary.get("gap")
        if not self.taps:
            raise Refusal(f"{summary_path}: records no tap layers")
        if self.dtype != "bf16":
            raise Refusal(f"{summary_path}: tap rows are {self.dtype!r}, not bf16")
        if self.rows < 0 or self.row_bytes <= 0:
            raise Refusal(f"{summary_path}: bad row count or row width")
        if self.row_bytes % (len(self.taps) * 2) != 0:
            raise Refusal(f"{summary_path}: {self.row_bytes} bytes do not hold {len(self.taps)} BF16 taps")
        self.hidden = self.row_bytes // (len(self.taps) * 2)
        named = int(self.summary.get("hidden_size", 0) or 0)
        if named and named != self.hidden:
            raise Refusal(f"{summary_path}: says {named} wide but its rows are {self.hidden}")
        self.tokens = self._read(".tok", 4, "<u4")
        self.positions = self._read(".pos", 4, "<u4")
        self.kinds = self._read(".kind", 1, "u1")
        self.features = self._read(".st", self.row_bytes, "u1")

    def _read(self, ext: str, width: int, dtype: str) -> np.ndarray:
        path = self.base + ext
        if not os.path.isfile(path):
            raise Refusal(f"{path}: no recording file")
        expected = self.rows * width
        if os.path.getsize(path) != expected:
            raise Refusal(f"{path}: {os.path.getsize(path)} bytes do not match {self.rows} rows of {width}")
        raw = np.fromfile(path, dtype=dtype)
        if raw.size * raw.dtype.itemsize != expected:
            raise Refusal(f"{path}: {raw.size} values do not match {self.rows} rows of {width}")
        return raw

    def layer_matrix(self, index: int) -> np.ndarray:
        """Rows [rows, hidden] of tap slot `index`, widened from BF16 exactly."""
        bits = self.features.view("<u2").reshape(self.rows, len(self.taps), self.hidden)
        return bf16_to_float64(np.ascontiguousarray(bits[:, index, :]))

    def check(self, model: Model, lens: Lens | None) -> None:
        if model.hidden != self.hidden:
            raise Refusal(f"the recording is {self.hidden} wide; the model is {model.hidden}")
        if lens is not None:
            if lens.hidden != self.hidden:
                raise Refusal(f"the lens is {lens.hidden} wide; the recording is {self.hidden}")
            if self.model_id and self.model_id != lens.model_id:
                raise Refusal(f"the lens is for {lens.model_id}; the recording is {self.model_id}")
            if self.revision and self.revision != lens.revision:
                raise Refusal(f"the lens is revision {lens.revision}; the recording is {self.revision}")
            missing = [layer for layer in self.taps if layer not in lens.layers]
            if missing:
                raise Refusal(f"the lens names no recording layer(s) {missing}")


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x * x)
    return x / np.sqrt(mean + eps) * weight


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def top_k(probs: np.ndarray, k: int) -> list[tuple[int, float]]:
    """The k most likely ids, a tie ordered by the smaller token id."""
    ids = np.arange(probs.size)
    order = np.lexsort((ids, -probs))[:k]
    return [(int(i), float(probs[i])) for i in order]


def readout(rec: Recording, model: Model, lens: Lens | None, layers: list[int], k: int, eps: float) -> list[dict]:
    out = []
    for layer in layers:
        index = rec.taps.index(layer)
        j = np.eye(rec.hidden) if lens is None else lens.layer(layer, rec.hidden)
        for row, hidden in enumerate(rec.layer_matrix(index)):
            x = rms_norm(j @ hidden, model.norm, eps)
            probs = softmax(model.head @ x)
            out.append({"stream": os.path.basename(rec.base), "row": row, "position": int(rec.positions[row]),
                        "token": int(rec.tokens[row]), "layer": layer, "top": top_k(probs, k)})
    return out


def recording_paths(path: str) -> list[str]:
    if os.path.isdir(path):
        return sorted(os.path.join(path, n[:-5]) for n in os.listdir(path)
                      if n.endswith(".json") and not n.endswith(".lens.json") and os.path.isfile(os.path.join(path, n)))
    return [path[:-5] if path.endswith(".json") else path]


def parse_layers(text: str | None, available: list[int]) -> list[int]:
    if not text:
        return list(available)
    try:
        wanted = sorted({int(x) for x in text.split(",") if x.strip()})
    except ValueError as e:
        raise Refusal(f"--layers: expected comma-separated integers, got {text!r}") from e
    missing = [layer for layer in wanted if layer not in available]
    if missing:
        raise Refusal(f"--layers: the recording has no layer(s) {missing}")
    return wanted


def write_record(rec: dict, labels: list[str] | None, fmt: str, write) -> None:
    if fmt == "jsonl":
        row = dict(rec)
        row["top"] = [{"id": i, "prob": p, **({"token": labels[i]} if labels and i < len(labels) else {})} for i, p in rec["top"]]
        write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return
    best = ", ".join(f"{i} {labels[i] if labels and i < len(labels) else ''} {p:.6f}" for i, p in rec["top"])
    write(f"{rec['stream']} row={rec['row']} pos={rec['position']} token={rec['token']} layer={rec['layer']}: {best}\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording", required=True, help="a --record stream's base name, or a folder of streams")
    p.add_argument("--model", required=True, help="the served checkpoint folder (or one shard)")
    p.add_argument("--lens", help="the Jacobian lens safetensors file")
    p.add_argument("--logit-lens", action="store_true", help="read every layer as J = I (no lens file)")
    p.add_argument("--layers", help="comma-separated recording layers (default: all)")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--rms-eps", type=float, help="the final norm's epsilon (default: config.json's)")
    p.add_argument("--format", choices=("jsonl", "text"), default="jsonl")
    p.add_argument("--output", help="write here instead of stdout")
    a = p.parse_args()
    try:
        if (a.lens is None) == (not a.logit_lens):
            raise Refusal("give --lens FILE or --logit-lens, not both")
        if a.top_k < 1:
            raise Refusal("--top-k must be at least 1")
        lens = Lens(a.lens) if a.lens else None
        model = Model(a.model)
        if lens is not None:
            if model.model_id and model.model_id != lens.model_id:
                raise Refusal(f"the lens is for {lens.model_id}; the model is {model.model_id}")
            if model.revision and model.revision != lens.revision:
                raise Refusal(f"the lens is revision {lens.revision}; the model is {model.revision}")
        eps = model.eps if a.rms_eps is None else a.rms_eps
        if eps < 0:
            raise Refusal("--rms-eps must not be negative")
        paths = recording_paths(a.recording)
        if not paths:
            raise Refusal(f"{a.recording}: no recording")
        streams = []
        for base in paths:
            rec = Recording(base)
            rec.check(model, lens)
            layers = parse_layers(a.layers, rec.taps)
            if a.top_k > model.head.shape[0]:
                raise Refusal("--top-k is larger than the vocabulary")
            streams.append((rec, layers))
        out = sys.stdout if a.output is None else open(a.output, "w", encoding="utf-8", newline="\n")
        try:
            for rec, layers in streams:
                if rec.gap:
                    print(f"{rec.base}: the stream stopped early ({rec.gap})", file=sys.stderr)
                for row in readout(rec, model, lens, layers, a.top_k, eps):
                    write_record(row, model.labels, a.format, out.write)
        finally:
            if a.output is not None:
                out.close()
    except Refusal as e:
        print(f"jacobian_lens_readout: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
