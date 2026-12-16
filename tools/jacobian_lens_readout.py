#!/usr/bin/env python3
"""Offline Jacobian-lens readout for compatible TensorFold recording streams."""
import argparse, itertools, json, math, mmap, os, re, struct, sys
from pathlib import Path
DTYPE_SIZES = {"BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4,
               "F32": 4, "U64": 8, "I64": 8, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
NO_META = object()
STREAM_RE = re.compile(r"(0|[1-9][0-9]*)\Z", re.ASCII)
DIGITS_RE = re.compile(r"[0-9]+\Z", re.ASCII)
LAYER_RE = re.compile(r"J\.(0|[1-9][0-9]*)\Z", re.ASCII)
MODEL_DTYPES = ("BF16", "F16", "F32")
BIAS_TENSORS = ("lm_head.bias", "model.lm_head.bias", "model.language_model.lm_head.bias",
                "language_model.lm_head.bias", "model.norm.bias", "model.language_model.norm.bias",
                "language_model.norm.bias", "model.embed_tokens.bias", "model.language_model.embed_tokens.bias",
                "language_model.embed_tokens.bias")
class ReadoutError(Exception): pass
class _DuplicateKey(Exception): pass
def err(category, message):
    error = ReadoutError(message); error.category = category; raise error
PENDING = bytearray()
def write_bytes(stream, text):
    data = text.encode("utf-8") if isinstance(text, str) else text
    stream.flush(); fd = stream.fileno(); view = memoryview(data)
    while view:
        try: count = os.write(fd, view)
        except InterruptedError: continue
        if count <= 0: raise OSError("short write")
        view = view[count:]
def flush_pending():
    data = bytes(PENDING); PENDING.clear()
    if data: write_bytes(sys.stdout, data)
def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out: raise _DuplicateKey(key)
        out[key] = value
    return out
def _bad_constant(text):
    raise ValueError("invalid JSON constant %s" % text)
JSON_TOKEN_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\?\Z)|[][{}]', re.S)
def json_depth(text):
    return max(itertools.accumulate((t in "[{") - (t in "]}") for t in JSON_TOKEN_RE.findall(text)), default=0)
def load_json_text(text, category, where):
    if (depth := json_depth(text)) > 128: err(category, "%s: JSON nesting depth %d exceeds 128" % (where, depth))
    try: obj = json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_constant)
    except Exception as error:
        if isinstance(error, _DuplicateKey): err(category, "%s: duplicate JSON key %r" % (where, error.args[0]))
        err(category, "%s: invalid JSON (%s)" % (where, error))
    if not isinstance(obj, dict): err(category, "%s: expected JSON object" % where)
    return obj
def read_json_file(path, category):
    try: raw = Path(path).read_bytes(); text = raw.decode("utf-8")
    except OSError as error: err(category, "%s: %s" % (path, error.strerror or error))
    except UnicodeDecodeError as error: err(category, "%s: invalid UTF-8 (%s)" % (path, error))
    return load_json_text(text, category, str(path))
class SafetensorFile:
    def __init__(self, path):
        self.path = str(path)
        try: self.fh = open(path, "rb")
        except OSError as error: err("BadSafetensors", "%s: %s" % (self.path, error.strerror or error))
        try: self._parse()
        except Exception: self.fh.close(); raise
    def fail(self, message):
        err("BadSafetensors", "%s: %s" % (self.path, message))
    def _parse(self):
        self.fh.seek(0, os.SEEK_END); size = self.fh.tell()
        if size < 8: self.fail("file size %d is below 8 bytes" % size)
        self.fh.seek(0); head = self.fh.read(8)
        if len(head) != 8: self.fail("short header length read %d, expected 8" % len(head))
        header_len = struct.unpack("<Q", head)[0]
        if header_len <= 0 or header_len > 100000000 or 8 + header_len > size:
            self.fail("header length %d, file size %d" % (header_len, size))
        self.fh.seek(8); raw = self.fh.read(header_len)
        if len(raw) != header_len: self.fail("short header read %d, expected %d" % (len(raw), header_len))
        try: text = raw.decode("utf-8")
        except UnicodeDecodeError as error: self.fail("invalid UTF-8 header (%s)" % error)
        obj = load_json_text(text, "BadSafetensors", self.path)
        self.metadata = obj.get("__metadata__", NO_META)
        self.entries = {k: v for k, v in obj.items() if k != "__metadata__"}
        self.payload_base = 8 + header_len; self.payload_size = size - self.payload_base; self.file_size = size
    def fields(self, name, entry):
        if not isinstance(entry, dict): self.fail("tensor %r: expected object" % name)
        dtype, shape, offsets = entry.get("dtype"), entry.get("shape"), entry.get("data_offsets")
        if not isinstance(dtype, str): self.fail("tensor %r: invalid dtype" % name)
        if not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape):
            self.fail("tensor %r: invalid shape %r" % (name, shape))
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int or v < 0 for v in offsets):
            self.fail("tensor %r: invalid data_offsets %r" % (name, offsets))
        begin, end = offsets
        if begin > end or end > self.payload_size:
            self.fail("tensor %r: offsets [%d,%d], payload size %d" % (name, begin, end, self.payload_size))
        return dtype, shape, begin, end
    def byte_count(self, name, dtype, shape, begin, end):
        elem = DTYPE_SIZES.get(dtype)
        if elem is None: self.fail("tensor %r: unknown dtype %r" % (name, dtype))
        numel = math.prod(shape)
        if end - begin != numel * elem:
            self.fail("tensor %r: byte count %d, expected %d" % (name, end - begin, numel * elem))
    def check_ranges(self, ranges):
        last, last_name = 0, None
        for begin, end, name in sorted((b, e, n) for n, b, e in ranges if b < e):
            if begin < last: self.fail("overlapping tensors %r and %r" % (last_name, name))
            last, last_name = end, name
    def read_at(self, offset, count):
        if offset < 0 or count < 0 or offset + count > self.file_size:
            self.fail("read [%d,%d) outside file size %d" % (offset, offset + count, self.file_size))
        self.fh.seek(offset); data = self.fh.read(count)
        if len(data) != count: self.fail("short read %d, expected %d at offset %d" % (len(data), count, offset))
        return data
    def close(self):
        self.fh.close()
def lens_layer_id(name, where):
    shown = name if len(name) <= 20 else name[:20] + "..."
    if not LAYER_RE.fullmatch(name):
        err("BadLensLayerName", "%s: lens tensor name %r is not J.<layer>" % (where, shown))
    suffix = name[2:]
    if len(suffix) > 10 or int(suffix) > 0xFFFFFFFF:
        err("BadLensLayerName", "%s: lens tensor name %r layer exceeds u32" % (where, shown))
    return int(suffix)
def read_lens(path, target_model, target_rev, d, layer_count):
    sf = SafetensorFile(path)
    try:
        meta = sf.metadata
        if meta is NO_META or not isinstance(meta, dict):
            err("BadLensMetadata", "%s: missing __metadata__ object" % path)
        values = {}
        for key in ("model_id", "revision", "fit_settings"):
            value = meta.get(key)
            if not isinstance(value, str) or not value:
                err("BadLensMetadata", "%s: metadata %s must be nonempty" % (path, key))
            values[key] = value
        if values["model_id"] != target_model:
            err("LensModelMismatch", "%s: metadata model_id %r, expected %r" % (path, values["model_id"], target_model))
        if values["revision"] != target_rev:
            err("LensRevisionMismatch", "%s: metadata revision %r expected %r" % (path, values["revision"], target_rev))
        if not sf.entries: err("EmptyLens", "%s: no J.<layer> tensors" % path)
        parsed, ranges = [], []
        for name, entry in sf.entries.items():
            dtype, shape, begin, end = sf.fields(name, entry)
            sf.byte_count(name, dtype, shape, begin, end)
            parsed.append((name, dtype, shape, begin, end)); ranges.append((name, begin, end))
        sf.check_ranges(ranges)
        layers, entries = [], {}
        for name, dtype, shape, begin, end in parsed:
            layer = lens_layer_id(name, path)
            if layer >= layer_count:
                err("LensLayerOutOfRange", "%s: tensor %s layer %d, expected below %d"
                    % (path, name, layer, layer_count))
            if dtype != "BF16":
                err("LensDTypeMismatch", "%s: tensor %s dtype %r, expected 'BF16'" % (path, name, dtype))
            if len(shape) != 2 or shape[0] != d or shape[1] != d:
                err("LensWidthMismatch", "%s: tensor %s shape %r, expected [%d,%d]" % (path, name, shape, d, d))
            entries[layer] = (begin, end); layers.append(layer)
        layers.sort()
        return sf, entries, layers
    except Exception:
        sf.close(); raise
def decode_bf16(np, raw, count):
    words = np.frombuffer(raw, dtype="<u2", count=count).astype(np.uint32)
    words <<= np.uint32(16); return words.view(np.float32)
def decode_tensor(np, raw, dtype, count):
    if dtype == "BF16": return decode_bf16(np, raw, count)
    if dtype == "F16": return np.frombuffer(raw, dtype="<f2", count=count).astype(np.float32)
    return np.frombuffer(raw, dtype="<f4", count=count).astype(np.float32)
def finite(np, value, message):
    if not np.isfinite(value).all(): err("NonFiniteReadout", message)
def load_matrix(np, sf, span, d, layer):
    begin, end = span
    matrix = decode_bf16(np, sf.read_at(sf.payload_base + begin, end - begin), d * d).reshape((d, d))
    finite(np, matrix, "%s: nonfinite Jacobian J.%d" % (sf.path, layer))
    return matrix
def parse_tied(root, tower, path):
    def read_flag(source, where):
        if "tie_word_embeddings" not in source: return None
        value = source["tie_word_embeddings"]
        if type(value) is not bool:
            err("BadTiedHead", "%s: %s key tie_word_embeddings=%r is not a boolean" % (path, where, value))
        return value
    inner = read_flag(tower, "text_config") if tower is not root else None; outer = read_flag(root, "config root")
    if inner is not None and outer is not None and inner != outer:
        err("BadTiedHead", "%s: key tie_word_embeddings conflicts between text_config and root" % path)
    return inner if inner is not None else (outer if outer is not None else False)
def reject_unsupported_config(root, tower, path):
    for source, label in ((root, "root"), (tower, "text_config")):
        for key in ("quantization", "quantization_config"):
            if key in source and source[key] is not None:
                err("UnsupportedModel", "%s: %s key %s is not supported" % (path, label, key))
        for keys, wanted in ((("logit_scale", "logits_scale", "logit_scaling", "logits_scaling",
                               "output_multiplier"), 1),
                             (("logit_softcap", "logits_softcap", "logit_softcapping",
                               "final_logit_softcap", "final_logit_softcapping", "softcap"), 0)):
            for key in keys:
                if key not in source or source[key] is None: continue
                value = source[key]; good = type(value) in (int, float) and not isinstance(value, bool)
                good = good and (not isinstance(value, float) or math.isfinite(value)) and value == wanted
                if not good: err("UnsupportedModel", "%s: %s key %s=%r is not supported" % (path, label, key, value))
def parse_model_config(path, model_id_cli, revision_cli):
    cfg = read_json_file(path, "BadModelConfig")
    kind = cfg.get("model_type")
    if not isinstance(kind, str): err("BadModelConfig", "%s: key model_type must be a string" % path)
    if kind != "qwen3_5": err("UnsupportedModel", "%s: key model_type %r, expected 'qwen3_5'" % (path, kind))
    tower = cfg.get("text_config", cfg)
    if not isinstance(tower, dict): err("BadModelConfig", "%s: key text_config must be an object" % path)
    def positive_int(key):
        value = tower.get(key)
        if type(value) is not int or value <= 0:
            err("BadModelConfig", "%s: key %s=%r, expected positive integer" % (path, key, value))
        return value
    d, layer_count, vocab = positive_int("hidden_size"), positive_int("num_hidden_layers"), positive_int("vocab_size")
    eps = tower.get("rms_norm_eps")
    try: eps_value = float(eps) if type(eps) in (int, float) and not isinstance(eps, bool) else None
    except OverflowError: eps_value = None
    if eps_value is None or not math.isfinite(eps_value) or eps_value <= 0:
        err("BadModelConfig", "%s: key rms_norm_eps=%r, expected finite positive number" % (path, eps))
    tied = parse_tied(cfg, tower, path); reject_unsupported_config(cfg, tower, path)
    def choose(key, cli_value):
        flag = "--" + key.replace("_", "-"); value = cfg.get(key)
        if key in cfg and (not isinstance(value, str) or not value):
            err("BadModelConfig", "%s: key %s must be a nonempty string" % (path, key))
        if cli_value is not None and not cli_value: err("MissingModelIdentity", "%s must be a nonempty string" % flag)
        if value is not None and cli_value is not None and value != cli_value:
            err("ModelIdentityConflict", "%s: key %s %r conflicts with %s %r" % (path, key, value, flag, cli_value))
        chosen = value if value is not None else cli_value
        if chosen is None: err("MissingModelIdentity", "%s: missing %s; pass %s" % (path, key, flag))
        return chosen
    target_model, target_rev = choose("model_id", model_id_cli), choose("revision", revision_cli)
    return {"d": d, "L": layer_count, "V": vocab, "eps": eps_value, "tied": tied,
            "model_id": target_model, "revision": target_rev}
def basename_ok(name):
    if not isinstance(name, str) or not name or name in (".", ".."): return False
    if any(c in name for c in "/\\\x00") or os.path.isabs(name): return False
    return os.path.basename(name) == name and not (len(name) > 1 and name[1] == ":")
def reject_bias(where, present):
    for key in BIAS_TENSORS:
        if key in present: err("UnsupportedModel", "%s: unsupported bias tensor %s is not supported" % (where, key))
class ModelTensors:
    def __init__(self, model_dir, d, layer_count, vocab, tied):
        self.dir, self.d, self.L, self.V, self.tied = Path(model_dir), d, layer_count, vocab, tied
        self.shards, self.paths = [], {}; self.index_path = self.dir / "model.safetensors.index.json"
        try: self._open()
        except Exception: self.close(); raise
    def _shard(self, path, category):
        if not Path(path).is_file(): err(category, "%s: missing shard %s" % (self.index_path or path, path))
        sf = SafetensorFile(path); self.shards.append(sf); return sf
    def _open(self):
        self.single = None
        if self.index_path.exists():
            index = read_json_file(self.index_path, "BadShardIndex")
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict):
                err("BadShardIndex", "%s: key weight_map must be an object" % self.index_path)
            for key, name in weight_map.items():
                if not isinstance(key, str) or not basename_ok(name):
                    err("BadShardIndex", "%s: key %r has invalid shard basename %r" % (self.index_path, key, name))
            reject_bias(self.index_path, weight_map)
            self.weight_map = weight_map; has = lambda key: key in self.weight_map
        else:
            single_path = self.dir / "model.safetensors"
            if not single_path.is_file():
                err("MissingModelTensor", "%s: missing model.safetensors and index" % self.dir)
            self.single = self._shard(single_path, "MissingModelTensor")
            reject_bias(self.single.path, self.single.entries)
            self.weight_map = None; has = lambda key: key in self.single.entries
        norm_a, norm_b = "model.language_model.norm.weight", "model.norm.weight"
        has_a, has_b = has(norm_a), has(norm_b)
        if has_a and has_b:
            err("UnsupportedModel", "%s: ambiguous model layouts: both %s and %s exist" % (self.dir, norm_a, norm_b))
        if has_a:
            self.norm_key = norm_a
            self.head_key = "model.language_model.embed_tokens.weight" if self.tied else "lm_head.weight"
        elif has_b:
            self.norm_key = norm_b
            self.head_key = "model.embed_tokens.weight" if self.tied else "lm_head.weight"
        else:
            err("MissingModelTensor", "%s: missing norm tensor (%s or %s)" % (self.dir, norm_a, norm_b))
        for key in (self.norm_key, self.head_key):
            if not has(key): err("MissingModelTensor", "%s: missing tensor key %s" % (self.dir, key))
        self.norm = self._entry(self.norm_key, self._for_key(self.norm_key), [self.d])
        self.head = self._entry(self.head_key, self._for_key(self.head_key), [self.V, self.d])
        for shard in self.shards: reject_bias(shard.path, shard.entries)
        if self.norm["shard"] is self.head["shard"]:
            self.norm["shard"].check_ranges([(self.norm_key, self.norm["begin"], self.norm["end"]),
                                             (self.head_key, self.head["begin"], self.head["end"])])
    def _for_key(self, key):
        if self.weight_map is None: return self.single
        name = self.weight_map[key]
        if name not in self.paths: self.paths[name] = self._shard(self.dir / name, "BadShardIndex")
        shard = self.paths[name]
        if key not in shard.entries:
            err("BadShardIndex", "%s: inconsistent index: key %s absent from shard %s"
                % (self.index_path, key, name))
        return shard
    def _entry(self, key, shard, shape):
        dtype, real_shape, begin, end = shard.fields(key, shard.entries[key])
        if dtype not in MODEL_DTYPES:
            err("ModelDTypeMismatch", "%s: tensor %s dtype %r, expected BF16, F16 or F32" % (shard.path, key, dtype))
        if real_shape != shape:
            err("ModelShapeMismatch", "%s: tensor %s shape %r, expected %r" % (shard.path, key, real_shape, shape))
        elem, numel = DTYPE_SIZES[dtype], math.prod(shape)
        if end - begin != numel * elem:
            shard.fail("tensor %r: byte count %d, expected %d" % (key, end - begin, numel * elem))
        return {"shard": shard, "begin": begin, "end": end, "dtype": dtype}
    def _read(self, spec, np, start_row=0, rows=None):
        is_norm = spec is self.norm; rows = (1 if is_norm else self.V) if rows is None else rows
        count = self.d if is_norm else rows * self.d
        offset = spec["shard"].payload_base + spec["begin"] + start_row * self.d * DTYPE_SIZES[spec["dtype"]]
        raw = spec["shard"].read_at(offset, count * DTYPE_SIZES[spec["dtype"]])
        shape = (self.d,) if is_norm else (rows, self.d)
        return decode_tensor(np, raw, spec["dtype"], count).reshape(shape)
    def read_norm(self, np):
        norm = self._read(self.norm, np)
        finite(np, norm, "%s: tensor %s has nonfinite values" % (self.norm["shard"].path, self.norm_key))
        return norm
    def scan_head_finite(self, np, tile=4096):
        for start in range(0, self.V, tile):
            block = self._read(self.head, np, start, min(tile, self.V - start))
            finite(np, block, "%s: tensor %s has nonfinite values near row %d"
                   % (self.head["shard"].path, self.head_key, start))
    def logits(self, np, y):
        logits, tile = np.empty(self.V, dtype=np.float32), 4096
        for start in range(0, self.V, tile):
            rows = min(tile, self.V - start); weights = self._read(self.head, np, start, rows)
            finite(np, weights, "%s: tensor %s has nonfinite values near row %d"
                   % (self.head["shard"].path, self.head_key, start))
            part = np.matmul(weights, y)
            finite(np, part, "%s: nonfinite logits for rows starting %d" % (self.head_key, start))
            logits[start:start + rows] = part
        return logits
    def close(self):
        for shard in self.shards:
            try: shard.close()
            except Exception: pass
def select_recording(arg):
    path = Path(arg)
    if path.is_dir():
        summaries, orphans = {}, {}
        try: entries = list(os.scandir(path))
        except OSError as error: err("BadRecordingSummary", "%s: %s" % (path, error.strerror or error))
        for entry in entries:
            name = entry.name
            if name.endswith(".json"):
                stem = name[:-5]
                if DIGITS_RE.fullmatch(stem):
                    if not STREAM_RE.fullmatch(stem):
                        err("BadRecordingSummary", "%s: noncanonical numeric stream name %r" % (path, stem))
                    if entry.is_file(): summaries[int(stem)] = (stem, path / stem)
            for suffix in (".st", ".tok", ".pos", ".kind"):
                if name.endswith(suffix):
                    stem = name[:-len(suffix)]
                    if DIGITS_RE.fullmatch(stem):
                        if not STREAM_RE.fullmatch(stem):
                            err("BadRecordingSummary", "%s: noncanonical numeric sidecar %r" % (path, name))
                        if entry.is_file(): orphans.setdefault(int(stem), set()).add(name)
                    break
        for number in sorted(orphans):
            if number not in summaries:
                err("BadRecordingSummary", "%s: orphan file(s) %s without summary %d.json"
                    % (path, ", ".join(sorted(orphans[number])), number))
        if not summaries: err("BadRecordingSummary", "%s: no direct numeric stream summaries" % path)
        return [summaries[n] for n in sorted(summaries)]
    name = path.name; stem = name[:-5] if name.endswith(".json") else name
    base = path.parent / stem if name.endswith(".json") else path
    if not STREAM_RE.fullmatch(stem):
        err("BadRecordingSummary", "%s: stream basename %r is not canonical numeric" % (path, stem))
    return [(stem, base)]
def validate_stream_files(np, base, rows, row_bytes, taps, first_row, prompt_len, vocab, d):
    def chunks(suffix, dtype):
        path = Path(str(base) + suffix)
        try: fh = open(path, "rb")
        except OSError as error: err("BadRecordingSize", "%s: %s" % (path, error.strerror or error))
        with fh:
            row = 0
            while row < rows:
                count = min(262144, rows - row); arr = np.fromfile(fh, dtype=dtype, count=count)
                if arr.size != count: err("BadRecordingSize", "%s: short read at row %d" % (path, row))
                yield path, row, arr; row += count
    for path, row, arr in chunks(".tok", "<u4"):
        bad = np.nonzero(arr >= vocab)[0]
        if bad.size:
            err("BadRecordingToken", "%s: row %d token %d, expected below %d"
                % (path, row + int(bad[0]), int(arr[bad[0]]), vocab))
    if first_row + rows - 1 > 0xFFFFFFFF:
        err("BadRecordingPosition", "%s: first_row %d with rows %d exceeds u32" % (base, first_row, rows))
    for path, row, arr in chunks(".pos", "<u4"):
        expected = first_row + row + np.arange(arr.size, dtype=np.uint64)
        bad = np.nonzero(arr.astype(np.uint64) != expected)[0]
        if bad.size:
            err("BadRecordingPosition", "%s: row %d position %d, expected %d"
                % (path, row + int(bad[0]), int(arr[bad[0]]), int(expected[bad[0]])))
    for path, row, arr in chunks(".kind", np.uint8):
        expected = (first_row + row + np.arange(arr.size, dtype=np.uint64) >= prompt_len).astype(np.uint8)
        bad = np.nonzero(arr != expected)[0]
        if bad.size:
            err("BadRecordingKind", "%s: row %d kind %d, expected %d"
                % (path, row + int(bad[0]), int(arr[bad[0]]), int(expected[bad[0]])))
    path = Path(str(base) + ".st")
    try: fh = open(path, "rb")
    except OSError as error: err("BadRecordingSize", "%s: %s" % (path, error.strerror or error))
    chunk_rows = max(1, min(1024, (4 << 20) // max(1, row_bytes)))
    with fh:
        row = 0
        while row < rows:
            count = min(chunk_rows, rows - row); raw = fh.read(count * row_bytes)
            if len(raw) != count * row_bytes:
                err("BadRecordingSize", "%s: short read %d bytes, expected %d" % (path, len(raw), count * row_bytes))
            values = decode_bf16(np, raw, count * len(taps) * d)
            bad = np.nonzero(~np.isfinite(values))[0]
            if bad.size:
                index = int(bad[0])
                err("NonFiniteReadout", "%s: row %d tap slot %d has nonfinite values"
                    % (path, row + index // (len(taps) * d), (index // d) % len(taps)))
            row += count
def load_stream(np, stream_id, base, cfg, vocab):
    d, layer_count = cfg["d"], cfg["L"]
    summary_path = Path(str(base) + ".json"); doc = read_json_file(summary_path, "BadRecordingSummary")
    def index_value(key, positive=False):
        value = doc.get(key)
        if type(value) is not int or value < 0 or (positive and value <= 0):
            err("BadRecordingSummary", "%s: key %s=%r, expected %s integer"
                % (summary_path, key, value, "positive" if positive else "nonnegative"))
        return value
    rows, row_bytes = index_value("rows", True), index_value("row_bytes", True)
    first_row, prompt_len = index_value("first_row"), index_value("prompt_len")
    taps = doc.get("taps")
    if not isinstance(taps, list) or not taps or any(type(t) is not int or t < 0 for t in taps):
        err("BadRecordingSummary", "%s: key taps must be a nonempty list of nonnegative integers" % summary_path)
    if len(set(taps)) != len(taps):
        err("BadRecordingSummary", "%s: key taps contains duplicates: %r" % (summary_path, taps))
    for tap in taps:
        if tap >= layer_count:
            err("RecordingLayerOutOfRange", "%s: tap %d, expected below %d" % (summary_path, tap, layer_count))
    dtype = doc.get("dtype")
    if dtype != "bf16": err("RecordingDTypeMismatch", "%s: key dtype=%r, expected 'bf16'" % (summary_path, dtype))
    gap = doc.get("gap")
    if gap is not None: err("RecordingGap", "%s: recording stopped early: %s" % (summary_path, gap))
    expected_row_bytes = 2 * len(taps) * d
    if row_bytes != expected_row_bytes:
        err("RecordingWidthMismatch", "%s: key row_bytes=%d, expected %d"
            % (summary_path, row_bytes, expected_row_bytes))
    for key, expected in (("model_id", cfg["model_id"]), ("revision", cfg["revision"]), ("hidden_size", d)):
        if key in doc:
            value = doc[key]
            ok = (type(value) is int and value == expected) if key == "hidden_size" else (
                isinstance(value, str) and value == expected)
            if not ok:
                err("RecordingIdentityMismatch", "%s: key %s=%r, expected %r" % (summary_path, key, value, expected))
    for suffix, expected in ((".tok", 4 * rows), (".pos", 4 * rows), (".kind", rows), (".st", rows * row_bytes)):
        path = Path(str(base) + suffix)
        try: actual = path.stat().st_size if path.is_file() else None
        except OSError: actual = None
        if actual != expected:
            err("BadRecordingSize", "%s: size %s, expected %d"
                % (path, "missing" if actual is None else actual, expected))
    validate_stream_files(np, base, rows, row_bytes, taps, first_row, prompt_len, vocab, d)
    return {"stream": stream_id, "base": base, "summary": str(summary_path), "rows": rows,
            "row_bytes": row_bytes, "first_row": first_row, "prompt_len": prompt_len, "taps": taps,
            "has_identity": "model_id" in doc and "revision" in doc}
def parse_layers(text):
    if not isinstance(text, str) or not text:
        err("BadLayerFilter", "--layers requires a comma-separated list of layers")
    seen, layers = set(), []
    for part in text.split(","):
        if not re.fullmatch(r"(0|[1-9][0-9]*)", part, re.ASCII) or len(part) > 10:
            shown = part if len(part) <= 20 else part[:20] + "..."
            err("BadLayerFilter", "--layers invalid index %r" % shown)
        value = int(part)
        if value > 0xFFFFFFFF: err("BadLayerFilter", "--layers index %d exceeds u32" % value)
        if value in seen: err("BadLayerFilter", "--layers duplicate layer %d" % value)
        seen.add(value); layers.append(value)
    layers.sort(); return layers
def choose_layers(streams, lens_layers, filter_layers, lens_path):
    if filter_layers is None:
        for stream in streams:
            stream["layers"] = sorted(stream["taps"])
            for layer in stream["layers"]:
                if layer not in lens_layers:
                    err("MissingLensLayer", "%s: missing J.%d for stream %s" % (lens_path, layer, stream["stream"]))
    else:
        for stream in streams:
            missing = [layer for layer in filter_layers if layer not in stream["taps"]]
            if missing:
                err("MissingRecordedLayer", "%s: layer %d is not tapped (taps %r)"
                    % (stream["summary"], missing[0], stream["taps"]))
        for layer in filter_layers:
            if layer not in lens_layers:
                err("MissingLensLayer", "%s: missing J.%d requested by --layers" % (lens_path, layer))
        for stream in streams: stream["layers"] = list(filter_layers)
class CliParser(argparse.ArgumentParser):
    def _print_message(self, message, file=None):
        if message: write_bytes(file or sys.stderr, message)
def parse_args(argv):
    parser = CliParser(description="Offline Jacobian-lens readout from recordings.", allow_abbrev=False)
    parser.add_argument("--recording", required=True, help="single stream BASE or N.json, or run directory")
    parser.add_argument("--model", required=True, help="local plain HF Qwen3.5 checkpoint directory")
    parser.add_argument("--lens", required=True, help="local Jacobian lens safetensors file")
    parser.add_argument("--model-id", help="target model identity (required if config.json lacks it)")
    parser.add_argument("--revision", help="target revision (required if config.json lacks it)")
    parser.add_argument("--top-k", type=int, default=5, help="top-k predictions, default 5")
    parser.add_argument("--layers", help="comma-separated recorded layer indices, default all taps")
    return parser.parse_args(argv)
def run(argv=None):
    args = parse_args(argv)
    try: import numpy as np
    except ImportError: err("MissingNumPy", "NumPy is required to run the offline readout")
    np.seterr(all="ignore")
    cfg = parse_model_config(Path(args.model) / "config.json", args.model_id, args.revision)
    eps = np.float32(cfg["eps"])
    if not np.isfinite(eps) or eps <= 0:
        err("BadModelConfig", "%s: rms_norm_eps=%r is not positive finite float32"
            % (Path(args.model) / "config.json", cfg["eps"]))
    if args.top_k < 1 or args.top_k > cfg["V"]:
        err("BadTopK", "--top-k %d, expected 1..%d inclusive" % (args.top_k, cfg["V"]))
    filter_layers = parse_layers(args.layers) if args.layers is not None else None
    lens_sf, lens_entries, lens_layers = read_lens(args.lens, cfg["model_id"], cfg["revision"], cfg["d"], cfg["L"])
    try:
        model = ModelTensors(args.model, cfg["d"], cfg["L"], cfg["V"], cfg["tied"])
        try:
            streams = [load_stream(np, stream_id, base, cfg, cfg["V"])
                       for stream_id, base in select_recording(args.recording)]
            choose_layers(streams, lens_layers, filter_layers, args.lens)
            norm_w = model.read_norm(np); gain = (np.float32(1.0) + norm_w).astype(np.float32)
            finite(np, gain, "%s: nonfinite norm gain" % (Path(args.model) / "config.json"))
            model.scan_head_finite(np)
            for layer in sorted({layer for stream in streams for layer in stream["layers"]}):
                load_matrix(np, lens_sf, lens_entries[layer], cfg["d"], layer)
            if any(not stream["has_identity"] for stream in streams):
                print("warning: selected recordings lack recorded identity; verify provenance", file=sys.stderr)
            d, k = cfg["d"], args.top_k
            for stream in streams:
                files, maps = [], []
                try:
                    for suffix in (".tok", ".pos", ".kind", ".st"):
                        fh = open(str(stream["base"]) + suffix, "rb"); files.append(fh)
                        maps.append(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
                    tok_mm, pos_mm, kind_mm, st_mm = maps
                    row_bytes, taps = stream["row_bytes"], stream["taps"]
                    for layer in stream["layers"]:
                        matrix = load_matrix(np, lens_sf, lens_entries[layer], d, layer); slot = taps.index(layer)
                        for row in range(stream["rows"]):
                            offset = row * row_bytes + slot * 2 * d
                            label = "%s: row %d layer %d" % (stream["summary"], row, layer)
                            h = decode_bf16(np, st_mm[offset:offset + 2 * d], d); x = np.matmul(matrix, h)
                            finite(np, x, label + " nonfinite projection")
                            squares = x * x; finite(np, squares, label + " nonfinite RMS square")
                            mean_sq = np.float32(np.sum(squares, dtype=np.float32) / np.float32(d))
                            if not np.isfinite(mean_sq): err("NonFiniteReadout", label + " nonfinite RMS mean")
                            denom = np.sqrt(mean_sq + eps)
                            if not np.isfinite(denom) or denom <= 0:
                                err("NonFiniteReadout", label + " invalid RMS denominator")
                            quotient = x / denom; finite(np, quotient, label + " nonfinite normalized quotient")
                            y = quotient * gain; finite(np, y, label + " nonfinite norm")
                            logits = model.logits(np, y); finite(np, logits, label + " nonfinite logits")
                            wide = logits.astype(np.float64); exp_values = np.exp(wide - np.max(wide))
                            probs = exp_values / np.sum(exp_values, dtype=np.float64)
                            finite(np, probs, "%s: row %d layer %d nonfinite probs" % (stream["summary"], row, layer))
                            order = np.argsort(-logits, kind="stable")[:k]
                            top = [[int(order[i]), float(probs[order[i]])] for i in range(k)]
                            token = struct.unpack_from("<I", tok_mm, row * 4)[0]
                            position = struct.unpack_from("<I", pos_mm, row * 4)[0]
                            obj = {"stream": stream["stream"], "row": row, "position": int(position),
                                   "token": int(token), "kind": int(kind_mm[row]), "layer": layer, "top": top}
                            PENDING.extend((json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
                                           .encode("utf-8"))
                            if len(PENDING) >= 4096: flush_pending()
                        del matrix
                finally:
                    for mm in maps:
                        try: mm.close()
                        except BufferError: pass
                    for fh in files: fh.close()
        finally:
            model.close()
    finally:
        lens_sf.close()
    return 0
def main(argv=None):
    status, failure, reported = 1, None, False
    try:
        result = run(argv); status = result if isinstance(result, int) else 1
    except SystemExit as error:
        code = error.code; status = code if isinstance(code, int) else (0 if code is None else 1)
    except ReadoutError as error: print("%s: %s" % (error.category, error), file=sys.stderr)
    except OSError as error:
        failure = error; reported = not isinstance(error, BrokenPipeError)
        if reported: print("IOError: %s" % error, file=sys.stderr)
    except Exception as error: print("ReadoutError: %s" % error, file=sys.stderr)
    try: flush_pending(); sys.stdout.flush()
    except OSError as error: failure = failure or error
    if failure is not None:
        try:
            fd = os.open(os.devnull, os.O_WRONLY); os.dup2(fd, sys.stdout.fileno()); os.close(fd)
        except OSError: pass
        if not reported:
            try: print("BrokenPipe: stdout closed" if isinstance(failure, BrokenPipeError)
                       else "IOError: stdout: %s" % failure, file=sys.stderr)
            except Exception: pass
        return 1
    return status
if __name__ == "__main__":
    sys.exit(main())
