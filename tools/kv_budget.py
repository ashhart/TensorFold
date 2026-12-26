"""Per-class KV cache bytes for hybrid sliding-window/global configs — the accounting kv_window.zig bills against."""
import argparse
import json
import math
import sys
from pathlib import Path

DTYPE_BYTES = {"bf16": 2.0, "fp16": 2.0, "int8": 1.0, "fp8": 1.0, "nvfp4": 0.5}

_LAYERS_KEYS = ("num_hidden_layers", "n_layers", "num_layers")
_KV_HEADS_KEYS = ("num_key_value_heads", "kv_heads", "n_kv_heads")
_GLOBAL_KV_HEADS_KEYS = ("num_global_key_value_heads",)
_HEADS_KEYS = ("num_attention_heads", "n_heads", "num_heads")
_HIDDEN_KEYS = ("hidden_size", "d_model", "n_embd")
_HEAD_DIM_KEYS = ("head_dim", "qk_head_dim", "kv_head_dim")
_GLOBAL_HEAD_DIM_KEYS = ("global_head_dim",)
_WINDOW_KEYS = ("sliding_window", "sliding_window_size", "window_size")

_SLIDING_TYPES = {"sliding_attention", "sliding-window", "sliding"}
_GLOBAL_TYPES = {"full_attention", "global_attention", "full", "global"}
_RECURRENT_TYPES = {"linear_attention", "linear-attention", "recurrent", "mamba"}


def _int(cfg: dict, *keys: str) -> int | None:
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(value) and int(value) == value and value > 0:
            return int(value)
    return None


def _head_shape(cfg: dict, p: argparse.ArgumentParser) -> tuple[int, dict, dict]:
    """Layer count plus per-class (kv_heads, head_dim) shapes; global layers may carry their own dims."""
    layer_types = cfg.get("layer_types")
    declared = _int(cfg, *_LAYERS_KEYS)
    if isinstance(layer_types, list):
        if not layer_types:
            p.error("layer_types is empty — it cannot stand in for a layer count")
        if declared is not None and declared != len(layer_types):
            p.error(f"layer_types has {len(layer_types)} entries but num_hidden_layers is {declared}")
        layers = len(layer_types)
    else:
        layers = declared
    if layers is None:
        p.error("config carries no layer count (num_hidden_layers or layer_types)")
    heads = _int(cfg, *_HEADS_KEYS)
    kv_heads = _int(cfg, *_KV_HEADS_KEYS)
    if kv_heads is None:
        if heads is None:
            p.error("config carries no head counts (num_key_value_heads / num_attention_heads)")
        kv_heads = heads  # multi-head attention: every query head owns a KV head
    head_dim = _int(cfg, *_HEAD_DIM_KEYS)
    if head_dim is None:
        hidden = _int(cfg, *_HIDDEN_KEYS)
        if hidden is None or heads is None or hidden % heads:
            p.error("head_dim is absent and cannot be derived from hidden_size / num_attention_heads")
        head_dim = hidden // heads
    # Global layers may bill a different shape (Gemma 4: global_head_dim,
    # num_global_key_value_heads); either falls back to the shared dims.
    global_kv_heads = _int(cfg, *_GLOBAL_KV_HEADS_KEYS) or kv_heads
    global_head_dim = _int(cfg, *_GLOBAL_HEAD_DIM_KEYS) or head_dim
    return layers, {"kv_heads": kv_heads, "head_dim": head_dim}, {"kv_heads": global_kv_heads, "head_dim": global_head_dim}


def _layer_classes(cfg: dict, layers: int, p: argparse.ArgumentParser) -> tuple[list[str], int | None]:
    """Per-layer swa/global classes plus the window: layer_types, then sliding_window_pattern, then a bare window."""
    window = _int(cfg, *_WINDOW_KEYS)
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list):
        classes = []
        for entry in layer_types:
            if entry in _SLIDING_TYPES:
                classes.append("swa")
            elif entry in _GLOBAL_TYPES:
                classes.append("global")
            elif entry in _RECURRENT_TYPES:
                classes.append("recurrent")
            else:
                p.error(f"unsupported layer_types entry {entry!r} — expected sliding, full or linear attention")
        if len(classes) != layers:
            p.error("layer_types length does not match the layer count")
        if "swa" in classes and window is None:
            p.error("sliding layers declared but no sliding_window size")
        return classes, window
    pattern = _int(cfg, "sliding_window_pattern")
    if pattern and window is not None:
        return ["global" if (i + 1) % pattern == 0 else "swa" for i in range(layers)], window
    if window is not None:
        if cfg.get("use_sliding_window") is False:
            return ["global"] * layers, window
        return ["swa"] * layers, window
    return ["global"] * layers, None


def load_config(path: Path, p: argparse.ArgumentParser) -> dict:
    target = path / "config.json" if path.is_dir() else path
    try:
        cfg = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        p.error(f"cannot read a JSON model config from {target}")
    if not isinstance(cfg, dict):
        p.error(f"{target} is not a JSON object")
    if isinstance(cfg.get("text_config"), dict):
        cfg = cfg["text_config"]  # multimodal wrapper: text stack owns the KV
    return cfg


def budget(cfg: dict, context: int, dtype: str, streams: int, page_tokens: int,
           p: argparse.ArgumentParser) -> dict:
    layers, swa_shape, global_shape = _head_shape(cfg, p)
    classes, window = _layer_classes(cfg, layers, p)
    elem = DTYPE_BYTES[dtype]
    shapes = {"swa": swa_shape, "global": global_shape, "recurrent": swa_shape}
    per_class = {cls: {"layers": 0, "kept": 0, "bytes": 0} for cls in shapes}
    for cls in classes:
        kept = min(context, window) if cls == "swa" and window else context
        if cls == "recurrent":
            kept = 0  # linear/recurrent layers hold a fixed-size state, not context-scaled KV
        if page_tokens:
            kept = -(-kept // page_tokens) * page_tokens
        shape = shapes[cls]
        row = per_class[cls]
        row["layers"] += 1
        row["kept"] += kept
        row["bytes"] += int(2 * kept * shape["kv_heads"] * shape["head_dim"] * elem)
    total = sum(r["bytes"] for r in per_class.values())
    naive = int(2 * context * global_shape["kv_heads"] * global_shape["head_dim"] * elem * layers)
    warnings = []
    if per_class["recurrent"]["layers"]:
        warnings.append(
            f"{per_class['recurrent']['layers']} recurrent (linear_attention) layers hold a "
            "fixed-size state, not context-scaled KV — billed as 0 KV tokens")
    if per_class["swa"]["layers"] and window and context < window:
        warnings.append(
            f"context {context} is under the {window}-token window: sliding layers hold the full context")
    max_pos = _int(cfg, "max_position_embeddings", "max_seq_len", "n_positions")
    if max_pos and context > max_pos:
        warnings.append(f"context {context} exceeds max_position_embeddings {max_pos}")
    return {
        "layers": layers, "kv_heads": swa_shape["kv_heads"], "head_dim": swa_shape["head_dim"],
        "global_kv_heads": global_shape["kv_heads"], "global_head_dim": global_shape["head_dim"],
        "sliding_window": window, "context": context, "kv_dtype": dtype,
        "bytes_per_element": elem, "page_tokens": page_tokens or None,
        "classes": per_class,
        "bytes_per_stream": total,
        "bytes_total": total * streams,
        "streams": streams,
        "all_global_bytes": naive,
        "saved_vs_all_global": naive - total,
        "warnings": warnings,
    }


def _gib(n: int) -> str:
    return f"{n / 2**30:.2f} GiB" if n >= 2**20 else f"{n} B"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Per-class KV cache budget for hybrid sliding-window/global attention models")
    p.add_argument("config", type=Path, help="model config.json or a directory containing one")
    p.add_argument("--context", type=int, required=True, help="tokens per stream to budget for")
    p.add_argument("--kv-dtype", default="bf16", choices=sorted(DTYPE_BYTES))
    p.add_argument("--streams", type=int, default=1)
    p.add_argument("--page-tokens", type=int, default=0,
                   help="round kept tokens up to this page size per layer (0 = exact)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.context <= 0 or args.streams <= 0 or args.page_tokens < 0:
        p.error("--context/--streams must be positive, --page-tokens non-negative")
    cfg = load_config(args.config, p)
    rep = budget(cfg, args.context, args.kv_dtype, args.streams, args.page_tokens, p)
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
        return
    print(f"layers {rep['layers']} ({rep['classes']['swa']['layers']} sliding, "
          f"{rep['classes']['global']['layers']} global, "
          f"{rep['classes']['recurrent']['layers']} recurrent)  "
          f"kv_heads {rep['kv_heads']}  head_dim {rep['head_dim']}  "
          f"kv {rep['kv_dtype']}  context {rep['context']}")
    if rep["global_kv_heads"] != rep["kv_heads"] or rep["global_head_dim"] != rep["head_dim"]:
        print(f"  global layers bill kv_heads {rep['global_kv_heads']}  "
              f"head_dim {rep['global_head_dim']}")
    for cls in ("swa", "global", "recurrent"):
        row = rep["classes"][cls]
        if row["layers"]:
            print(f"  {cls:6} {row['layers']:3} layers x {row['kept'] // max(1, row['layers'])} kept tokens"
                  f" -> {_gib(row['bytes'])}")
    saved = rep["saved_vs_all_global"]
    comparison = f"saves {_gib(saved)}" if saved >= 0 else f"costs {_gib(-saved)} more"
    print(f"per stream {_gib(rep['bytes_per_stream'])}; "
          f"x{rep['streams']} stream(s) {_gib(rep['bytes_total'])}; "
          f"all-global would be {_gib(rep['all_global_bytes'])}/stream "
          f"(hybrid {comparison}/stream)")
    for warn in rep["warnings"]:
        print(f"warning: {warn}", file=sys.stderr)


if __name__ == "__main__":
    main()
