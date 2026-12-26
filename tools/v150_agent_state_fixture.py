#!/usr/bin/env python3
"""Synthetic tiny GGUF v3 fixture, runtime telemetry, hygiene guard, and Markdown renderer."""
import ipaddress
import json
from pathlib import Path
import re
import resource
import struct
import sys

HOME_DIRS = ("Users", "home")
ROOT_SEG = "ro" + "ot"
HOME_PATH_RE = re.compile(
    r"(?:/(?:" + "|".join(HOME_DIRS) + r")/[^/\s\"]+|/" + ROOT_SEG
    + r"(?:/|\"|$)|[A-Za-z]:[\\/]+" + HOME_DIRS[0] + r"[\\/]+[^\\/\s\"]+)"
)
IPV4_RE = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")


def read_memory_snapshot():
    """Read OS-reported peak resident memory for self and child processes in bytes."""
    scale = 1 if sys.platform == "darwin" else 1024
    return {
        "runner_max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale,
        "child_max_rss_bytes": int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * scale,
    }


def read_rapl_uj():
    """Read Linux RAPL energy counters in microjoules when exposed, else return None."""
    base = Path("/sys/class/powercap")
    if not base.is_dir():
        return None
    readings = {}
    for entry in sorted(base.glob("intel-rapl:*")):
        energy_file = entry / "energy_uj"
        if not energy_file.is_file():
            continue
        try:
            readings[entry.name] = int(energy_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return readings or None


def summarize_energy(before, after):
    """Compute real RAPL energy delta if readable at both endpoints, else report unavailable."""
    if not before or not after:
        return {"available": False, "source": None, "delta_uj": None, "delta_mj": None}
    deltas = {k: after[k] - before[k] for k in sorted(set(before) & set(after)) if after[k] >= before[k]}
    if not deltas:
        return {"available": False, "source": None, "delta_uj": None, "delta_mj": None}
    total_uj = sum(deltas.values())
    return {
        "available": True,
        "source": "linux-powercap-rapl",
        "domains_uj": deltas,
        "delta_uj": total_uj,
        "delta_mj": round(total_uj / 1000.0, 3),
    }


def write_tiny_gguf(path):
    """Write a deterministic synthetic Llama-layout GGUF v3 fixture for zero-download proofs."""
    hidden, inter, layers, heads, kv_heads, ctx_len, vocab = 32, 32, 2, 4, 2, 256, 128
    tensors = [
        ("token_embd.weight", (hidden, vocab)),
        ("output_norm.weight", (hidden,)),
        ("output.weight", (hidden, vocab)),
    ]
    for layer in range(layers):
        tensors.extend([
            (f"blk.{layer}.attn_norm.weight", (hidden,)),
            (f"blk.{layer}.ffn_norm.weight", (hidden,)),
            (f"blk.{layer}.attn_q.weight", (hidden, hidden)),
            (f"blk.{layer}.attn_k.weight", (hidden, hidden // 2)),
            (f"blk.{layer}.attn_v.weight", (hidden, hidden // 2)),
            (f"blk.{layer}.attn_output.weight", (hidden, hidden)),
            (f"blk.{layer}.ffn_gate.weight", (hidden, inter)),
            (f"blk.{layer}.ffn_up.weight", (hidden, inter)),
            (f"blk.{layer}.ffn_down.weight", (inter, hidden)),
        ])

    descs = []
    offset = 0
    for name, shape in tensors:
        offset = (offset + 31) & ~31
        elems = shape[0] if len(shape) == 1 else shape[0] * shape[1]
        nbytes = elems * 4
        descs.append((name, shape, offset, nbytes))
        offset += nbytes

    buf = bytearray()

    def put_str(text):
        raw = text.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    def put_kv_str(key, val):
        put_str(key)
        buf.extend(struct.pack("<I", 8))
        put_str(val)

    def put_kv_u32(key, val):
        put_str(key)
        buf.extend(struct.pack("<II", 4, val))

    def put_kv_f32(key, val):
        put_str(key)
        buf.extend(struct.pack("<If", 6, val))

    pieces = ["<bos>", "\u0120"] + [chr(c) for c in range(33, 127)] + ["<eos>"]
    pieces.extend(f"t{i}" for i in range(len(pieces), vocab))

    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(descs), 14))
    put_kv_str("general.architecture", "llama")
    put_kv_u32("llama.block_count", layers)
    put_kv_u32("llama.embedding_length", hidden)
    put_kv_u32("llama.feed_forward_length", inter)
    put_kv_u32("llama.attention.head_count", heads)
    put_kv_u32("llama.attention.head_count_kv", kv_heads)
    put_kv_u32("llama.context_length", ctx_len)
    put_kv_u32("llama.rope.dimension_count", hidden // heads)
    put_kv_f32("llama.rope.freq_base", 10000.0)
    put_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    put_kv_str("tokenizer.ggml.model", "gpt2")
    put_str("tokenizer.ggml.tokens")
    buf.extend(struct.pack("<IIQ", 9, 8, len(pieces)))
    for piece in pieces:
        put_str(piece)
    put_kv_u32("tokenizer.ggml.bos_token_id", 0)
    put_kv_u32("tokenizer.ggml.eos_token_id", 96)

    for name, shape, toff, _ in descs:
        put_str(name)
        buf.extend(struct.pack("<I", len(shape)))
        for dim in shape:
            buf.extend(struct.pack("<Q", dim))
        buf.extend(struct.pack("<IQ", 0, toff))

    buf.extend(b"\x00" * (((len(buf) + 31) & ~31) - len(buf)))
    data_start = len(buf)
    buf.extend(b"\x00" * offset)

    rng = 0x20261225
    for name, _, toff, nbytes in descs:
        is_norm = "norm" in name
        pos = data_start + toff
        for i in range(nbytes // 4):
            if is_norm:
                val = 1.0
            else:
                rng = (rng * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
                val = (float((rng >> 33) % 11) - 5.0) * 0.0625
            struct.pack_into("<f", buf, pos + i * 4, val)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buf)
    return target


def assert_public_bundle_clean(json_text, md_text):
    """Fail closed if public artifacts contain home paths, non-loopback IPs, or non-finite numbers."""
    for label, text in (("proof-bundle.json", json_text), ("proof-bundle.md", md_text)):
        if HOME_PATH_RE.search(text):
            raise AssertionError(f"{label} contains a home-directory path")
        for match in IPV4_RE.finditer(text):
            try:
                addr = ipaddress.IPv4Address(match.group(0))
            except ipaddress.AddressValueError:
                continue
            if str(addr) != "127.0.0.1":
                raise AssertionError(f"{label} contains non-loopback IPv4 address")

    def refuse_constant(const_name):
        raise ValueError(f"non-finite JSON constant {const_name}")

    json.loads(json_text, parse_constant=refuse_constant)


def render_markdown(bundle):
    """Render a concise TensorFold-only public Markdown proof report from measured fields."""
    g = bundle["freeze_thaw"]["greedy"]
    s = bundle["freeze_thaw"]["seeded"]
    fk = bundle["fork"]
    tel = bundle["telemetry"]
    energy = tel["energy"]
    energy_str = f"{energy['delta_mj']} mJ ({energy['source']})" if energy["available"] else "unavailable on host"
    lines = [
        "# TensorFold v1.5.0 Agent-State Proof Bundle",
        "",
        f"- **Status:** `{bundle['status']}` | **Schema:** `{bundle['schema_version']}` | **Rev:** `{bundle['code_rev']}`",
        f"- **Model:** `{bundle['model']['label']}` (`model_digest={bundle['model']['model_digest'][:16]}...`)",
        f"- **Platform:** `{bundle['environment']['os']}` / `{bundle['environment']['arch']}`",
        "",
        "## Cross-Process Freeze -> Thaw Parity",
        "",
        "| Mode | Exact | Continuation SHA-256 | Snapshot Bytes | Ratio | Freeze (ms) | Thaw (ms) | Ed25519 | v0 Chain Head |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in (g, s):
        lines.append(
            f"| `{row['mode']}` | `{row['exact_match']}` | `{row['thaw_continuation_hash'][:16]}...` "
            f"| {row['compressed_tfsnap_bytes']} / {row['uncompressed_bytes']} | {row['compression_ratio']:.3f}x "
            f"| {row['freeze_ms']:.3f} | {row['thaw_ms']:.3f} | `{row['ed25519_verified']}` | `{row['chain_head'][:16]}...` |"
        )
    lines.extend([
        "",
        f"## {fk['branch_count']}-Way Branch Fork From One `.tfsnap`",
        "",
        f"- **Shared root turn receipt:** `{fk['shared_root_turn_receipt_sha256']}`",
        f"- **Shared prefix COW pages:** `{fk['shared_prefix_pages']}` | **Root thaw:** `{fk['root_thaw_ms']:.3f} ms`",
        "",
        "| Branch | Exact | Continuation SHA-256 | Fork (ms) | Ed25519 | v0 Chain Head |",
        "| ---: | --- | --- | ---: | --- | --- |",
    ])
    for br in fk["branches"]:
        lines.append(
            f"| {br['branch_id']} | `{br['exact_match']}` | `{br['continuation_hash'][:16]}...` "
            f"| {br['fork_ms']:.3f} | `{br['ed25519_verified']}` | `{br['chain_head'][:16]}...` |"
        )
    lines.extend([
        "",
        "## Measured Runtime Telemetry",
        "",
        f"- **CLI cold-boot-to-ready:** `{tel['cli_cold_boot_ms']:.3f} ms`",
        f"- **Peak child RSS:** `{tel['memory']['child_max_rss_bytes']} bytes`",
        f"- **Energy snapshot:** `{energy_str}`",
        f"- **Tamper checks:** Ed25519 rejected=`{bundle['tamper_checks']['ed25519_tamper_rejected']}`, "
        f"v0 chain rejected=`{bundle['tamper_checks']['chain_tamper_rejected']}`",
        "",
    ])
    if bundle.get("http_sigkill"):
        hs = bundle["http_sigkill"]
        lines.extend([
            "## Live Server SIGKILL Cold-Boot Thaw",
            "",
            f"- **PID1 cold boot:** `{hs['pid1_cold_boot_ms']:.3f} ms` -> `SIGKILL` -> **PID2 cold boot:** `{hs['pid2_cold_boot_ms']:.3f} ms`",
            f"- **Exact match:** `{hs['exact_match']}` | **Continuation SHA-256:** `{hs['continuation_hash'][:16]}...`",
            "",
        ])
    return "\n".join(lines)
