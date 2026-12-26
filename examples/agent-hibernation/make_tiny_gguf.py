#!/usr/bin/env python3
"""Generate a tiny deterministic dense Llama GQA GGUF v3 checkpoint for agent hibernation demos and CI."""
import argparse
import hashlib
from pathlib import Path
import struct

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

KIND_UINT32 = 4
KIND_FLOAT32 = 6
KIND_STRING = 8
KIND_ARRAY = 9
TENSOR_F32 = 0


def gpt2_ascii_pieces():
    """Return valid-UTF-8 GPT-2 ByteLevel pieces for printable ASCII plus tab and newline."""
    byte_to_cp = []
    next_cp = 256
    for b in range(256):
        printable = (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (b >= 0xAE)
        if printable:
            byte_to_cp.append(b)
        else:
            byte_to_cp.append(next_cp)
            next_cp += 1
    ascii_bytes = [0x09, 0x0A] + list(range(0x20, 0x7F))
    return [chr(byte_to_cp[b]) for b in ascii_bytes]


def align_up(value, align=GGUF_ALIGNMENT):
    """Round value up to the next multiple of align."""
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def pack_str(text):
    """Serialize a GGUF length-prefixed UTF-8 string."""
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def pack_kv_str(key, val):
    """Serialize a GGUF string metadata entry."""
    return pack_str(key) + struct.pack("<I", KIND_STRING) + pack_str(val)


def pack_kv_u32(key, val):
    """Serialize a GGUF uint32 metadata entry."""
    return pack_str(key) + struct.pack("<II", KIND_UINT32, val)


def pack_kv_f32(key, val):
    """Serialize a GGUF float32 metadata entry."""
    return pack_str(key) + struct.pack("<If", KIND_FLOAT32, val)


def pack_kv_str_array(key, items):
    """Serialize a GGUF string array metadata entry."""
    parts = [pack_str(key), struct.pack("<IIQ", KIND_ARRAY, KIND_STRING, len(items))]
    parts.extend(pack_str(item) for item in items)
    return b"".join(parts)


def build_tiny_gguf(layers=2, hidden=32, inter=32, heads=4, kv_heads=2, context_length=512, seed=0x20261225):
    """Build a complete, valid, deterministic dense Llama GQA GGUF v3 byte buffer."""
    if hidden % heads != 0 or heads % kv_heads != 0:
        raise ValueError("hidden must be divisible by heads and heads by kv_heads")
    head_dim = hidden // heads
    kv_dim = kv_heads * head_dim

    tokens = ["<|bos|>"] + gpt2_ascii_pieces() + ["<|eos|>"]
    vocab = len(tokens)

    descs = []
    offset = 0

    def add_tensor(name, d0, d1=0):
        nonlocal offset
        offset = align_up(offset)
        rank = 1 if d1 == 0 else 2
        shape = (d0,) if d1 == 0 else (d0, d1)
        elems = d0 if d1 == 0 else d0 * d1
        nbytes = elems * 4
        descs.append((name, rank, shape, offset, nbytes))
        offset += nbytes

    add_tensor("token_embd.weight", hidden, vocab)
    add_tensor("output_norm.weight", hidden)
    add_tensor("output.weight", hidden, vocab)
    for layer in range(layers):
        add_tensor(f"blk.{layer}.attn_norm.weight", hidden)
        add_tensor(f"blk.{layer}.ffn_norm.weight", hidden)
        add_tensor(f"blk.{layer}.attn_q.weight", hidden, hidden)
        add_tensor(f"blk.{layer}.attn_k.weight", hidden, kv_dim)
        add_tensor(f"blk.{layer}.attn_v.weight", hidden, kv_dim)
        add_tensor(f"blk.{layer}.attn_output.weight", hidden, hidden)
        add_tensor(f"blk.{layer}.ffn_gate.weight", hidden, inter)
        add_tensor(f"blk.{layer}.ffn_up.weight", hidden, inter)
        add_tensor(f"blk.{layer}.ffn_down.weight", inter, hidden)

    kvs = [
        pack_kv_str("general.architecture", "llama"),
        pack_kv_str("general.name", "tensorfold-hibernation-demo-tiny"),
        pack_kv_u32("llama.block_count", layers),
        pack_kv_u32("llama.embedding_length", hidden),
        pack_kv_u32("llama.feed_forward_length", inter),
        pack_kv_u32("llama.attention.head_count", heads),
        pack_kv_u32("llama.attention.head_count_kv", kv_heads),
        pack_kv_u32("llama.context_length", context_length),
        pack_kv_u32("llama.rope.dimension_count", head_dim),
        pack_kv_f32("llama.rope.freq_base", 10000.0),
        pack_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        pack_kv_str("tokenizer.ggml.model", "gpt2"),
        pack_kv_str_array("tokenizer.ggml.tokens", tokens),
        pack_kv_u32("tokenizer.ggml.bos_token_id", 0),
        pack_kv_u32("tokenizer.ggml.eos_token_id", vocab - 1),
    ]

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(descs), len(kvs)))
    for kv in kvs:
        header.extend(kv)

    for name, rank, shape, tensor_off, _ in descs:
        header.extend(pack_str(name))
        header.extend(struct.pack("<I", rank))
        for dim in shape:
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<IQ", TENSOR_F32, tensor_off))

    pad = align_up(len(header)) - len(header)
    header.extend(b"\x00" * pad)

    data = bytearray(offset)
    state = seed & 0xFFFFFFFFFFFFFFFF
    for name, _, _, tensor_off, nbytes in descs:
        count = nbytes // 4
        if "norm" in name:
            vals = [1.0] * count
        else:
            vals = []
            for _ in range(count):
                state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
                bucket = (state >> 33) % 11
                vals.append((bucket - 5) * 0.0625)
        struct.pack_into(f"<{count}f", data, tensor_off, *vals)

    return bytes(header) + bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output .gguf file path")
    parser.add_argument("--layers", type=int, default=2, help="Transformer layer count (default: 2)")
    parser.add_argument("--hidden", type=int, default=32, help="Hidden width (default: 32)")
    parser.add_argument("--context-length", type=int, default=512, help="Context length (default: 512)")
    parser.add_argument("--seed", type=int, default=0x20261225, help="Deterministic weight PRNG seed")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = build_tiny_gguf(
        layers=args.layers,
        hidden=args.hidden,
        inter=args.hidden,
        context_length=args.context_length,
        seed=args.seed,
    )
    out_path.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    print(f"{out_path} ({len(blob)} bytes, sha256={digest})")


if __name__ == "__main__":
    main()
