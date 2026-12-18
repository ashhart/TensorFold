#!/usr/bin/env python3
"""Regenerate zig/src/core/exl3_ngram_k4_golden.zig from an independent reference implementation.

Provenance contract: the expected outputs in the golden file are computed by THIS script's
numpy/python implementation of the EXL3 n-gram row format (written directly from the format
semantics: little-endian fp16 scale, ring of K-bit symbols assembling a 16-bit state, mul1
codebook hash, f32 fused multiply-add with the head bias). They are NOT computed by the zig
decoder under test. The zig decoder passing these vectors means two independent implementations
agree bit-exactly.

The mul1 codebook and the exact rounding chain (f64-exact arithmetic, one rounding to fp32 for
the mulAdd result, one more to fp16 for the stored output - mirroring zig's @mulAdd(f32,...) then
@floatCast(f16)) are replicated here with math.fma on inputs exactly representable in f64, so the
f64 product-sum is exact and the two roundings are the correctly rounded ones.

Usage: python3 tools/k4_golden_gen.py [--check]
  default: rewrite zig/src/core/exl3_ngram_k4_golden.zig in place
  --check: verify the existing file matches what this script would generate (exit 1 if not)
"""
import math
import sys

try:
    import numpy as np
except ImportError:
    sys.exit("numpy required: pip install numpy")

MUL1_MUL = 0x83DCD12D
SCALE_CB_BITS = 0x1EEE  # fp16 bit pattern
BIAS_CB_BITS = 0xC931   # fp16 bit pattern


def fp16_from_bits(bits):
    return float(np.array([bits], dtype=np.uint16).view(np.float16)[0])


def codebook_mul1(state):
    """f16 value of one 16-bit state under the mul1 codebook; one fp16 rounding."""
    x = (int(state) * MUL1_MUL) & 0xFFFFFFFF
    h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    v = h * fp16_from_bits(SCALE_CB_BITS) + fp16_from_bits(BIAS_CB_BITS)  # exact in f64
    return np.float16(v)


def decode_row(packed_row, head_bias, dim, k):
    """Reference decode of one packed n-gram row: independent of any zig code."""
    packed_row = bytes(packed_row)
    scale = float(np.frombuffer(packed_row[:2], dtype=np.float16)[0])
    jcount = (15 + k) // k
    stream_int = int.from_bytes(packed_row[2:], "little")
    out = np.empty(dim, dtype=np.float16)
    for i in range(dim):
        state = 0
        for j in range(jcount):
            pos = (i + dim - (j % dim)) % dim
            bit = pos * k
            symbol = (stream_int >> bit) & ((1 << k) - 1)
            state |= symbol << (j * k)
        state &= 0xFFFF
        decoded = float(codebook_mul1(state))
        bias = float(np.frombuffer(head_bias[i * 2: i * 2 + 2], dtype=np.float16)[0])
        # zig @mulAdd(f32, decoded, scale, bias) then @floatCast(f16): the f64 fma is exact on
        # these inputs, so rounding to f32 then f16 reproduces both zig roundings exactly.
        out[i] = np.float16(np.float32(math.fma(decoded, scale, bias)))
    return out


def emit_zig(rows, bias, expects):
    def fmt_u8(name, data):
        hexes = ", ".join(f"0x{b:02x}" for b in data)
        return f"pub const {name} = [_]u8{{ {hexes} }};\n"

    def fmt_u16(name, vals):
        hexes = ", ".join(f"0x{v:04x}" for v in vals)
        return f"pub const {name} = [_]u16{{ {hexes} }};\n"

    out = (
        "//! Bit-exact K=4 n-gram decode golden vectors - independent numpy reference, tools/k4_golden_gen.py.\n\n"
    )
    for i, row in enumerate(rows):
        out += fmt_u8(f"row{i}", row)
    out += fmt_u8("bias", bias)
    for i, exp in enumerate(expects):
        out += fmt_u16(f"expect{i}", exp)
    return out


def main():
    dim, k = 128, 4
    # deterministic pseudo-random packed rows + bias: same values as currently committed,
    # so regeneration is stable. The row bytes themselves are arbitrary format-valid inputs.
    rng = np.random.RandomState(0x4B34)
    words_len = 1 + dim * k // 16
    rows = [bytes(rng.randint(0, 256, size=words_len * 2, dtype=np.uint8)) for _ in range(4)]
    # force a non-zero, normal fp16 scale in each row's first word for a meaningful decode
    rows = [bytes([0x00, 0x38]) + r[2:] for r in rows]
    bias = bytes(rng.randint(0, 256, size=dim * 2, dtype=np.uint8))
    expects = [decode_row(r, bias, dim, k).view(np.uint16) for r in rows]
    text = emit_zig(rows, bias, expects)
    path = "zig/src/core/exl3_ngram_k4_golden.zig"
    if "--check" in sys.argv:
        try:
            current = open(path).read()
        except FileNotFoundError:
            sys.exit(f"{path}: missing")
        if current == text:
            print(f"{path}: up to date")
        else:
            sys.exit(f"{path}: differs from generator output - rerun tools/k4_golden_gen.py")
    else:
        open(path, "w", newline="\n").write(text)
        print(f"{path}: regenerated")


if __name__ == "__main__":
    main()
