#!/usr/bin/env python3
"""Compute the digests pinned in zig/src/core/quant_contract/quant_contract_test.zig from the formats' definitions.

This is a second implementation: every weight is a Python Fraction and is rounded once by Python's own round(), which
is exact on fractions and takes ties to even. It shares no code or constants file with the Zig contract it checks.

Usage: python3 tools/quant_contract_goldens.py [--check]
  default: print each table's digest
  --check: exit 1 unless the Zig test pins exactly these digests
"""
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

PINNED = Path(__file__).resolve().parents[1] / "zig/src/core/quant_contract/quant_contract_test.zig"
NAN, INF = "nan", "inf"
# precision with the hidden bit, exponent of the least subnormal, first power of two past the range, stored word bits
FP32, BF16, FP16 = (24, -149, 128, 32), (8, -133, 128, 16), (11, -24, 16, 16)
FP16_WORDS = [0x0000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x3C01, 0x7BFF, 0x7C00, 0x7E00, 0x8000, 0x8001, 0x83FF, 0x8400,
              0xBC00, 0xBC01, 0xFBFF, 0xFC00]
U32 = 0xFFFFFFFF


def power(n):
    return Fraction(2) ** n


def word(negative, size, form):
    """The word of a value given as its sign and its magnitude: a Fraction, INF or NAN."""
    precision, least, past, bits = form
    stored = precision - 1
    top = (1 << (bits - 1 - stored)) - 1
    if size is NAN:
        return top << stored | 1 << (stored - 1)
    sign = int(negative) << (bits - 1)
    if size is INF:
        return sign | top << stored
    if size == 0:
        return sign
    e = size.numerator.bit_length() - size.denominator.bit_length()
    if size < power(e):
        e -= 1  # now 2^e <= size < 2^(e + 1)
    last = max(e - stored, least)
    n = round(size / power(last))
    if n >= power(past - last):
        return sign | top << stored
    if n < 1 << stored:
        return sign | n  # subnormal
    if n == 1 << precision:
        n, last = n >> 1, last + 1
    return sign | (last - least + 1) << stored | n - (1 << stored)


def fp16(bits):
    """An fp16 word's sign and magnitude, unpacked by Python's struct module."""
    value = struct.unpack("<e", struct.pack("<H", bits))[0]
    size = NAN if value != value else INF if abs(value) == float("inf") else Fraction(abs(value))
    return bits >> 15 == 1, size


def times(a, b):
    (na, a), (nb, b) = a, b
    if a is NAN or b is NAN or (INF in (a, b) and 0 in (a, b)):
        return False, NAN
    return na != nb, INF if INF in (a, b) else a * b


def plus(a, b):
    (na, a), (nb, b) = a, b
    if a is NAN or b is NAN or (a is INF and b is INF and na != nb):
        return False, NAN
    if INF in (a, b):
        return (na if a is INF else nb), INF
    total = (-a if na else a) + (-b if nb else b)
    return (total < 0 if total else na and nb), abs(total)


def e4m3(code):
    e, m = code >> 3 & 15, code & 7
    if e == 15 and m == 7:
        return False, NAN
    return code > 127, Fraction(m, 8) * power(-6) if e == 0 else (1 + Fraction(m, 8)) * power(e - 7)


def e2m1(code):
    return code > 7, Fraction([0, 1, 2, 3, 4, 6, 8, 12][code & 7], 2)


def ue8m0(byte):
    return False, NAN if byte == 255 else power(byte - 127)


def byte_sum(x):
    return sum(x.to_bytes(4, "little"))


def mul1(s):
    pair = times((False, Fraction(1024 + byte_sum(s * 0x83DCD12D & U32))), fp16(0x1EEE))
    return plus(pair, fp16(0xC931))


def mul24(s):
    q = (byte_sum(s * 0x00DCD12D & U32) - 509) // 4
    return q < 0, abs(q) * Fraction(4 * 887, 131072)


def halves(x):
    x = x & 0x8FFF8FFF ^ 0x3B603B60
    return plus(fp16(x & 0xFFFF), fp16(x >> 16))


def picks(bits):
    """Both table entries each symbol picks: 64 symbols on each of 32 lanes, the symbols from a linear congruence."""
    symbol = 1
    for lane in range(32):
        state = 0x13579BDF ^ (lane * 0x9E3779B1 & U32)
        for at in range(64):
            symbol = symbol * 1664525 + 1013904223 & U32
            s = symbol >> (32 - 2 * bits)
            h = state * 0x9E3779B1 & U32
            if at % 2 == 0:
                coset = h >> 16 & 63
            low = 0 if bits == 5 else 2  # state bits below the symbol's
            index = (s << low) ^ (h >> (32 - 2 * bits - low))
            yield coset << 16 | index
            state = (state << 2 * bits | s) & U32


def tables():
    """Each table's name and its words, in the order the Zig test visits them."""
    mxfp8 = [times(e4m3(i & 255), ue8m0(i >> 8)) for i in range(1 << 16)]
    yield "mxfp8", [word(*v, FP32) for v in mxfp8]
    yield "mxfp8_bf16", [word(*v, BF16) for v in mxfp8]
    yield "mxfp4", [word(*times(e2m1(i & 15), ue8m0(i >> 4)), FP32) for i in range(1 << 12)]
    yield "nvfp4", [word(*times(e2m1(i & 15), e4m3(i >> 4)), FP32) for i in range(1 << 12)]
    yield "inst3", [word(*halves(s * 89226354 + 64248484 & U32), FP16) for s in range(1 << 16)]
    yield "mcg", [word(*halves(s * 0xCBAC1FED & U32), FP16) for s in range(1 << 16)]
    yield "mul1", [word(*mul1(s), FP16) for s in range(1 << 16)]
    yield "mul24", [word(*mul24(s), FP16) for s in range(1 << 16)]
    for bits in (3, 4, 5):
        yield f"tfq3_picks{bits}", list(picks(bits))
    v = [fp16(w) for w in FP16_WORDS]
    yield "tfq3_weight", [word(*plus(times(a, b), c), FP16) for a in v for b in v for c in v]


def digest(words):
    """FNV-1a, 64 bits, over the words as four little-endian bytes each."""
    h = 0xCBF29CE484222325
    for w in words:
        for b in w.to_bytes(4, "little"):
            h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    want = {name: digest(words) for name, words in tables()}
    if "--check" not in sys.argv[1:]:
        for name, value in want.items():
            print(f"{name} 0x{value:016x}")
        return
    rows = re.findall(r"\.(\w+) => (0x[0-9a-f]{16}),", PINNED.read_text(encoding="utf-8"))
    if len(rows) != len(want) or {name: int(value, 16) for name, value in rows} != want:
        sys.exit(f"{PINNED}: the pinned digests differ from the formats' definitions")
    print(f"{len(want)} digests match")


if __name__ == "__main__":
    main()
