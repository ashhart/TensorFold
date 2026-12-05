"""ERNIE 5.5 synthetic weights: the bytes synth.zig makes from a tensor's name, for the FP64 reference."""
import math
import struct

M32 = 0xFFFFFFFF
VHA_RANK = 16
MULTIMAX_PIECES = 4


def fnv1a(name: str) -> int:
    """32-bit FNV-1a of a tensor name: its seed."""
    h = 0x811C9DC5
    for b in name.encode():
        h = ((h ^ b) * 0x01000193) & M32
    return h


def mix(seed: int, i: int) -> int:
    """A 32-bit hash of (seed, index), k3_synth's."""
    x = (i ^ (seed * 0x9E3779B9)) & M32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & M32
    return x ^ (x >> 16)


def code8_value(code: int) -> float:
    """An FP8 E4M3 code the fill makes: exponent field 6 to 9, so a normal value from 2^-1 to 7.5."""
    v = 2.0 ** (((code >> 3) & 15) - 7) * (1 + (code & 7) / 8)
    return -v if code & 0x80 else v


def code8_rms() -> float:
    """The RMS of the fill's E4M3 codes over their exponents and mantissas, which the block scales divide by."""
    return math.sqrt(sum(code8_value((e << 3) | m) ** 2 for e in range(6, 10) for m in range(8)) / 32)


def round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


def fan_exp(fan_in: int) -> int:
    """The exponent that puts a fan_in-wide row of 'w' values (byte minus 128, rms ~74) at unit scale (k3_synth's)."""
    return round_half_up(math.log2(74.0 * math.sqrt(fan_in))) - 1


def scale_exp(fan_in: int) -> int:
    """The exponent of the block scales that puts a fan_in-wide row of the fill's E4M3 codes at unit scale."""
    return round_half_up(math.log2(code8_rms() * math.sqrt(fan_in)))


def rule(name: str, dtype: str, dims) -> tuple:
    """The fill of a tensor: its kind and base exponent, from its dtype and then its name."""
    if dtype == "I8":
        return "byte", 0
    if dtype == "F8_E8M0":
        return "e8", 7
    if dtype == "F8_E4M3":
        return "code8", 0
    if name.endswith("_scale_inv"):
        return "pow2", scale_exp(128 * dims[-1])
    if name.endswith(("norm.weight", "routed_scaling_factor_param")):
        return "one", 0
    if name.endswith("bias"):
        return "w", 8
    if name.endswith(("mapping_proj.weight", "hc_head_fn")):
        return "w", fan_exp(dims[0])
    if name.endswith("embed_tokens.weight"):
        return "w", 7
    return "w", fan_exp(dims[-1]) if len(dims) == 2 else 6


def value(x: int, kind: str, e0: int):
    """One element from its hash: a byte, an E8M0 or E4M3 code, or an exact float."""
    if kind == "byte":
        return x & 0xFF
    if kind == "e8":
        return 127 - e0 - ((x >> 8) & 3)
    if kind == "code8":
        return (((x >> 8) & 1) << 7) | ((6 + ((x >> 9) & 3)) << 3) | (x & 7)
    if kind == "pow2":
        return 2.0 ** -(e0 + ((x >> 8) & 1))
    if kind == "one":
        return 1.0 + ((x & 63) - 32) / 128.0
    return ((x & 0xFF) - 128) * 2.0 ** -(e0 + ((x >> 8) & 3))


def element_bytes(v, dtype: str) -> bytes:
    if dtype in ("I8", "F8_E8M0", "F8_E4M3"):
        return bytes([v])
    if dtype == "F32":
        return struct.pack("<f", v)
    return struct.pack("<f", v)[2:]  # BF16: the values are on its grid, so its high half is the value


def fill(name: str, dtype: str, dims, start: int, count: int) -> bytes:
    """Elements start .. start + count of tensor `name`, as its little-endian bytes."""
    kind, e0 = rule(name, dtype, dims)
    seed = fnv1a(name)
    return b"".join(element_bytes(value(mix(seed, i), kind, e0), dtype) for i in range(start, start + count))
