"""ERNIE 5.5 Flash Preview's stored formats as float64 for the FP64 reference: bf16, block FP8 and MXFP4."""
# The reference follows baidu/vLLM-ERNIE at ba322a5 (Apache-2.0) for baidu/ERNIE-5.5-Flash-Preview at ace1100dcde7.
import numpy as np

# E2M1 by its 4-bit code, the sign in bit 3.
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
BF16_MAX = (2.0 - 2.0 ** -7) * 2.0 ** 127


def bf16(x):
    """x rounded once to bf16 (nearest, ties to even, from float64 with no fp32 step), as float64."""
    x = np.asarray(x, dtype=np.float64)
    _, e = np.frexp(x)
    e = np.maximum(e, -125)  # below 2^-126 the quantum stays 2^-133: bf16's subnormals
    with np.errstate(invalid='ignore', over='ignore'):
        q = np.ldexp(np.rint(np.ldexp(x, 8 - e)), e - 8)
        return np.where(np.isfinite(x) & (np.abs(q) > BF16_MAX), np.copysign(np.inf, x), q)


def fp32(x):
    """x rounded once to fp32 (nearest, ties to even), as float64."""
    return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)


def from_bf16_bits(bits):
    """uint16 bf16 patterns as float64."""
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def e4m3_table():
    """The 256 OCP E4M3 (FN) values by code: bias 7, subnormals below 2^-6, 0x7f and 0xff NaN, no infinity."""
    code = np.arange(256)
    exp, man = (code >> 3) & 15, code & 7
    mag = np.where(exp == 0, man / 8.0 * 2.0 ** -6, (1 + man / 8.0) * np.exp2(exp - 7.0))
    mag = np.where((exp == 15) & (man == 7), np.nan, mag)
    return np.where(code & 128, -mag, mag)


E4M3 = e4m3_table()


def fp8_blocks(codes, scale_inv):
    """A [rows, cols] E4M3 matrix (uint8 codes) times its F32 scale_inv per 128 x 128 block, as float64."""
    codes = np.asarray(codes, dtype=np.uint8)
    s = np.asarray(scale_inv, dtype=np.float32).astype(np.float64)
    rows, cols = codes.shape
    if s.shape != ((rows + 127) // 128, (cols + 127) // 128):
        raise ValueError(f'scale_inv {s.shape} does not cover {codes.shape} in 128 x 128 blocks')
    return E4M3[codes] * np.repeat(np.repeat(s, 128, axis=0), 128, axis=1)[:rows, :cols]


def mxfp4(packed, scales):
    """A [rows, cols] MXFP4 matrix: I8 [rows, cols / 2] (input 2k in the low nibble), E8M0 [rows, cols / 32]."""
    b, e = np.asarray(packed), np.asarray(scales)
    if b.dtype.itemsize != 1 or e.dtype.itemsize != 1:
        raise ValueError(f'expected byte tensors, got {b.dtype} and {e.dtype}')
    b, e = b.view(np.uint8), e.view(np.uint8)
    rows, half = b.shape
    if e.shape != (rows, half * 2 // 32) or half % 16:
        raise ValueError(f'scales {e.shape} do not cover {b.shape} in 32-input groups')
    codes = np.empty((rows, half * 2), dtype=np.uint8)
    codes[:, 0::2], codes[:, 1::2] = b & 15, b >> 4
    scale = np.where(e == 255, np.nan, np.exp2(e.astype(np.float64) - 127))
    return E2M1[codes] * np.repeat(scale, 32, axis=1)
