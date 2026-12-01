"""Zero-dependency RFC 8032 Ed25519 signing and verification for TensorFold Myelin Hive genomes."""

from __future__ import annotations

import hashlib
import secrets

_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)
_BY = (4 * pow(5, _P - 2, _P)) % _P


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BX = _recover_x(_BY, 0)
assert _BX is not None
_B = (_BX, _BY, 1, (_BX * _BY) % _P)
_ID = (0, 1, 1, 0)


def _point_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(s: int, p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    res = _ID
    cur = p
    while s > 0:
        if s & 1:
            res = _point_add(res, cur)
        cur = _point_add(cur, cur)
        s >>= 1
    return res


def _encode_point(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = pow(z, _P - 2, _P)
    xn = (x * zi) % _P
    yn = (y * zi) % _P
    return (yn | ((xn & 1) << 255)).to_bytes(32, "little")


def _decode_point(raw: bytes) -> tuple[int, int, int, int] | None:
    if len(raw) != 32:
        return None
    val = int.from_bytes(raw, "little")
    y = val & ((1 << 255) - 1)
    sign = (val >> 255) & 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _clamp_scalar(digest: bytes) -> int:
    b = bytearray(digest[:32])
    b[0] &= 248
    b[31] &= 127
    b[31] |= 64
    return int.from_bytes(b, "little")


def generate_seed() -> bytes:
    """Returns a fresh 32-byte cryptographically random Ed25519 private seed."""
    return secrets.token_bytes(32)


def public_key(seed: bytes) -> bytes:
    """Derives the 32-byte RFC 8032 Ed25519 public key from a 32-byte seed."""
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    return _encode_point(_point_mul(_clamp_scalar(h), _B))


def sign(seed: bytes, message: bytes) -> bytes:
    """Produces a deterministic 64-byte RFC 8032 Ed25519 signature."""
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = _clamp_scalar(h)
    prefix = h[32:]
    pk = _encode_point(_point_mul(a, _B))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_enc = _encode_point(_point_mul(r, _B))
    k = int.from_bytes(hashlib.sha512(r_enc + pk + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_enc + s.to_bytes(32, "little")


def verify(pubkey: bytes, message: bytes, signature: bytes) -> bool:
    """Verifies a 64-byte RFC 8032 Ed25519 signature against a 32-byte public key."""
    if len(pubkey) != 32 or len(signature) != 64:
        return False
    a_pt = _decode_point(pubkey)
    r_pt = _decode_point(signature[:32])
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + pubkey + message).digest(), "little") % _L
    lhs = _point_mul(s, _B)
    rhs = _point_add(r_pt, _point_mul(k, a_pt))
    return _encode_point(lhs) == _encode_point(rhs)


def sign_hex(seed_hex: str, message: bytes) -> tuple[str, str]:
    """Returns `(pubkey_hex, signature_hex)` for a hex-encoded 32-byte seed."""
    seed = bytes.fromhex(seed_hex)
    return public_key(seed).hex(), sign(seed, message).hex()


def verify_hex(pubkey_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verifies hex-encoded `(pubkey, signature)` against `message`, returning False on bad hex."""
    try:
        return verify(bytes.fromhex(pubkey_hex), message, bytes.fromhex(signature_hex))
    except ValueError:
        return False
