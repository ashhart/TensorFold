import { createHmac } from 'node:crypto';
import { keccak256 } from './keccak256.js';
import { ForgeError, secureZero } from './types.js';

// secp256k1 curve parameters: y^2 = x^3 + 7 (mod P)
const P = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2fn;
const N = 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141n;
export const SECP256K1_HALF_N = 0x7fffffffffffffffffffffffffffffff5d576e7357a4501ddfe92f46681b20a0n;
const GX = 0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798n;
const GY = 0x483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8n;
const SQRT_EXP = (P + 1n) >> 2n; // P ≡ 3 (mod 4)

const DIGEST_RE = /^0x[0-9a-fA-F]{64}$/;
const SIG_RE = /^0x[0-9a-fA-F]{130}$/;
const PRIVKEY_RE = /^(?:0x)?([0-9a-fA-F]{64})$/;
const ZERO_EVM_ADDR = `0x${'0'.repeat(40)}`;
const RFC6979_MAX_ATTEMPTS = 1024;

type Point = readonly [bigint, bigint] | null;

function mod(a: bigint, m: bigint): bigint {
  const r = a % m;
  return r >= 0n ? r : r + m;
}

function modPow(base: bigint, exp: bigint, m: bigint): bigint {
  let result = 1n;
  let b = mod(base, m);
  let e = exp;
  while (e > 0n) {
    if ((e & 1n) === 1n) result = (result * b) % m;
    b = (b * b) % m;
    e >>= 1n;
  }
  return result;
}

function modInv(a: bigint, m: bigint): bigint {
  const v = mod(a, m);
  if (v === 0n) throw new ForgeError('InvalidSignature', 'Non-invertible scalar in secp256k1 recovery');
  // Extended Euclidean algorithm over prime modulus m.
  let t = 0n;
  let newT = 1n;
  let r = m;
  let newR = v;
  while (newR !== 0n) {
    const q = r / newR;
    [t, newT] = [newT, t - q * newT];
    [r, newR] = [newR, r - q * newR];
  }
  if (r !== 1n) throw new ForgeError('InvalidSignature', 'Non-invertible scalar in secp256k1 recovery');
  return t < 0n ? t + m : t;
}

function pointAdd(p1: Point, p2: Point): Point {
  if (p1 === null) return p2;
  if (p2 === null) return p1;
  const [x1, y1] = p1;
  const [x2, y2] = p2;
  if (x1 === x2) {
    if (mod(y1 + y2, P) === 0n) return null;
    const lam = mod(3n * x1 * x1 * modInv(2n * y1, P), P);
    const x3 = mod(lam * lam - 2n * x1, P);
    const y3 = mod(lam * (x1 - x3) - y1, P);
    return [x3, y3];
  }
  const lam = mod((y2 - y1) * modInv(x2 - x1, P), P);
  const x3 = mod(lam * lam - x1 - x2, P);
  const y3 = mod(lam * (x1 - x3) - y1, P);
  return [x3, y3];
}

function pointMul(k: bigint, pt: Point): Point {
  let acc: Point = null;
  let addend: Point = pt;
  let scalar = mod(k, N);
  while (scalar > 0n) {
    if ((scalar & 1n) === 1n) acc = pointAdd(acc, addend);
    addend = pointAdd(addend, addend);
    scalar >>= 1n;
  }
  return acc;
}

function bigintToBytes32(value: bigint): Uint8Array {
  const out = new Uint8Array(32);
  let v = value;
  for (let i = 31; i >= 0 && v > 0n; i--) {
    out[i] = Number(v & 0xffn);
    v >>= 8n;
  }
  return out;
}

function bytes32ToBigint(bytes: Uint8Array): bigint {
  let out = 0n;
  for (let i = 0; i < bytes.byteLength; i++) {
    out = (out << 8n) | BigInt(bytes[i]!);
  }
  return out;
}

function parsePrivateKeyScalar(privateKeyHex: string): bigint {
  if (typeof privateKeyHex !== 'string') {
    throw new ForgeError('InvalidInput', 'secp256k1 private key must be a 32-byte hex string');
  }
  const m = PRIVKEY_RE.exec(privateKeyHex);
  if (!m) {
    throw new ForgeError('InvalidInput', 'secp256k1 private key must be 64 hex characters');
  }
  const scalar = BigInt(`0x${m[1]!}`);
  if (scalar === 0n || scalar >= N) {
    throw new ForgeError('InvalidInput', 'secp256k1 private key must be in [1, N - 1]');
  }
  return scalar;
}

function pointToEvmAddress(pub: readonly [bigint, bigint]): string {
  const uncompressed64 = new Uint8Array(64);
  uncompressed64.set(bigintToBytes32(pub[0]), 0);
  uncompressed64.set(bigintToBytes32(pub[1]), 32);
  const hash = keccak256(uncompressed64);
  let addr = '0x';
  for (let i = 12; i < 32; i++) addr += hash[i]!.toString(16).padStart(2, '0');
  if (addr === ZERO_EVM_ADDR) {
    throw new ForgeError('InvalidSignature', 'Recovered zero EVM address');
  }
  return addr;
}

function hmacSha256(key: Uint8Array, chunks: readonly Uint8Array[]): Uint8Array {
  const mac = createHmac('sha256', key);
  for (const chunk of chunks) mac.update(chunk);
  const digest = mac.digest();
  try {
    return new Uint8Array(digest);
  } finally {
    secureZero(digest);
  }
}

function replaceZeroized(prev: Uint8Array, next: Uint8Array): Uint8Array {
  secureZero(prev);
  return next;
}

export function deriveEvmAddressFromSecp256k1PrivateKey(privateKeyHex: string): string {
  const d = parsePrivateKeyScalar(privateKeyHex);
  const pub = pointMul(d, [GX, GY]);
  if (pub === null) {
    throw new ForgeError('InvalidInput', 'Derived secp256k1 public key is point at infinity');
  }
  return pointToEvmAddress(pub);
}

// Deterministic RFC 6979 (HMAC-SHA256) low-s secp256k1 signing returning 0x + r(32) + s(32) + v(1) with v in {27, 28}.
export function signEvmDigestSecp256k1(digestHex: string, privateKeyHex: string): string {
  if (typeof digestHex !== 'string' || !DIGEST_RE.test(digestHex)) {
    throw new ForgeError('InvalidSignature', 'Digest must be 0x-prefixed 32-byte hex');
  }
  const d = parsePrivateKeyScalar(privateKeyHex);
  const pub = pointMul(d, [GX, GY]);
  if (pub === null) {
    throw new ForgeError('InvalidInput', 'Derived secp256k1 public key is point at infinity');
  }
  const expectedAddr = pointToEvmAddress(pub);

  const z = BigInt(digestHex);
  const zReduced = mod(z, N);
  const bx = bigintToBytes32(d);
  const bh = bigintToBytes32(zReduced);
  let vBuf: Uint8Array = new Uint8Array(32).fill(0x01);
  let kBuf: Uint8Array = new Uint8Array(32).fill(0x00);
  const zeroByte = new Uint8Array([0x00]);
  const oneByte = new Uint8Array([0x01]);

  try {
    kBuf = replaceZeroized(kBuf, hmacSha256(kBuf, [vBuf, zeroByte, bx, bh]));
    vBuf = replaceZeroized(vBuf, hmacSha256(kBuf, [vBuf]));
    kBuf = replaceZeroized(kBuf, hmacSha256(kBuf, [vBuf, oneByte, bx, bh]));
    vBuf = replaceZeroized(vBuf, hmacSha256(kBuf, [vBuf]));

    for (let attempt = 0; attempt < RFC6979_MAX_ATTEMPTS; attempt++) {
      vBuf = replaceZeroized(vBuf, hmacSha256(kBuf, [vBuf]));
      const k = bytes32ToBigint(vBuf);
      if (k >= 1n && k < N) {
        const R = pointMul(k, [GX, GY]);
        if (R !== null && R[0] > 0n && R[0] < N) {
          const r = R[0];
          const sRaw = mod(modInv(k, N) * mod(zReduced + mod(r * d, N), N), N);
          if (sRaw !== 0n) {
            let recId = Number(R[1] & 1n);
            let s = sRaw;
            if (s > SECP256K1_HALF_N) {
              s = N - s;
              recId ^= 1;
            }
            const v = 27 + recId;
            const sig =
              `0x${r.toString(16).padStart(64, '0')}` +
              `${s.toString(16).padStart(64, '0')}` +
              `${v.toString(16).padStart(2, '0')}`;
            if (recoverEvmSignerAddress(digestHex, sig) !== expectedAddr) {
              throw new ForgeError('InvalidSignature', 'Self-verification of secp256k1 signature failed');
            }
            return sig;
          }
        }
      }
      kBuf = replaceZeroized(kBuf, hmacSha256(kBuf, [vBuf, zeroByte]));
      vBuf = replaceZeroized(vBuf, hmacSha256(kBuf, [vBuf]));
    }
    throw new ForgeError('InvalidSignature', 'Failed to derive valid RFC 6979 secp256k1 nonce');
  } finally {
    secureZero(bx);
    secureZero(bh);
    secureZero(vBuf);
    secureZero(kBuf);
  }
}

// Recovers the lowercase 0x-prefixed 20-byte Ethereum address from a canonical low-s 65-byte ECDSA signature.
export function recoverEvmSignerAddress(digestHex: string, signatureHex: string): string {
  if (typeof digestHex !== 'string' || !DIGEST_RE.test(digestHex)) {
    throw new ForgeError('InvalidSignature', 'Digest must be 0x-prefixed 32-byte hex');
  }
  if (typeof signatureHex !== 'string' || !SIG_RE.test(signatureHex)) {
    throw new ForgeError('InvalidSignature', 'EVM signature must be 0x-prefixed 65-byte hex');
  }
  const r = BigInt(`0x${signatureHex.slice(2, 66)}`);
  const s = BigInt(`0x${signatureHex.slice(66, 130)}`);
  const v = Number.parseInt(signatureHex.slice(130, 132), 16);
  if (r === 0n || r >= N || s === 0n || s > SECP256K1_HALF_N || (v !== 27 && v !== 28)) {
    throw new ForgeError('InvalidSignature', 'Non-canonical secp256k1 signature');
  }
  const recId = v - 27;
  const x = r;
  if (x >= P) throw new ForgeError('InvalidSignature', 'Signature r exceeds field prime');

  const ySq = mod(modPow(x, 3n, P) + 7n, P);
  let y = modPow(ySq, SQRT_EXP, P);
  if (mod(y * y, P) !== ySq) {
    throw new ForgeError('InvalidSignature', 'Signature r is not a valid secp256k1 x-coordinate');
  }
  if ((y & 1n) !== BigInt(recId)) y = P - y;
  const R: Point = [x, y];

  const z = BigInt(digestHex);
  const rInv = modInv(r, N);
  const u1 = mod(N - mod(z * rInv, N), N);
  const u2 = mod(s * rInv, N);

  const pub = pointAdd(pointMul(u1, [GX, GY]), pointMul(u2, R));
  if (pub === null) throw new ForgeError('InvalidSignature', 'Recovered secp256k1 point at infinity');

  return pointToEvmAddress(pub);
}
