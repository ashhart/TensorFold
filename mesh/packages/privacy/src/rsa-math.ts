import { createHash, randomFillSync } from 'node:crypto';
import { zeroize } from '@tensorfold/core';

export function gcd(a: bigint, b: bigint): bigint {
  let x = a < 0n ? -a : a;
  let y = b < 0n ? -b : b;
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

export function modPow(base: bigint, exp: bigint, mod: bigint): bigint {
  if (mod <= 1n) throw new RangeError('Modulus must be > 1');
  if (exp < 0n) throw new RangeError('Exponent must be non-negative');
  let result = 1n;
  let b = ((base % mod) + mod) % mod;
  let e = exp;
  while (e > 0n) {
    if ((e & 1n) === 1n) result = (result * b) % mod;
    e >>= 1n;
    if (e > 0n) b = (b * b) % mod;
  }
  return result;
}

export function modInverse(a: bigint, mod: bigint): bigint {
  if (mod <= 1n) throw new RangeError('Modulus must be > 1');
  let oldR = ((a % mod) + mod) % mod;
  let r = mod;
  let oldS = 1n;
  let s = 0n;
  while (r !== 0n) {
    const q = oldR / r;
    [oldR, r] = [r, oldR - q * r];
    [oldS, s] = [s, oldS - q * s];
  }
  if (oldR !== 1n) throw new RangeError('Value is not invertible modulo mod');
  return ((oldS % mod) + mod) % mod;
}

export function bitLength(n: bigint): number {
  if (n < 0n) throw new RangeError('Value must be non-negative');
  return n === 0n ? 0 : n.toString(2).length;
}

export function bytesToBigInt(bytes: Uint8Array): bigint {
  if (bytes.byteLength === 0) return 0n;
  return BigInt(`0x${Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('hex')}`);
}

export function bigIntToFixedBytes(value: bigint, length: number): Uint8Array {
  if (value < 0n) throw new RangeError('Value must be non-negative');
  const hex = value.toString(16);
  const maxHex = length * 2;
  if (hex.length > maxHex) throw new RangeError('BigInt exceeds fixed byte length');
  const padded = hex.padStart(maxHex, '0');
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = Number.parseInt(padded.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function mgf1Sha256(seed: Uint8Array, maskLen: number): Uint8Array {
  const out = new Uint8Array(maskLen);
  const counterBuf = new Uint8Array(4);
  const view = new DataView(counterBuf.buffer);
  let offset = 0;
  let counter = 0;
  while (offset < maskLen) {
    view.setUint32(0, counter, false);
    const block = createHash('sha256').update(seed).update(counterBuf).digest();
    try {
      const take = Math.min(block.length, maskLen - offset);
      out.set(block.subarray(0, take), offset);
      offset += take;
      counter++;
    } finally {
      zeroize(block);
    }
  }
  return out;
}

export function randomCoprimeBelow(n: bigint): bigint {
  const bits = bitLength(n);
  const byteLen = Math.ceil(bits / 8);
  const unusedTopBits = byteLen * 8 - bits;
  const topMask = unusedTopBits === 0 ? 0xff : (0xff >>> unusedTopBits);
  const raw = new Uint8Array(byteLen);
  try {
    for (let attempt = 0; attempt < 512; attempt++) {
      randomFillSync(raw);
      raw[0] = raw[0]! & topMask;
      const candidate = bytesToBigInt(raw);
      if (candidate > 1n && candidate < n - 1n && gcd(candidate, n) === 1n) {
        return candidate;
      }
    }
  } finally {
    zeroize(raw);
  }
  throw new Error('Failed to sample coprime blinding factor');
}
