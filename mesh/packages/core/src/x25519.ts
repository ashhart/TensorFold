import {
  createPrivateKey,
  createPublicKey,
  diffieHellman,
  generateKeyPairSync,
  type KeyObject,
} from 'node:crypto';
import { zeroize } from './zero-log.js';

export const X25519_KEY_BYTES = 32;

const X25519_SPKI_PREFIX = Buffer.from('302a300506032b656e032100', 'hex');
const X25519_PKCS8_PREFIX = Buffer.from('302e020100300506032b656e04220420', 'hex');

export const X25519_LOW_ORDER_POINTS: ReadonlySet<string> = new Set([
  '0000000000000000000000000000000000000000000000000000000000000000',
  '0100000000000000000000000000000000000000000000000000000000000000',
  'e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800',
  '5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157',
  'ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f',
  'edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f',
  'eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f',
  'cdeb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b880',
  '4c9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f11d7',
  'd9ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
  'daffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
  'dbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
]);

export type X25519ErrorCode = 'InvalidKeyLength' | 'LowOrderPoint' | 'IdentityElement';

export class X25519Error extends Error {
  readonly code: X25519ErrorCode;
  constructor(code: X25519ErrorCode, message?: string) {
    super(message ?? `X25519 error: ${code}`);
    this.name = 'X25519Error';
    this.code = code;
  }
}

export interface RawX25519KeyPair {
  readonly publicKey: Uint8Array;
  readonly privateKey: Uint8Array;
  readonly publicKeyHex: string;
  zeroize(): void;
}

function assertKey32(key: Uint8Array): void {
  if (!(key instanceof Uint8Array) || key.byteLength !== X25519_KEY_BYTES) {
    throw new X25519Error('InvalidKeyLength', 'X25519 key must be exactly 32 bytes');
  }
}

export function isLowOrderX25519PublicKey(pub: Uint8Array): boolean {
  if (!(pub instanceof Uint8Array) || pub.byteLength !== X25519_KEY_BYTES) return false;
  const rawHex = Buffer.from(pub.buffer, pub.byteOffset, pub.byteLength).toString('hex');
  if (X25519_LOW_ORDER_POINTS.has(rawHex)) return true;
  if ((pub[31]! & 0x80) !== 0) {
    const masked = pub.slice();
    masked[31] = masked[31]! & 0x7f;
    return X25519_LOW_ORDER_POINTS.has(Buffer.from(masked).toString('hex'));
  }
  return false;
}

export function generateRawX25519KeyPair(): RawX25519KeyPair {
  const { publicKey, privateKey } = generateKeyPairSync('x25519');
  const spki = publicKey.export({ format: 'der', type: 'spki' });
  const pkcs8 = privateKey.export({ format: 'der', type: 'pkcs8' });
  try {
    const pub = new Uint8Array(spki.subarray(spki.length - X25519_KEY_BYTES));
    const priv = new Uint8Array(pkcs8.subarray(pkcs8.length - X25519_KEY_BYTES));
    return {
      publicKey: pub,
      privateKey: priv,
      publicKeyHex: Buffer.from(pub).toString('hex'),
      zeroize() { zeroize(priv); },
    };
  } finally {
    zeroize(pkcs8);
  }
}

export function importRawX25519PublicKey(raw: Uint8Array): KeyObject {
  assertKey32(raw);
  if (isLowOrderX25519PublicKey(raw)) {
    throw new X25519Error('LowOrderPoint', 'Low-order X25519 public key rejected');
  }
  const spki = Buffer.allocUnsafe(X25519_SPKI_PREFIX.length + X25519_KEY_BYTES);
  spki.set(X25519_SPKI_PREFIX, 0);
  spki.set(raw, X25519_SPKI_PREFIX.length);
  return createPublicKey({ key: spki, format: 'der', type: 'spki' });
}

export function importRawX25519PrivateKey(raw: Uint8Array): KeyObject {
  assertKey32(raw);
  const pkcs8 = new Uint8Array(X25519_PKCS8_PREFIX.length + X25519_KEY_BYTES);
  pkcs8.set(X25519_PKCS8_PREFIX, 0);
  pkcs8.set(raw, X25519_PKCS8_PREFIX.length);
  try {
    return createPrivateKey({
      key: Buffer.from(pkcs8.buffer, pkcs8.byteOffset, pkcs8.byteLength),
      format: 'der',
      type: 'pkcs8',
    });
  } finally {
    zeroize(pkcs8);
  }
}

export function computeX25519SharedSecret(priv: Uint8Array, pub: Uint8Array): Uint8Array {
  assertKey32(priv);
  assertKey32(pub);
  if (isLowOrderX25519PublicKey(pub)) {
    throw new X25519Error('LowOrderPoint', 'Low-order X25519 public key rejected');
  }
  const privateKey = importRawX25519PrivateKey(priv);
  const publicKey = importRawX25519PublicKey(pub);
  let sharedBuf: Buffer | undefined;
  try {
    sharedBuf = diffieHellman({ privateKey, publicKey });
    let acc = 0;
    for (let i = 0; i < sharedBuf.length; i++) acc |= sharedBuf[i]!;
    if (sharedBuf.byteLength !== X25519_KEY_BYTES || acc === 0) {
      throw new X25519Error('IdentityElement', 'X25519 shared secret is all zeros');
    }
    const out = new Uint8Array(X25519_KEY_BYTES);
    out.set(sharedBuf);
    return out;
  } catch (err) {
    if (err instanceof X25519Error) throw err;
    throw new X25519Error('IdentityElement', 'X25519 key agreement failed');
  } finally {
    if (sharedBuf !== undefined) zeroize(sharedBuf);
  }
}
