import { createCipheriv, createDecipheriv, hkdfSync } from 'node:crypto';
import { E2eV4Error } from './e2e-v4-key.js';
import { isLowerHex } from './witness.js';
import {
  X25519Error,
  computeX25519SharedSecret,
  generateRawX25519KeyPair,
} from './x25519.js';
import { zeroize } from './zero-log.js';

export * from './e2e-v4-key.js';
export { zeroize };

export const TENSORFOLD_E2E_V4_PREFIX = 'tensorfold-e2e/v4';
export const ANTSEED_E2E_V4_PREFIX = 'antseed-worker-e2e/v4';
export const E2E_V4_TAG_LENGTH = 16;
export const E2E_V4_NONCE_LENGTH = 12;
export const E2E_V4_SALT_LENGTH = 16;

const MAX_U64 = (1n << 64n) - 1n;

export interface E2eKeyPair {
  readonly publicKey: Uint8Array;
  readonly privateKey: Uint8Array;
  readonly publicKeyHex: string;
  zeroize(): void;
}

export interface SessionKeys {
  readonly reqKey: Uint8Array;
  readonly respKey: Uint8Array;
  zeroize(): void;
}

export interface SealedRequestResult {
  readonly sealed: Uint8Array;
  readonly keys: SessionKeys;
}

export interface OpenedRequestResult {
  readonly plaintext: Uint8Array;
  readonly keys: SessionKeys;
}

function checkPrefix(prefix: string): void {
  if (prefix.length === 0 || prefix.includes('|')) throw new E2eV4Error('InvalidPrefix');
}

function checkKey32(buf: Uint8Array): void {
  if (!(buf instanceof Uint8Array) || buf.byteLength !== 32) throw new E2eV4Error('InvalidKeyLength');
}

function toBigSeq(seq: number | bigint): bigint {
  const v = typeof seq === 'bigint' ? seq : Number.isSafeInteger(seq) ? BigInt(seq) : -1n;
  if (v < 0n || v > MAX_U64) throw new E2eV4Error('InvalidSequence');
  return v;
}

export function nonceFor(seq: number | bigint): Uint8Array {
  const v = toBigSeq(seq);
  const nonce = new Uint8Array(E2E_V4_NONCE_LENGTH);
  new DataView(nonce.buffer).setBigUint64(4, v, false);
  return nonce;
}

export function generateE2eKeyPair(): E2eKeyPair {
  return generateRawX25519KeyPair();
}

function x25519SharedSecret(priv: Uint8Array, peerPub: Uint8Array): Uint8Array {
  checkKey32(priv);
  checkKey32(peerPub);
  try {
    return computeX25519SharedSecret(priv, peerPub);
  } catch (err) {
    if (err instanceof X25519Error && err.code === 'InvalidKeyLength') {
      throw new E2eV4Error('InvalidKeyLength');
    }
    throw new E2eV4Error('IdentityElement');
  }
}

export function deriveSessionKeys(
  priv: Uint8Array, peerPub: Uint8Array, buyerEpk: Uint8Array, enginePub: Uint8Array,
  model: string, witnessHex: string, protocolPrefix = TENSORFOLD_E2E_V4_PREFIX,
): SessionKeys {
  checkPrefix(protocolPrefix);
  if (model.length === 0 || model.includes('|')) throw new E2eV4Error('InvalidModel');
  if (!isLowerHex(witnessHex, 64)) throw new E2eV4Error('InvalidWitnessHex');
  checkKey32(buyerEpk);
  checkKey32(enginePub);
  const shared = x25519SharedSecret(priv, peerPub);
  const salt = new Uint8Array(64);
  salt.set(buyerEpk, 0);
  salt.set(enginePub, 32);
  const info = Buffer.from(`${protocolPrefix}|${model}|${witnessHex}`, 'utf8');
  let okm: Uint8Array | undefined;
  try {
    okm = new Uint8Array(hkdfSync('sha256', shared, salt, info, 64));
    const reqKey = okm.slice(0, 32);
    const respKey = okm.slice(32, 64);
    return { reqKey, respKey, zeroize() { zeroize(reqKey); zeroize(respKey); } };
  } finally {
    zeroize(shared);
    if (okm) zeroize(okm);
  }
}

export function deriveResponseSessionKey(
  respKey: Uint8Array,
  respSalt: Uint8Array,
  protocolPrefix = TENSORFOLD_E2E_V4_PREFIX,
): Uint8Array {
  checkPrefix(protocolPrefix);
  checkKey32(respKey);
  if (!(respSalt instanceof Uint8Array) || respSalt.byteLength !== E2E_V4_SALT_LENGTH) {
    throw new E2eV4Error('InvalidFieldLength');
  }
  const info = Buffer.from(`${protocolPrefix}|resp-key`, 'utf8');
  return new Uint8Array(hkdfSync('sha256', respKey, respSalt, info, 32));
}

function sealAead(key: Uint8Array, seq: number | bigint, aad: Uint8Array, plaintext: Uint8Array): Uint8Array {
  checkKey32(key);
  const cipher = createCipheriv('aes-256-gcm', key, nonceFor(seq), { authTagLength: E2E_V4_TAG_LENGTH });
  cipher.setAAD(aad);
  const c1 = cipher.update(plaintext);
  const c2 = cipher.final();
  const tag = cipher.getAuthTag();
  const out = new Uint8Array(c1.length + c2.length + tag.length);
  out.set(c1, 0);
  out.set(c2, c1.length);
  out.set(tag, c1.length + c2.length);
  return out;
}

function openAead(key: Uint8Array, seq: number | bigint, aad: Uint8Array, sealed: Uint8Array): Uint8Array {
  checkKey32(key);
  if (sealed.byteLength < E2E_V4_TAG_LENGTH) throw new E2eV4Error('CiphertextTooShort');
  const ctLen = sealed.byteLength - E2E_V4_TAG_LENGTH;
  const decipher = createDecipheriv('aes-256-gcm', key, nonceFor(seq), { authTagLength: E2E_V4_TAG_LENGTH });
  decipher.setAAD(aad);
  decipher.setAuthTag(sealed.subarray(ctLen));
  try {
    const p1 = decipher.update(sealed.subarray(0, ctLen));
    const p2 = decipher.final();
    const out = new Uint8Array(p1.length + p2.length);
    out.set(p1, 0);
    out.set(p2, p1.length);
    return out;
  } catch {
    throw new E2eV4Error('AuthenticationFailed');
  }
}

export function sealRequest(
  buyerPriv: Uint8Array, buyerEpk: Uint8Array, enginePub: Uint8Array,
  reqRoute: string, model: string, witnessHex: string, plaintext: Uint8Array,
  protocolPrefix = TENSORFOLD_E2E_V4_PREFIX,
): SealedRequestResult {
  if (reqRoute.length === 0 || reqRoute.includes('|')) throw new E2eV4Error('InvalidRoute');
  const keys = deriveSessionKeys(buyerPriv, enginePub, buyerEpk, enginePub, model, witnessHex, protocolPrefix);
  try {
    const aad = Buffer.from(`${protocolPrefix}|req|${reqRoute}|${model}|${witnessHex}`, 'utf8');
    return { sealed: sealAead(keys.reqKey, 0n, aad, plaintext), keys };
  } catch (err) {
    keys.zeroize();
    throw err;
  }
}

export function openRequest(
  enginePriv: Uint8Array, enginePub: Uint8Array, buyerEpk: Uint8Array,
  reqRoute: string, model: string, witnessHex: string, sealed: Uint8Array,
  protocolPrefix = TENSORFOLD_E2E_V4_PREFIX,
): OpenedRequestResult {
  if (reqRoute.length === 0 || reqRoute.includes('|')) throw new E2eV4Error('InvalidRoute');
  const keys = deriveSessionKeys(enginePriv, buyerEpk, buyerEpk, enginePub, model, witnessHex, protocolPrefix);
  try {
    const aad = Buffer.from(`${protocolPrefix}|req|${reqRoute}|${model}|${witnessHex}`, 'utf8');
    return { plaintext: openAead(keys.reqKey, 0n, aad, sealed), keys };
  } catch (err) {
    keys.zeroize();
    throw err;
  }
}

function respAad(prefix: string, status: number, seq: number | bigint, end: boolean): Uint8Array {
  checkPrefix(prefix);
  if (!Number.isInteger(status) || status < 100 || status > 599) throw new E2eV4Error('InvalidStatus');
  return Buffer.from(`${prefix}|resp|${status}|${toBigSeq(seq).toString()}${end ? '|end' : ''}`, 'utf8');
}

export function sealResponse(
  respSessionKey: Uint8Array, status: number, seq: number | bigint, end: boolean,
  plaintext: Uint8Array, protocolPrefix = TENSORFOLD_E2E_V4_PREFIX,
): Uint8Array {
  return sealAead(respSessionKey, seq, respAad(protocolPrefix, status, seq, end), plaintext);
}

export function openResponse(
  respSessionKey: Uint8Array, status: number, seq: number | bigint, end: boolean,
  sealed: Uint8Array, protocolPrefix = TENSORFOLD_E2E_V4_PREFIX,
): Uint8Array {
  return openAead(respSessionKey, seq, respAad(protocolPrefix, status, seq, end), sealed);
}
