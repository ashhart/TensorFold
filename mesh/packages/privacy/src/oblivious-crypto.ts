import {
  createCipheriv, createDecipheriv, createPublicKey, hkdfSync, randomFillSync,
} from 'node:crypto';
import {
  X25519_KEY_BYTES, X25519Error, computeX25519SharedSecret, generateRawX25519KeyPair,
  importRawX25519PrivateKey, isLowOrderX25519PublicKey, zeroize,
} from '@tensorfold/core';
import type { BoundedNonceCache } from './nonce-cache.js';

export const OBLIVIOUS_RELAY_VERSION = 2;
export const OBLIVIOUS_HEADER_BYTES = 58;
export const OBLIVIOUS_HOP1_DOMAIN = 'tensorfold-oblivious-hop1/v1';
export const OBLIVIOUS_HOP2_DOMAIN = 'tensorfold-oblivious-hop2/v1';
export const OBLIVIOUS_REPLY_DOMAIN = 'tensorfold-oblivious-reply/v1';
export const DEFAULT_MAX_ENVELOPE_AGE_MS = 60_000;
export const DEFAULT_MAX_FUTURE_SKEW_MS = 5_000;
export const MAX_ENVELOPE_BYTES = 16 * 1024 * 1024;
export const MAX_TARGET_URL_BYTES = 2048;

const TAG_LEN = 16;
const SALT_LEN = 16;
const MAX_SAFE_U64 = BigInt(Number.MAX_SAFE_INTEGER);
const TEXT_ENCODER = new TextEncoder();

export type ObliviousRelayErrorCode =
  | 'InvalidConfig' | 'EnvelopeTooLarge' | 'EnvelopeExpired' | 'MalformedEnvelope'
  | 'InvalidKeyLength' | 'InvalidTarget' | 'BlockedTarget' | 'WrongHopLayer'
  | 'IdentityElement' | 'AuthenticationFailed' | 'ReplayDetected' | 'InvalidSequence';

export class ObliviousRelayError extends Error {
  readonly code: ObliviousRelayErrorCode;
  constructor(code: ObliviousRelayErrorCode, message?: string, options?: { cause?: unknown }) {
    super(message ?? `Oblivious relay error: ${code}`, options);
    this.name = 'ObliviousRelayError';
    this.code = code;
  }
}

export interface SealHopLayerOptions {
  readonly createdAtMs?: number;
  readonly nowMs?: number;
}

export interface OpenHopLayerOptions {
  readonly nonceCache?: BoundedNonceCache;
  readonly now?: number;
  readonly nowMs?: number;
  readonly maxEnvelopeAgeMs?: number;
  readonly maxFutureSkewMs?: number;
}

export function assertKey32(key: Uint8Array, label: string): void {
  if (!(key instanceof Uint8Array) || key.byteLength !== X25519_KEY_BYTES) {
    throw new ObliviousRelayError('InvalidKeyLength', `${label} must be 32 bytes`);
  }
  let acc = 0;
  for (let i = 0; i < X25519_KEY_BYTES; i++) acc |= key[i]!;
  if (acc === 0) throw new ObliviousRelayError('IdentityElement', `${label} must not be all-zero`);
}

function x25519Shared(priv: Uint8Array, peerPub: Uint8Array): Uint8Array {
  assertKey32(priv, 'privateKey');
  assertKey32(peerPub, 'peerPublicKey');
  if (isLowOrderX25519PublicKey(peerPub)) {
    throw new ObliviousRelayError('IdentityElement', 'Low-order X25519 public key rejected');
  }
  try {
    return computeX25519SharedSecret(priv, peerPub);
  } catch (err) {
    if (err instanceof X25519Error && err.code === 'InvalidKeyLength') {
      throw new ObliviousRelayError('InvalidKeyLength', err.message);
    }
    throw new ObliviousRelayError('IdentityElement', 'Invalid X25519 key material');
  }
}

function deriveOwnPublicKey(priv: Uint8Array): Uint8Array {
  assertKey32(priv, 'privateKey');
  try {
    const privObj = importRawX25519PrivateKey(priv);
    const spki = createPublicKey(privObj).export({ format: 'der', type: 'spki' });
    return new Uint8Array(spki.subarray(spki.length - X25519_KEY_BYTES));
  } catch {
    throw new ObliviousRelayError('IdentityElement', 'Invalid X25519 private key');
  }
}

function deriveHopAeadMaterial(
  shared: Uint8Array, epk: Uint8Array, recipientPub: Uint8Array, salt: Uint8Array, domain: string,
): { key: Uint8Array; iv: Uint8Array } {
  const kdfSalt = new Uint8Array(X25519_KEY_BYTES * 2 + SALT_LEN);
  kdfSalt.set(epk, 0);
  kdfSalt.set(recipientPub, X25519_KEY_BYTES);
  kdfSalt.set(salt, X25519_KEY_BYTES * 2);
  let okm: Uint8Array | undefined;
  try {
    okm = new Uint8Array(hkdfSync('sha256', shared, kdfSalt, TEXT_ENCODER.encode(domain), 44));
    return { key: okm.slice(0, 32), iv: okm.slice(32, 44) };
  } finally {
    zeroize(kdfSalt);
    if (okm) zeroize(okm);
  }
}

function buildHopAad(domain: string, header: Uint8Array, recipientPub: Uint8Array): Uint8Array {
  const domainBytes = TEXT_ENCODER.encode(domain);
  const aad = new Uint8Array(domainBytes.byteLength + header.byteLength + recipientPub.byteLength);
  aad.set(domainBytes, 0);
  aad.set(header, domainBytes.byteLength);
  aad.set(recipientPub, domainBytes.byteLength + header.byteLength);
  return aad;
}

export function validateOpenTiming(options: OpenHopLayerOptions): {
  now: number; maxEnvelopeAgeMs: number; maxFutureSkewMs: number;
} {
  const now = options.nowMs ?? options.now ?? Date.now();
  const maxEnvelopeAgeMs = options.maxEnvelopeAgeMs ?? DEFAULT_MAX_ENVELOPE_AGE_MS;
  const maxFutureSkewMs = options.maxFutureSkewMs ?? DEFAULT_MAX_FUTURE_SKEW_MS;
  if (typeof now !== 'number' || !Number.isFinite(now)) {
    throw new ObliviousRelayError('InvalidConfig', 'nowMs must be a finite number');
  }
  if (typeof maxEnvelopeAgeMs !== 'number' || !Number.isFinite(maxEnvelopeAgeMs) || maxEnvelopeAgeMs <= 0) {
    throw new ObliviousRelayError('InvalidConfig', 'maxEnvelopeAgeMs must be a positive finite number');
  }
  if (typeof maxFutureSkewMs !== 'number' || !Number.isFinite(maxFutureSkewMs) || maxFutureSkewMs < 0) {
    throw new ObliviousRelayError('InvalidConfig', 'maxFutureSkewMs must be a non-negative finite number');
  }
  if (options.nonceCache && maxEnvelopeAgeMs + maxFutureSkewMs >= options.nonceCache.ttlMs) {
    throw new ObliviousRelayError(
      'InvalidConfig',
      'nonceCache.ttlMs must exceed maxEnvelopeAgeMs + maxFutureSkewMs to prevent post-TTL replay',
    );
  }
  return { now, maxEnvelopeAgeMs, maxFutureSkewMs };
}

export function sealHopLayer(
  layer: 1 | 2, domain: string, recipientPub: Uint8Array, plaintext: Uint8Array,
  options: SealHopLayerOptions = {},
): Uint8Array {
  if (plaintext.byteLength + OBLIVIOUS_HEADER_BYTES + TAG_LEN > MAX_ENVELOPE_BYTES) {
    throw new ObliviousRelayError('EnvelopeTooLarge', 'Envelope exceeds MAX_ENVELOPE_BYTES');
  }
  const createdAtMs = options.createdAtMs ?? options.nowMs ?? Date.now();
  if (typeof createdAtMs !== 'number' || !Number.isSafeInteger(createdAtMs) || createdAtMs < 0) {
    throw new ObliviousRelayError('InvalidConfig', 'createdAtMs must be a non-negative safe integer');
  }
  const ephemeral = generateRawX25519KeyPair();
  const salt = randomFillSync(new Uint8Array(SALT_LEN));
  let shared: Uint8Array | undefined;
  let key: Uint8Array | undefined;
  let iv: Uint8Array | undefined;
  try {
    shared = x25519Shared(ephemeral.privateKey, recipientPub);
    const mat = deriveHopAeadMaterial(shared, ephemeral.publicKey, recipientPub, salt, domain);
    key = mat.key;
    iv = mat.iv;
    const header = new Uint8Array(OBLIVIOUS_HEADER_BYTES);
    header[0] = OBLIVIOUS_RELAY_VERSION;
    header[1] = layer;
    new DataView(header.buffer).setBigUint64(2, BigInt(createdAtMs), false);
    header.set(ephemeral.publicKey, 10);
    header.set(salt, 42);
    const cipher = createCipheriv('aes-256-gcm', key, iv, { authTagLength: TAG_LEN });
    cipher.setAAD(buildHopAad(domain, header, recipientPub));
    const c1 = cipher.update(plaintext);
    const c2 = cipher.final();
    const tag = cipher.getAuthTag();
    const out = new Uint8Array(OBLIVIOUS_HEADER_BYTES + c1.length + c2.length + TAG_LEN);
    out.set(header, 0);
    out.set(c1, OBLIVIOUS_HEADER_BYTES);
    out.set(c2, OBLIVIOUS_HEADER_BYTES + c1.length);
    out.set(tag, OBLIVIOUS_HEADER_BYTES + c1.length + c2.length);
    return out;
  } finally {
    ephemeral.zeroize();
    if (shared) zeroize(shared);
    if (key) zeroize(key);
    if (iv) zeroize(iv);
  }
}

export function openHopLayer(
  expectedLayer: 1 | 2, domain: string, hopPriv: Uint8Array, envelope: Uint8Array,
  options: OpenHopLayerOptions = {},
): { plaintext: Uint8Array; ephemeralPubKeyHex: string; replayKey: string; createdAtMs: number; expiresAtMs: number } {
  const { now, maxEnvelopeAgeMs, maxFutureSkewMs } = validateOpenTiming(options);
  if (!(envelope instanceof Uint8Array)) throw new ObliviousRelayError('MalformedEnvelope');
  if (envelope.byteLength > MAX_ENVELOPE_BYTES) throw new ObliviousRelayError('EnvelopeTooLarge');
  if (envelope.byteLength < OBLIVIOUS_HEADER_BYTES + TAG_LEN) throw new ObliviousRelayError('MalformedEnvelope');
  if (envelope[0] !== OBLIVIOUS_RELAY_VERSION) throw new ObliviousRelayError('MalformedEnvelope', 'Unsupported version');
  if (envelope[1] !== expectedLayer) throw new ObliviousRelayError('WrongHopLayer', `Expected hop ${expectedLayer}`);
  const createdAtBig = new DataView(envelope.buffer, envelope.byteOffset, envelope.byteLength).getBigUint64(2, false);
  if (createdAtBig > MAX_SAFE_U64) throw new ObliviousRelayError('EnvelopeExpired', 'Envelope timestamp out of range');
  const createdAtMs = Number(createdAtBig);
  if (now - createdAtMs > maxEnvelopeAgeMs) throw new ObliviousRelayError('EnvelopeExpired', 'Oblivious envelope expired');
  if (createdAtMs - now > maxFutureSkewMs) throw new ObliviousRelayError('EnvelopeExpired', 'Envelope timestamp in future');
  const epk = envelope.subarray(10, 42);
  const salt = envelope.subarray(42, OBLIVIOUS_HEADER_BYTES);
  const ephemeralPubKeyHex = Buffer.from(epk.buffer, epk.byteOffset, epk.byteLength).toString('hex');
  const replayKey = `${expectedLayer}:${ephemeralPubKeyHex}`;
  if (options.nonceCache?.has(replayKey, now)) throw new ObliviousRelayError('ReplayDetected');
  let shared: Uint8Array | undefined;
  let key: Uint8Array | undefined;
  let iv: Uint8Array | undefined;
  let p1: Buffer | undefined;
  let p2: Buffer | undefined;
  try {
    const ownPub = deriveOwnPublicKey(hopPriv);
    shared = x25519Shared(hopPriv, epk);
    const mat = deriveHopAeadMaterial(shared, epk, ownPub, salt, domain);
    key = mat.key;
    iv = mat.iv;
    const ctEnd = envelope.byteLength - TAG_LEN;
    const decipher = createDecipheriv('aes-256-gcm', key, iv, { authTagLength: TAG_LEN });
    decipher.setAAD(buildHopAad(domain, envelope.subarray(0, OBLIVIOUS_HEADER_BYTES), ownPub));
    decipher.setAuthTag(envelope.subarray(ctEnd));
    p1 = decipher.update(envelope.subarray(OBLIVIOUS_HEADER_BYTES, ctEnd));
    p2 = decipher.final();
    const plaintext = new Uint8Array(p1.length + p2.length);
    plaintext.set(p1, 0);
    plaintext.set(p2, p1.length);
    return { plaintext, ephemeralPubKeyHex, replayKey, createdAtMs, expiresAtMs: createdAtMs + maxEnvelopeAgeMs + 1 };
  } catch (err) {
    if (err instanceof ObliviousRelayError) throw err;
    throw new ObliviousRelayError('AuthenticationFailed', 'Envelope decryption or authentication failed');
  } finally {
    if (p1) zeroize(p1);
    if (p2) zeroize(p2);
    if (shared) zeroize(shared);
    if (key) zeroize(key);
    if (iv) zeroize(iv);
  }
}
