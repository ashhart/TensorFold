import { createCipheriv, createDecipheriv, hkdfSync } from 'node:crypto';
import { nonceFor, zeroize } from '@tensorfold/core';
import {
  MAX_ENVELOPE_BYTES, OBLIVIOUS_REPLY_DOMAIN, ObliviousRelayError, assertKey32,
} from './oblivious-crypto.js';

const TAG_LEN = 16;
const MAX_U64 = (1n << 64n) - 1n;
const TEXT_ENCODER = new TextEncoder();

function replyAadAndNonce(seq: number | bigint, end: boolean): { aad: Uint8Array; nonce: Uint8Array } {
  const v = typeof seq === 'bigint' ? seq : Number.isSafeInteger(seq) ? BigInt(seq) : -1n;
  if (v < 0n || v > MAX_U64) throw new ObliviousRelayError('InvalidSequence');
  return {
    aad: TEXT_ENCODER.encode(`${OBLIVIOUS_REPLY_DOMAIN}|${v.toString()}|${end ? 'end' : 'more'}`),
    nonce: nonceFor(v),
  };
}

export function sealRelayReply(
  replyKey: Uint8Array, seq: number | bigint, plaintext: Uint8Array, end = false,
): Uint8Array {
  assertKey32(replyKey, 'replyKey');
  if (!(plaintext instanceof Uint8Array)) throw new ObliviousRelayError('MalformedEnvelope');
  if (plaintext.byteLength > MAX_ENVELOPE_BYTES) throw new ObliviousRelayError('EnvelopeTooLarge');
  const { aad, nonce } = replyAadAndNonce(seq, end);
  const derivedKey = new Uint8Array(
    hkdfSync('sha256', replyKey, new Uint8Array(0), TEXT_ENCODER.encode(OBLIVIOUS_REPLY_DOMAIN), 32),
  );
  try {
    const cipher = createCipheriv('aes-256-gcm', derivedKey, nonce, { authTagLength: TAG_LEN });
    cipher.setAAD(aad);
    const c1 = cipher.update(plaintext);
    const c2 = cipher.final();
    const tag = cipher.getAuthTag();
    const out = new Uint8Array(c1.length + c2.length + TAG_LEN);
    out.set(c1, 0);
    out.set(c2, c1.length);
    out.set(tag, c1.length + c2.length);
    return out;
  } finally {
    zeroize(derivedKey);
  }
}

export function openRelayReply(
  replyKey: Uint8Array, seq: number | bigint, sealed: Uint8Array, end = false,
): Uint8Array {
  assertKey32(replyKey, 'replyKey');
  if (!(sealed instanceof Uint8Array) || sealed.byteLength < TAG_LEN) throw new ObliviousRelayError('MalformedEnvelope');
  if (sealed.byteLength > MAX_ENVELOPE_BYTES + TAG_LEN) throw new ObliviousRelayError('EnvelopeTooLarge');
  const { aad, nonce } = replyAadAndNonce(seq, end);
  const derivedKey = new Uint8Array(
    hkdfSync('sha256', replyKey, new Uint8Array(0), TEXT_ENCODER.encode(OBLIVIOUS_REPLY_DOMAIN), 32),
  );
  let p1: Buffer | undefined;
  let p2: Buffer | undefined;
  try {
    const ctEnd = sealed.byteLength - TAG_LEN;
    const decipher = createDecipheriv('aes-256-gcm', derivedKey, nonce, { authTagLength: TAG_LEN });
    decipher.setAAD(aad);
    decipher.setAuthTag(sealed.subarray(ctEnd));
    p1 = decipher.update(sealed.subarray(0, ctEnd));
    p2 = decipher.final();
    const out = new Uint8Array(p1.length + p2.length);
    out.set(p1, 0);
    out.set(p2, p1.length);
    return out;
  } catch {
    throw new ObliviousRelayError('AuthenticationFailed', 'Reply authentication failed');
  } finally {
    if (p1) zeroize(p1);
    if (p2) zeroize(p2);
    zeroize(derivedKey);
  }
}
