import { randomFillSync } from 'node:crypto';
import type { LookupFunction } from 'node:net';
import {
  generateRawX25519KeyPair, isBlockedHost, zeroize,
  type RawX25519KeyPair, type ResolvedAddress,
} from '@tensorfold/core';
import { BoundedNonceCache, NonceCacheError, type BoundedNonceCacheOptions } from './nonce-cache.js';
import {
  DEFAULT_MAX_ENVELOPE_AGE_MS, DEFAULT_MAX_FUTURE_SKEW_MS, MAX_ENVELOPE_BYTES, MAX_TARGET_URL_BYTES,
  OBLIVIOUS_HEADER_BYTES, OBLIVIOUS_HOP1_DOMAIN, OBLIVIOUS_HOP2_DOMAIN, OBLIVIOUS_RELAY_VERSION,
  OBLIVIOUS_REPLY_DOMAIN, ObliviousRelayError, assertKey32, openHopLayer, sealHopLayer,
  type ObliviousRelayErrorCode, type OpenHopLayerOptions, type SealHopLayerOptions,
} from './oblivious-crypto.js';
import { openRelayReply, sealRelayReply } from './oblivious-reply.js';
import {
  createPinnedRelayLookup, createPinnedRelayRequestOptions, parseTargetSyntax, validateRelayTarget,
  type PinnedRelayRequestOptions, type RelayTargetValidationOptions, type ValidatedRelayTarget,
} from './oblivious-target.js';

export { BoundedNonceCache, NonceCacheError, type BoundedNonceCacheOptions };
export { generateRawX25519KeyPair as generateRelayKeyPair, type RawX25519KeyPair as RelayKeyPair };
export {
  DEFAULT_MAX_ENVELOPE_AGE_MS, DEFAULT_MAX_FUTURE_SKEW_MS, MAX_ENVELOPE_BYTES, MAX_TARGET_URL_BYTES,
  OBLIVIOUS_HEADER_BYTES, OBLIVIOUS_HOP1_DOMAIN, OBLIVIOUS_HOP2_DOMAIN, OBLIVIOUS_RELAY_VERSION,
  OBLIVIOUS_REPLY_DOMAIN, ObliviousRelayError, openRelayReply, sealRelayReply,
  type ObliviousRelayErrorCode, type OpenHopLayerOptions, type SealHopLayerOptions,
};
export {
  createPinnedRelayLookup, createPinnedRelayRequestOptions, validateRelayTarget,
  type PinnedRelayRequestOptions, type RelayTargetValidationOptions, type ValidatedRelayTarget,
};

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8', { fatal: true });

export interface OpenRelayEnvelopeOptions extends RelayTargetValidationOptions {
  readonly nonceCache?: BoundedNonceCache;
  readonly now?: number;
  readonly nowMs?: number;
  readonly maxEnvelopeAgeMs?: number;
  readonly maxFutureSkewMs?: number;
}

export interface WrapTwoHopEnvelopeParams {
  readonly hop1Pub: Uint8Array;
  readonly hop2Pub: Uint8Array;
  readonly hop2Target: string;
  readonly workerTarget: string;
  readonly encryptedWorkerPayload: Uint8Array;
  readonly replyKey?: Uint8Array;
  readonly createdAtMs?: number;
  readonly nowMs?: number;
}

export interface WrappedTwoHopEnvelope {
  readonly envelope: Uint8Array;
  readonly replyKey: Uint8Array;
  zeroize(): void;
}

export interface Hop1OpenResult {
  readonly hop2Target: string;
  readonly resolvedAddresses: readonly ResolvedAddress[];
  readonly pinnedLookup: LookupFunction;
  readonly agent: false;
  readonly requestOptions: PinnedRelayRequestOptions;
  readonly innerEnvelope: Uint8Array;
  readonly ephemeralPubKeyHex: string;
  readonly createdAtMs: number;
}

export interface Hop2OpenResult {
  readonly workerTarget: string;
  readonly resolvedAddresses: readonly ResolvedAddress[];
  readonly pinnedLookup: LookupFunction;
  readonly agent: false;
  readonly requestOptions: PinnedRelayRequestOptions;
  readonly payload: Uint8Array;
  readonly replyKey: Uint8Array;
  readonly ephemeralPubKeyHex: string;
  readonly createdAtMs: number;
  zeroize(): void;
}

function decodeUtf8Target(bytes: Uint8Array): string {
  try {
    return TEXT_DECODER.decode(bytes);
  } catch {
    throw new ObliviousRelayError('MalformedEnvelope', 'Target URL is not valid UTF-8');
  }
}

function precheckTargetSync(target: string, options: OpenRelayEnvelopeOptions): void {
  const parsed = parseTargetSyntax(target, options.requireHttps ?? false);
  if (options.allowLocalTargets !== true && isBlockedHost(parsed.hostname)) {
    throw new ObliviousRelayError('BlockedTarget', `Target host is blocked: ${parsed.hostname}`);
  }
}

export function wrapTwoHopEnvelope(params: WrapTwoHopEnvelopeParams): WrappedTwoHopEnvelope {
  assertKey32(params.hop1Pub, 'hop1Pub');
  assertKey32(params.hop2Pub, 'hop2Pub');
  parseTargetSyntax(params.hop2Target);
  parseTargetSyntax(params.workerTarget);
  if (!(params.encryptedWorkerPayload instanceof Uint8Array)) {
    throw new ObliviousRelayError('MalformedEnvelope', 'encryptedWorkerPayload must be a Uint8Array');
  }
  const sealOpts: SealHopLayerOptions = { createdAtMs: params.createdAtMs ?? params.nowMs ?? Date.now() };
  const replyKey = params.replyKey ? new Uint8Array(params.replyKey) : randomFillSync(new Uint8Array(32));
  const workerTargetBytes = TEXT_ENCODER.encode(params.workerTarget);
  const hop2TargetBytes = TEXT_ENCODER.encode(params.hop2Target);
  let innerPlain: Uint8Array | undefined;
  let outerPlain: Uint8Array | undefined;
  try {
    assertKey32(replyKey, 'replyKey');
    innerPlain = new Uint8Array(4 + workerTargetBytes.byteLength + 32 + 4 + params.encryptedWorkerPayload.byteLength);
    const innerView = new DataView(innerPlain.buffer);
    let off = 0;
    innerView.setUint32(off, workerTargetBytes.byteLength, false); off += 4;
    innerPlain.set(workerTargetBytes, off); off += workerTargetBytes.byteLength;
    innerPlain.set(replyKey, off); off += 32;
    innerView.setUint32(off, params.encryptedWorkerPayload.byteLength, false); off += 4;
    innerPlain.set(params.encryptedWorkerPayload, off);
    const innerEnvelope = sealHopLayer(2, OBLIVIOUS_HOP2_DOMAIN, params.hop2Pub, innerPlain, sealOpts);
    outerPlain = new Uint8Array(4 + hop2TargetBytes.byteLength + 4 + innerEnvelope.byteLength);
    const outerView = new DataView(outerPlain.buffer);
    off = 0;
    outerView.setUint32(off, hop2TargetBytes.byteLength, false); off += 4;
    outerPlain.set(hop2TargetBytes, off); off += hop2TargetBytes.byteLength;
    outerView.setUint32(off, innerEnvelope.byteLength, false); off += 4;
    outerPlain.set(innerEnvelope, off);
    const envelope = sealHopLayer(1, OBLIVIOUS_HOP1_DOMAIN, params.hop1Pub, outerPlain, sealOpts);
    return { envelope, replyKey, zeroize() { zeroize(replyKey); } };
  } catch (err) {
    zeroize(replyKey);
    throw err;
  } finally {
    zeroize(workerTargetBytes);
    zeroize(hop2TargetBytes);
    if (innerPlain) zeroize(innerPlain);
    if (outerPlain) zeroize(outerPlain);
  }
}

export async function openHop1Envelope(
  hop1Priv: Uint8Array, envelope: Uint8Array, options: OpenRelayEnvelopeOptions = {},
): Promise<Hop1OpenResult> {
  const now = options.nowMs ?? options.now ?? Date.now();
  const { plaintext, ephemeralPubKeyHex, replayKey, createdAtMs, expiresAtMs } = openHopLayer(
    1, OBLIVIOUS_HOP1_DOMAIN, hop1Priv, envelope,
    { nonceCache: options.nonceCache, now, maxEnvelopeAgeMs: options.maxEnvelopeAgeMs, maxFutureSkewMs: options.maxFutureSkewMs },
  );
  let recorded = false;
  try {
    if (plaintext.byteLength < 8) throw new ObliviousRelayError('MalformedEnvelope');
    const view = new DataView(plaintext.buffer, plaintext.byteOffset, plaintext.byteLength);
    const targetLen = view.getUint32(0, false);
    if (targetLen === 0 || targetLen > MAX_TARGET_URL_BYTES || 4 + targetLen + 4 > plaintext.byteLength) {
      throw new ObliviousRelayError('MalformedEnvelope');
    }
    const hop2Target = decodeUtf8Target(plaintext.subarray(4, 4 + targetLen));
    const innerLen = view.getUint32(4 + targetLen, false);
    const innerStart = 8 + targetLen;
    if (innerStart + innerLen !== plaintext.byteLength) throw new ObliviousRelayError('MalformedEnvelope');
    precheckTargetSync(hop2Target, options);
    const innerEnvelope = plaintext.slice(innerStart, innerStart + innerLen);
    if (options.nonceCache) {
      if (!options.nonceCache.recordIfAbsent(replayKey, now, expiresAtMs)) {
        throw new ObliviousRelayError('ReplayDetected');
      }
      recorded = true;
    }
    const validated = await validateRelayTarget(hop2Target, options);
    return {
      hop2Target, resolvedAddresses: validated.resolvedAddresses, pinnedLookup: validated.pinnedLookup,
      agent: validated.agent, requestOptions: createPinnedRelayRequestOptions(validated),
      innerEnvelope, ephemeralPubKeyHex, createdAtMs,
    };
  } catch (err) {
    if (recorded) options.nonceCache?.delete(replayKey);
    throw err;
  } finally {
    zeroize(plaintext);
  }
}

export async function openHop2Envelope(
  hop2Priv: Uint8Array, innerEnvelope: Uint8Array, options: OpenRelayEnvelopeOptions = {},
): Promise<Hop2OpenResult> {
  const now = options.nowMs ?? options.now ?? Date.now();
  const { plaintext, ephemeralPubKeyHex, replayKey, createdAtMs, expiresAtMs } = openHopLayer(
    2, OBLIVIOUS_HOP2_DOMAIN, hop2Priv, innerEnvelope,
    { nonceCache: options.nonceCache, now, maxEnvelopeAgeMs: options.maxEnvelopeAgeMs, maxFutureSkewMs: options.maxFutureSkewMs },
  );
  let replyKey: Uint8Array | undefined;
  let recorded = false;
  try {
    if (plaintext.byteLength < 40) throw new ObliviousRelayError('MalformedEnvelope');
    const view = new DataView(plaintext.buffer, plaintext.byteOffset, plaintext.byteLength);
    const targetLen = view.getUint32(0, false);
    if (targetLen === 0 || targetLen > MAX_TARGET_URL_BYTES || 4 + targetLen + 36 > plaintext.byteLength) {
      throw new ObliviousRelayError('MalformedEnvelope');
    }
    const workerTarget = decodeUtf8Target(plaintext.subarray(4, 4 + targetLen));
    const replyKeyOffset = 4 + targetLen;
    replyKey = plaintext.slice(replyKeyOffset, replyKeyOffset + 32);
    assertKey32(replyKey, 'replyKey');
    const payloadLen = view.getUint32(replyKeyOffset + 32, false);
    const payloadStart = replyKeyOffset + 36;
    if (payloadStart + payloadLen !== plaintext.byteLength) throw new ObliviousRelayError('MalformedEnvelope');
    precheckTargetSync(workerTarget, options);
    const payload = plaintext.slice(payloadStart, payloadStart + payloadLen);
    if (options.nonceCache) {
      if (!options.nonceCache.recordIfAbsent(replayKey, now, expiresAtMs)) {
        throw new ObliviousRelayError('ReplayDetected');
      }
      recorded = true;
    }
    const validated = await validateRelayTarget(workerTarget, options);
    const finalReplyKey = replyKey;
    replyKey = undefined;
    return {
      workerTarget, resolvedAddresses: validated.resolvedAddresses, pinnedLookup: validated.pinnedLookup,
      agent: validated.agent, requestOptions: createPinnedRelayRequestOptions(validated),
      payload, replyKey: finalReplyKey, ephemeralPubKeyHex, createdAtMs,
      zeroize() { zeroize(finalReplyKey); },
    };
  } catch (err) {
    if (recorded) options.nonceCache?.delete(replayKey);
    if (replyKey) zeroize(replyKey);
    throw err;
  } finally {
    zeroize(plaintext);
  }
}
