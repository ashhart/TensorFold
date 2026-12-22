import { createHash, timingSafeEqual } from 'node:crypto';
import { isLowerHex } from '@tensorfold/core';
import { FORGE_CHECKPOINT_DOMAIN } from './aggregator.js';
import type { ForgeRoundCheckpoint } from './coordinator.js';
import { ForgeTransportError } from './http-transport-io.js';
import {
  FORGE_CHECKPOINT_HEADER_BYTES,
  FORGE_MAX_CHECKPOINT_PARAMS,
  ForgeError,
  secureZero,
} from './types.js';

const CHECKPOINT_FRAME_HEADER_BYTES = FORGE_CHECKPOINT_HEADER_BYTES;
const CHECKPOINT_FRAME_MAGIC = [0x54, 0x46, 0x43, 0x50] as const; // "TFCP"
const MAX_CHECKPOINT_PARAMS = FORGE_MAX_CHECKPOINT_PARAMS;

export function encodeRoundCheckpointFrame(ckpt: ForgeRoundCheckpoint): Uint8Array {
  if (!ckpt || typeof ckpt !== 'object') {
    throw new ForgeError('InvalidInput', 'Invalid round checkpoint');
  }
  if (typeof ckpt.jobHash !== 'string' || !isLowerHex(ckpt.jobHash, 64)) {
    throw new ForgeError('InvalidInput', 'Invalid checkpoint jobHash');
  }
  if (
    typeof ckpt.roundIndex !== 'number' ||
    !Number.isSafeInteger(ckpt.roundIndex) ||
    ckpt.roundIndex < 0 ||
    ckpt.roundIndex > 0xffffffff
  ) {
    throw new ForgeError('InvalidInput', 'Invalid checkpoint roundIndex');
  }
  if (!(ckpt.weights instanceof Float32Array) || ckpt.weights.length === 0 || ckpt.totalParams !== ckpt.weights.length) {
    throw new ForgeError('InvalidInput', 'Invalid checkpoint weights or totalParams');
  }
  if (ckpt.totalParams > MAX_CHECKPOINT_PARAMS) {
    throw new ForgeTransportError('PayloadTooLarge', 'Round checkpoint exceeds relay-safe binary cap', 413);
  }
  if (typeof ckpt.checkpointSha256 !== 'string' || !isLowerHex(ckpt.checkpointSha256, 64)) {
    throw new ForgeError('InvalidInput', 'Invalid checkpointSha256');
  }
  const shaBytes = Buffer.from(ckpt.checkpointSha256, 'hex');
  const out = new Uint8Array(CHECKPOINT_FRAME_HEADER_BYTES + ckpt.totalParams * 4);
  try {
    out[0] = CHECKPOINT_FRAME_MAGIC[0];
    out[1] = CHECKPOINT_FRAME_MAGIC[1];
    out[2] = CHECKPOINT_FRAME_MAGIC[2];
    out[3] = CHECKPOINT_FRAME_MAGIC[3];
    const view = new DataView(out.buffer);
    view.setUint32(4, ckpt.roundIndex, false);
    view.setUint32(8, ckpt.totalParams, false);
    for (let i = 0; i < ckpt.totalParams; i++) {
      const v = ckpt.weights[i]!;
      if (!Number.isFinite(v)) {
        throw new ForgeError('NonFiniteNumber', 'Round checkpoint contains non-finite weight');
      }
      view.setFloat32(CHECKPOINT_FRAME_HEADER_BYTES + i * 4, v, true);
    }
    const computedDigest = createHash('sha256')
      .update(FORGE_CHECKPOINT_DOMAIN, 'utf8')
      .update(out.subarray(4, 8))
      .update(out.subarray(CHECKPOINT_FRAME_HEADER_BYTES))
      .digest();
    if (!timingSafeEqual(computedDigest, shaBytes)) {
      throw new ForgeError('ChecksumMismatch', 'Round checkpoint SHA-256 mismatch');
    }
    out.set(shaBytes, 12);
    return out;
  } catch (err) {
    secureZero(out);
    throw err;
  }
}

export function decodeRoundCheckpointFrame(jobHash: string, raw: Uint8Array): ForgeRoundCheckpoint {
  if (typeof jobHash !== 'string' || !isLowerHex(jobHash, 64)) {
    throw new ForgeTransportError('InvalidConfig', 'Invalid jobHash');
  }
  if (
    !(raw instanceof Uint8Array) ||
    raw.byteLength < CHECKPOINT_FRAME_HEADER_BYTES ||
    raw.byteLength > CHECKPOINT_FRAME_HEADER_BYTES + MAX_CHECKPOINT_PARAMS * 4
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid round checkpoint frame length');
  }
  if (
    raw[0] !== CHECKPOINT_FRAME_MAGIC[0] ||
    raw[1] !== CHECKPOINT_FRAME_MAGIC[1] ||
    raw[2] !== CHECKPOINT_FRAME_MAGIC[2] ||
    raw[3] !== CHECKPOINT_FRAME_MAGIC[3]
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid round checkpoint frame magic');
  }
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const roundIndex = view.getUint32(4, false);
  const totalParams = view.getUint32(8, false);
  if (
    totalParams === 0 ||
    totalParams > MAX_CHECKPOINT_PARAMS ||
    raw.byteLength !== CHECKPOINT_FRAME_HEADER_BYTES + totalParams * 4
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Malformed round checkpoint parameter count');
  }
  const headerSha = raw.subarray(12, CHECKPOINT_FRAME_HEADER_BYTES);
  const computedDigest = createHash('sha256')
    .update(FORGE_CHECKPOINT_DOMAIN, 'utf8')
    .update(raw.subarray(4, 8))
    .update(raw.subarray(CHECKPOINT_FRAME_HEADER_BYTES))
    .digest();
  if (!timingSafeEqual(computedDigest, headerSha)) {
    throw new ForgeTransportError('InvalidResponse', 'Round checkpoint SHA-256 verification failed');
  }
  const weights = new Float32Array(totalParams);
  for (let i = 0; i < totalParams; i++) {
    const v = view.getFloat32(CHECKPOINT_FRAME_HEADER_BYTES + i * 4, true);
    if (!Number.isFinite(v)) {
      secureZero(weights);
      throw new ForgeTransportError('InvalidResponse', 'Non-finite weight in round checkpoint frame');
    }
    weights[i] = v;
  }
  return {
    jobHash,
    roundIndex,
    checkpointSha256: computedDigest.toString('hex'),
    totalParams,
    weights,
  };
}
