import { createHash, timingSafeEqual } from 'node:crypto';
import { isLowerHex } from '@tensorfold/core';
import {
  FORGE_MAX_FRAME_BYTES,
  FORGE_MAX_HEADER_BYTES,
  ForgeError,
  canonicalJson,
  isForgeDtype,
  parseJsonStrict,
} from './types.js';
import {
  HEADER_KEYS,
  TENSOR_META_KEYS,
  TENSOR_NAME_RE,
  TF_FORGE_MAX_TENSORS,
  assertArtifactInt,
  assertArtifactObjectKeys,
  computeTensorByteLength,
  validateBaseHeaderFields,
  type ForgeArtifactHeader,
  type ForgeArtifactTensorMeta,
  type ForgeUnpackedTensor,
  type PackForgeArtifactInput,
  type UnpackedForgeArtifact,
} from './artifact-schema.js';

export {
  TF_FORGE_MAX_METRICS,
  TF_FORGE_MAX_TENSORS,
  type ForgeArtifactHeader,
  type ForgeArtifactTensorInput,
  type ForgeArtifactTensorMeta,
  type ForgeUnpackedTensor,
  type PackForgeArtifactInput,
  type UnpackedForgeArtifact,
} from './artifact-schema.js';

export const TF_FORGE_MAGIC = new Uint8Array([0x54, 0x46, 0x46, 0x47]); // "TFFG"
export const TF_FORGE_VERSION = 1 as const;
export const TF_FORGE_PREFIX_BYTES = 12;
export const TF_FORGE_TRAILER_BYTES = 32;

const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true });
const TENSOR_INPUT_KEYS = new Set(['name', 'dtype', 'shape', 'data']);

function sha256Bytes(data: Uint8Array): Uint8Array {
  return createHash('sha256').update(data).digest();
}

function sha256Hex(data: Uint8Array): string {
  return createHash('sha256').update(data).digest('hex');
}

export function packForgeArtifact(input: PackForgeArtifactInput): Uint8Array {
  const raw = assertArtifactObjectKeys(input, HEADER_KEYS, 'artifact');
  const base = validateBaseHeaderFields(raw);
  if (!Array.isArray(input.tensors)) throw new ForgeError('InvalidTensorLayout', 'tensors must be an array');
  if (input.tensors.length > TF_FORGE_MAX_TENSORS) {
    throw new ForgeError('TooManyTensors', `Artifact exceeds max ${TF_FORGE_MAX_TENSORS} tensors`);
  }

  const seenNames = new Set<string>();
  const metas: ForgeArtifactTensorMeta[] = [];
  let payloadBytes = 0;

  for (const rawTensor of input.tensors) {
    const t = assertArtifactObjectKeys(rawTensor, TENSOR_INPUT_KEYS, 'artifact.tensor');
    if (typeof t.name !== 'string' || !TENSOR_NAME_RE.test(t.name) || t.name.includes('..') || seenNames.has(t.name)) {
      throw new ForgeError('InvalidTensorLayout', `Invalid or duplicate tensor name: ${String(t.name)}`);
    }
    seenNames.add(t.name);
    if (!isForgeDtype(t.dtype)) throw new ForgeError('InvalidTensorLayout', `Unsupported dtype: ${String(t.dtype)}`);
    if (!Array.isArray(t.shape)) throw new ForgeError('InvalidTensorLayout', `Tensor ${t.name} shape must be array`);
    if (!(t.data instanceof Uint8Array)) throw new ForgeError('InvalidTensorLayout', `Tensor ${t.name} data invalid`);
    const expectedLen = computeTensorByteLength(t.dtype, t.shape as number[]);
    if (t.data.byteLength !== expectedLen) {
      throw new ForgeError('InvalidTensorLayout', `Tensor ${t.name} byteLength does not match shape * dtype`);
    }
    if (payloadBytes + expectedLen > FORGE_MAX_FRAME_BYTES) {
      throw new ForgeError('FrameTooLarge', 'Artifact payload exceeds 16 MiB limit');
    }
    metas.push({
      name: t.name,
      dtype: t.dtype,
      shape: [...(t.shape as number[])],
      offset: payloadBytes,
      byteLength: expectedLen,
      sha256: sha256Hex(t.data),
    });
    payloadBytes += expectedLen;
  }

  const header: ForgeArtifactHeader = { ...base, tensors: metas };
  const headerBytes = Buffer.from(canonicalJson(header), 'utf8');
  if (headerBytes.byteLength < 1 || headerBytes.byteLength > FORGE_MAX_HEADER_BYTES) {
    throw new ForgeError('HeaderTooLarge', 'Encoded artifact header exceeds 256 KiB limit');
  }

  const totalBytes = TF_FORGE_PREFIX_BYTES + headerBytes.byteLength + payloadBytes + TF_FORGE_TRAILER_BYTES;
  if (totalBytes > FORGE_MAX_FRAME_BYTES) {
    throw new ForgeError('FrameTooLarge', 'Total TF-FORGE artifact exceeds 16 MiB limit');
  }

  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  out.set(TF_FORGE_MAGIC, 0);
  out[4] = TF_FORGE_VERSION;
  view.setUint32(8, headerBytes.byteLength, false);
  out.set(headerBytes, TF_FORGE_PREFIX_BYTES);

  const payloadStart = TF_FORGE_PREFIX_BYTES + headerBytes.byteLength;
  for (let i = 0; i < input.tensors.length; i++) {
    out.set(input.tensors[i]!.data, payloadStart + metas[i]!.offset);
  }
  out.set(sha256Bytes(out.subarray(0, totalBytes - TF_FORGE_TRAILER_BYTES)), totalBytes - TF_FORGE_TRAILER_BYTES);
  return out;
}

export function unpackForgeArtifact(bytes: Uint8Array): UnpackedForgeArtifact {
  if (!(bytes instanceof Uint8Array)) throw new ForgeError('InvalidInput', 'Expected Uint8Array artifact');
  if (bytes.byteLength > FORGE_MAX_FRAME_BYTES) throw new ForgeError('FrameTooLarge', 'Artifact exceeds 16 MiB limit');
  if (bytes.byteLength < TF_FORGE_PREFIX_BYTES + 1 + TF_FORGE_TRAILER_BYTES) {
    throw new ForgeError('InvalidFrameSize', 'TF-FORGE artifact is too short');
  }
  for (let i = 0; i < 4; i++) {
    if (bytes[i] !== TF_FORGE_MAGIC[i]) throw new ForgeError('InvalidMagic', 'Invalid TF-FORGE magic');
  }
  if (bytes[4] !== TF_FORGE_VERSION) throw new ForgeError('UnsupportedVersion', `Unsupported version: ${bytes[4]}`);
  if (bytes[5] !== 0 || bytes[6] !== 0 || bytes[7] !== 0) {
    throw new ForgeError('NonZeroReserved', 'Reserved bytes 5..7 must be zero');
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerJsonLen = view.getUint32(8, false);
  if (headerJsonLen < 1 || headerJsonLen > FORGE_MAX_HEADER_BYTES) {
    throw new ForgeError('HeaderTooLarge', 'headerJsonLen out of valid bounds');
  }
  const payloadStart = TF_FORGE_PREFIX_BYTES + headerJsonLen;
  const trailerStart = bytes.byteLength - TF_FORGE_TRAILER_BYTES;
  if (payloadStart > trailerStart) throw new ForgeError('InvalidFrameSize', 'Artifact truncated before trailer');

  // Verify whole-artifact SHA-256 BEFORE parsing untrusted JSON or slicing tensors.
  const expectedDigest = bytes.subarray(trailerStart);
  if (!timingSafeEqual(expectedDigest, sha256Bytes(bytes.subarray(0, trailerStart)))) {
    throw new ForgeError('ChecksumMismatch', 'TF-FORGE artifact SHA-256 mismatch');
  }

  let headerText: string;
  try {
    headerText = UTF8_DECODER.decode(bytes.subarray(TF_FORGE_PREFIX_BYTES, payloadStart));
  } catch {
    throw new ForgeError('InvalidHeader', 'Artifact header is not valid UTF-8');
  }
  const rawHeader = assertArtifactObjectKeys(parseJsonStrict(headerText), HEADER_KEYS, 'artifact.header');
  const base = validateBaseHeaderFields(rawHeader);
  if (!Array.isArray(rawHeader.tensors)) throw new ForgeError('InvalidTensorLayout', 'header.tensors must be an array');
  if (rawHeader.tensors.length > TF_FORGE_MAX_TENSORS) {
    throw new ForgeError('TooManyTensors', `Artifact exceeds max ${TF_FORGE_MAX_TENSORS} tensors`);
  }

  const payloadLen = trailerStart - payloadStart;
  const seenNames = new Set<string>();
  const validatedMetas: ForgeArtifactTensorMeta[] = [];
  let expectedOffset = 0;

  // Verify exact contiguous layout and EVERY tensor SHA-256 before copying any slices.
  for (const rawMeta of rawHeader.tensors) {
    const m = assertArtifactObjectKeys(rawMeta, TENSOR_META_KEYS, 'artifact.tensor');
    if (typeof m.name !== 'string' || !TENSOR_NAME_RE.test(m.name) || m.name.includes('..') || seenNames.has(m.name)) {
      throw new ForgeError('InvalidTensorLayout', `Invalid or duplicate tensor name: ${String(m.name)}`);
    }
    seenNames.add(m.name);
    if (!isForgeDtype(m.dtype)) throw new ForgeError('InvalidTensorLayout', `Unsupported dtype: ${String(m.dtype)}`);
    if (!Array.isArray(m.shape)) throw new ForgeError('InvalidTensorLayout', `Tensor ${m.name} shape must be array`);
    const expectedLen = computeTensorByteLength(m.dtype, m.shape as number[]);
    const offset = assertArtifactInt(m.offset, 0, payloadLen, `${m.name}.offset`);
    const byteLength = assertArtifactInt(m.byteLength, 0, payloadLen, `${m.name}.byteLength`);
    if (offset !== expectedOffset) {
      throw new ForgeError('InvalidTensorLayout', `Tensor ${m.name} offset not contiguous`);
    }
    if (byteLength !== expectedLen || offset + byteLength > payloadLen) {
      throw new ForgeError('InvalidTensorLayout', `Tensor ${m.name} byteLength out of bounds`);
    }
    if (typeof m.sha256 !== 'string' || !isLowerHex(m.sha256, 64)) {
      throw new ForgeError('TensorChecksumMismatch', `Tensor ${m.name} sha256 malformed`);
    }
    const slice = bytes.subarray(payloadStart + offset, payloadStart + offset + byteLength);
    if (!timingSafeEqual(sha256Bytes(slice), Buffer.from(m.sha256, 'hex'))) {
      throw new ForgeError('TensorChecksumMismatch', `Tensor ${m.name} SHA-256 verification failed`);
    }
    validatedMetas.push({
      name: m.name, dtype: m.dtype, shape: [...(m.shape as number[])], offset, byteLength, sha256: m.sha256,
    });
    expectedOffset += byteLength;
  }

  if (expectedOffset !== payloadLen) {
    throw new ForgeError('TrailingGarbage', 'Unclaimed payload bytes remain after last tensor');
  }

  const tensors: ForgeUnpackedTensor[] = validatedMetas.map((meta) => ({
    ...meta,
    data: bytes.slice(payloadStart + meta.offset, payloadStart + meta.offset + meta.byteLength),
  }));
  return { header: { ...base, tensors: validatedMetas }, tensors, artifactSha256: expectedDigest.slice() };
}
