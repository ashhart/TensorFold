import { createHash, timingSafeEqual } from 'node:crypto';
import {
  TF_ACT_DTYPE,
  TfActError,
  decodeBf16,
  dequantizeInt8Blk64,
  expectedPayloadBytes,
  parseTfActDtype,
  type TfActDtype,
  type TfActErrorCode,
} from './tf-act-v1-quant.js';

export {
  TF_ACT_DTYPE,
  TF_ACT_INT8_BLK64_BLOCK_BYTES,
  TF_ACT_INT8_BLK64_BLOCK_SIZE,
  TfActError,
  decodeBf16,
  dequantizeInt8Blk64,
  encodeBf16,
  expectedPayloadBytes,
  quantizeInt8Blk64,
  roundHalfAway,
  type TfActDtype,
  type TfActErrorCode,
} from './tf-act-v1-quant.js';

export const TF_ACT_MAGIC = new Uint8Array([0x54, 0x46, 0x41, 0x43]);
export const TF_ACT_VERSION = 1;
export const TF_ACT_HEADER_BYTES = 78;
export const TF_ACT_DIGEST_OFFSET = 46;
export const TF_ACT_CIRCUIT_ID_BYTES = 16;
export const TF_ACT_SHA256_BYTES = 32;
export const TF_ACT_MAX_FRAME_BYTES = 16 * 1024 * 1024;
export const TF_ACT_MAX_TREE_MASK_BYTES = 65_536;

export interface ActivationFrame {
  readonly version: number;
  readonly circuitId: Uint8Array;
  readonly stageFrom: number;
  readonly stageTo: number;
  readonly posOffset: number;
  readonly seqLen: number;
  readonly dModel: number;
  readonly dtype: TfActDtype;
  readonly treeMask: Uint8Array;
  readonly payload: Uint8Array;
  readonly frameSha256: Uint8Array;
}

export interface ActivationFrameInput {
  readonly version?: number;
  readonly circuitId: Uint8Array;
  readonly stageFrom: number;
  readonly stageTo: number;
  readonly posOffset: number;
  readonly seqLen: number;
  readonly dModel: number;
  readonly dtype: TfActDtype;
  readonly treeMask?: Uint8Array;
  readonly payload: Uint8Array;
  readonly frameSha256?: Uint8Array;
}

const MAX_SAFE_BIG = BigInt(Number.MAX_SAFE_INTEGER);

function checkUint(val: number, max: number, code: TfActErrorCode): void {
  if (!Number.isInteger(val) || val < 0 || val > max) throw new TfActError(code);
}

function computeFrameSha256(headerPrefix: Uint8Array, body: Uint8Array): Uint8Array {
  return createHash('sha256').update(headerPrefix).update(body).digest();
}

export function encodeActivationFrame(input: ActivationFrameInput): Uint8Array {
  const ver = input.version ?? TF_ACT_VERSION;
  if (ver !== TF_ACT_VERSION) throw new TfActError('UnsupportedVersion');
  const dtype = parseTfActDtype(input.dtype);
  if (input.circuitId.length !== TF_ACT_CIRCUIT_ID_BYTES) throw new TfActError('InvalidCircuitId');
  checkUint(input.stageFrom, 0xffff, 'InvalidHeaderField');
  checkUint(input.stageTo, 0xffff, 'InvalidHeaderField');
  checkUint(input.posOffset, 0xffffffff, 'InvalidHeaderField');
  const treeMask = input.treeMask ?? new Uint8Array(0);
  if (treeMask.length > TF_ACT_MAX_TREE_MASK_BYTES) throw new TfActError('InvalidTreeMaskLength');
  if (input.payload.length !== expectedPayloadBytes(input.seqLen, input.dModel, dtype)) {
    throw new TfActError('PayloadLengthMismatch');
  }
  const totalBytes = TF_ACT_HEADER_BYTES + treeMask.length + input.payload.length;
  if (totalBytes > TF_ACT_MAX_FRAME_BYTES) throw new TfActError('FrameTooLarge');
  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  out.set(TF_ACT_MAGIC, 0);
  out[4] = TF_ACT_VERSION;
  out[5] = dtype;
  view.setUint16(6, input.stageFrom, false);
  view.setUint16(8, input.stageTo, false);
  out.set(input.circuitId, 10);
  view.setUint32(26, input.posOffset, false);
  view.setUint32(30, input.seqLen, false);
  view.setUint32(34, input.dModel, false);
  view.setUint32(38, treeMask.length, false);
  view.setUint32(42, input.payload.length, false);
  out.set(treeMask, TF_ACT_HEADER_BYTES);
  out.set(input.payload, TF_ACT_HEADER_BYTES + treeMask.length);
  const digest = computeFrameSha256(out.subarray(0, TF_ACT_DIGEST_OFFSET), out.subarray(TF_ACT_HEADER_BYTES));
  if (input.frameSha256 !== undefined) {
    if (input.frameSha256.length !== TF_ACT_SHA256_BYTES || !timingSafeEqual(input.frameSha256, digest)) {
      throw new TfActError('ChecksumMismatch');
    }
  }
  out.set(digest, TF_ACT_DIGEST_OFFSET);
  return out;
}

export function decodeActivationFrame(buf: Uint8Array): ActivationFrame {
  if (buf.length < TF_ACT_HEADER_BYTES || buf.length > TF_ACT_MAX_FRAME_BYTES) {
    throw new TfActError('InvalidFrameSize');
  }
  for (let i = 0; i < 4; i++) {
    if (buf[i] !== TF_ACT_MAGIC[i]) throw new TfActError('InvalidMagic');
  }
  if (buf[4] !== TF_ACT_VERSION) throw new TfActError('UnsupportedVersion');
  const dtype = parseTfActDtype(buf[5]!);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const seqLen = view.getUint32(30, false);
  const dModel = view.getUint32(34, false);
  const treeMaskLen = view.getUint32(38, false);
  const payloadLen = view.getUint32(42, false);
  if (treeMaskLen > TF_ACT_MAX_TREE_MASK_BYTES) throw new TfActError('InvalidTreeMaskLength');
  if (payloadLen !== expectedPayloadBytes(seqLen, dModel, dtype)) throw new TfActError('PayloadLengthMismatch');
  const treeEnd = TF_ACT_HEADER_BYTES + treeMaskLen;
  const payloadEnd = treeEnd + payloadLen;
  if (treeEnd > buf.length || payloadEnd !== buf.length) throw new TfActError('TruncatedOrTrailing');
  const headerDigest = buf.subarray(TF_ACT_DIGEST_OFFSET, TF_ACT_HEADER_BYTES);
  const actualDigest = computeFrameSha256(buf.subarray(0, TF_ACT_DIGEST_OFFSET), buf.subarray(TF_ACT_HEADER_BYTES));
  if (!timingSafeEqual(headerDigest, actualDigest)) throw new TfActError('ChecksumMismatch');
  return {
    version: TF_ACT_VERSION,
    circuitId: buf.slice(10, 26),
    stageFrom: view.getUint16(6, false),
    stageTo: view.getUint16(8, false),
    posOffset: view.getUint32(26, false),
    seqLen,
    dModel,
    dtype,
    treeMask: buf.slice(TF_ACT_HEADER_BYTES, treeEnd),
    payload: buf.slice(treeEnd, payloadEnd),
    frameSha256: headerDigest.slice(),
  };
}

export function dequantizeFramePayload(frame: ActivationFrame): Float32Array {
  const elements = BigInt(frame.seqLen) * BigInt(frame.dModel);
  if (elements > MAX_SAFE_BIG) throw new TfActError('ElementCountOverflow');
  const count = Number(elements);
  return frame.dtype === TF_ACT_DTYPE.INT8_BLK64
    ? dequantizeInt8Blk64(frame.payload, count)
    : decodeBf16(frame.payload, count);
}
