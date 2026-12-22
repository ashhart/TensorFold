import { createHash, timingSafeEqual } from 'node:crypto';
import {
  TfActError,
  dequantizeInt8Blk64,
  quantizeInt8Blk64,
  type TfActErrorCode,
} from '@tensorfold/core';
import { FORGE_MAX_FRAME_BYTES, ForgeError, secureZero, type ForgeErrorCode } from './types.js';

export const TF_GRAD_MAGIC = new Uint8Array([0x54, 0x46, 0x47, 0x52]); // "TFGR"
export const TF_GRAD_VERSION = 1 as const;
export const TF_GRAD_HEADER_BYTES = 68;
export const TF_GRAD_DIGEST_OFFSET = 36;
export const TF_GRAD_MAX_PARAMS = 16_777_216;
export const TF_GRAD_MODE = { DENSE_INT8_BLK64: 1, TOPK_INT8_BLK64: 2 } as const;

export type TfGradMode = (typeof TF_GRAD_MODE)[keyof typeof TF_GRAD_MODE];

export interface EncodePseudoGradientInput {
  readonly values: Float32Array | readonly number[];
  readonly mode: TfGradMode;
  readonly stepIndex: number;
  readonly innerSteps: number;
  readonly topK?: number;
}

export interface DecodedPseudoGradient {
  readonly version: 1;
  readonly mode: TfGradMode;
  readonly totalParams: number;
  readonly nonZeroCount: number;
  readonly stepIndex: number;
  readonly innerSteps: number;
  readonly l2Norm: number;
  readonly values: Float32Array;
  readonly indices?: Uint32Array;
  readonly sparseValues?: Float32Array;
  readonly frameSha256: Uint8Array;
}

export interface DecodePseudoGradientOptions {
  readonly expectedTotalParams?: number;
  readonly maxTotalParams?: number;
}

function expectedPayloadBytes(mode: TfGradMode, count: number): bigint {
  const n = BigInt(count);
  const quant = ((n + 63n) / 64n) * 4n + n;
  return mode === TF_GRAD_MODE.TOPK_INT8_BLK64 ? n * 4n + quant : quant;
}

function gradSha256(prefix: Uint8Array, payload: Uint8Array): Uint8Array {
  return createHash('sha256').update(prefix).update(payload).digest();
}

const TF_ACT_TO_FORGE_CODE: Partial<Record<TfActErrorCode, ForgeErrorCode>> = {
  NonFiniteValue: 'NonFiniteNumber',
  InvalidScale: 'InvalidInput',
  TruncatedBlock: 'InvalidFrameSize',
  ElementCountMismatch: 'LengthMismatch',
  PayloadLengthMismatch: 'LengthMismatch',
  InvalidFrameSize: 'InvalidFrameSize',
  FrameTooLarge: 'FrameTooLarge',
  TruncatedOrTrailing: 'TrailingGarbage',
  ChecksumMismatch: 'ChecksumMismatch',
};

function mapTfActError(err: TfActError): ForgeError {
  const code = TF_ACT_TO_FORGE_CODE[err.code] ?? 'InvalidInput';
  return new ForgeError(code, `TF-ACT/v1 (${err.code}): ${err.message}`, { cause: err });
}

function checkU32(val: number, min: number, field: string): void {
  if (!Number.isInteger(val) || val < min || val > 0xffffffff) {
    throw new ForgeError('InvalidHeader', `${field} must be an integer in [${min}, 4294967295]`);
  }
}

// Min-heap of size k keeping largest |v| with lower-index deterministic tie-breaking.
function selectTopKIndices(values: Float32Array | readonly number[], k: number): Uint32Array {
  const heapIdx = new Uint32Array(k);
  const heapAbs = new Float32Array(k);
  const worse = (aI: number, aA: number, bI: number, bA: number): boolean => aA < bA || (aA === bA && aI > bI);
  const siftDown = (start: number): void => {
    let pos = start;
    while (true) {
      const left = pos * 2 + 1;
      if (left >= k) break;
      const right = left + 1;
      const target = right < k && worse(heapIdx[right]!, heapAbs[right]!, heapIdx[left]!, heapAbs[left]!) ? right : left;
      if (!worse(heapIdx[target]!, heapAbs[target]!, heapIdx[pos]!, heapAbs[pos]!)) break;
      const tI = heapIdx[pos]!, tA = heapAbs[pos]!;
      heapIdx[pos] = heapIdx[target]!;
      heapAbs[pos] = heapAbs[target]!;
      heapIdx[target] = tI;
      heapAbs[target] = tA;
      pos = target;
    }
  };
  let completed = false;
  try {
    for (let i = 0; i < k; i++) {
      heapIdx[i] = i;
      heapAbs[i] = Math.abs(Math.fround(values[i]!));
    }
    for (let i = (k >>> 1) - 1; i >= 0; i--) siftDown(i);
    for (let i = k; i < values.length; i++) {
      const absVal = Math.abs(Math.fround(values[i]!));
      if (absVal > heapAbs[0]!) {
        heapIdx[0] = i;
        heapAbs[0] = absVal;
        siftDown(0);
      }
    }
    heapIdx.sort();
    completed = true;
    return heapIdx;
  } finally {
    secureZero(heapAbs);
    if (!completed) secureZero(heapIdx);
  }
}

export function encodePseudoGradient(input: EncodePseudoGradientInput): Uint8Array {
  const totalParams = input.values.length;
  if (!Number.isInteger(totalParams) || totalParams < 1 || totalParams > TF_GRAD_MAX_PARAMS) {
    throw new ForgeError('InvalidHeader', `totalParams must be in 1..${TF_GRAD_MAX_PARAMS}`);
  }
  if (input.mode !== TF_GRAD_MODE.DENSE_INT8_BLK64 && input.mode !== TF_GRAD_MODE.TOPK_INT8_BLK64) {
    throw new ForgeError('InvalidMode', `Unsupported TF-GRAD mode: ${String(input.mode)}`);
  }
  checkU32(input.stepIndex, 0, 'stepIndex');
  checkU32(input.innerSteps, 1, 'innerSteps');

  let nonZeroCount = totalParams;
  if (input.mode === TF_GRAD_MODE.TOPK_INT8_BLK64) {
    if (input.topK === undefined || !Number.isInteger(input.topK) || input.topK < 1 || input.topK > totalParams) {
      throw new ForgeError('InvalidHeader', `topK must be an integer in 1..${totalParams}`);
    }
    nonZeroCount = input.topK;
  } else if (input.topK !== undefined && input.topK !== totalParams) {
    throw new ForgeError('InvalidHeader', 'topK cannot differ from totalParams in DENSE mode');
  }

  const expectedPayloadBig = expectedPayloadBytes(input.mode, nonZeroCount);
  if (BigInt(TF_GRAD_HEADER_BYTES) + expectedPayloadBig > BigInt(FORGE_MAX_FRAME_BYTES)) {
    throw new ForgeError('FrameTooLarge', 'Encoded TF-GRAD frame exceeds 16 MiB limit');
  }

  let denseSumSq = 0;
  for (let i = 0; i < totalParams; i++) {
    const v = Math.fround(input.values[i]!);
    if (!Number.isFinite(v)) throw new ForgeError('NonFiniteNumber', `Non-finite gradient value at index ${i}`);
    denseSumSq += v * v;
  }

  const payloadLen = Number(expectedPayloadBig);
  const out = new Uint8Array(TF_GRAD_HEADER_BYTES + payloadLen);
  let encodedOk = false;
  try {
    const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
    out.set(TF_GRAD_MAGIC, 0);
    out[4] = TF_GRAD_VERSION;
    out[5] = input.mode;
    view.setUint32(6, totalParams, false);
    view.setUint32(10, nonZeroCount, false);
    view.setUint32(14, input.stepIndex, false);
    view.setUint32(18, input.innerSteps, false);
    view.setUint32(26, payloadLen, false);

    if (input.mode === TF_GRAD_MODE.DENSE_INT8_BLK64) {
      const l2Norm = Math.fround(Math.sqrt(denseSumSq));
      if (!Number.isFinite(l2Norm) || l2Norm < 0) throw new ForgeError('NonFiniteNumber', 'l2Norm overflowed finite f32');
      view.setFloat32(22, l2Norm, false);
      const quant = quantizeInt8Blk64(input.values);
      try {
        if (quant.byteLength !== payloadLen) throw new ForgeError('LengthMismatch', 'Dense payload length mismatch');
        out.set(quant, TF_GRAD_HEADER_BYTES);
      } finally {
        secureZero(quant);
      }
    } else {
      const indices = selectTopKIndices(input.values, nonZeroCount);
      const selected = new Float32Array(nonZeroCount);
      try {
        let topKSumSq = 0;
        for (let i = 0; i < nonZeroCount; i++) {
          const idx = indices[i]!;
          view.setUint32(TF_GRAD_HEADER_BYTES + i * 4, idx, true);
          const v = Math.fround(input.values[idx]!);
          selected[i] = v;
          topKSumSq += v * v;
        }
        const l2Norm = Math.fround(Math.sqrt(topKSumSq));
        if (!Number.isFinite(l2Norm) || l2Norm < 0) throw new ForgeError('NonFiniteNumber', 'l2Norm overflowed finite f32');
        view.setFloat32(22, l2Norm, false);
        const quant = quantizeInt8Blk64(selected);
        try {
          if (nonZeroCount * 4 + quant.byteLength !== payloadLen) {
            throw new ForgeError('LengthMismatch', 'Top-K payload length mismatch');
          }
          out.set(quant, TF_GRAD_HEADER_BYTES + nonZeroCount * 4);
        } finally {
          secureZero(quant);
        }
      } finally {
        secureZero(selected);
        secureZero(indices);
      }
    }

    out.set(gradSha256(out.subarray(0, TF_GRAD_DIGEST_OFFSET), out.subarray(TF_GRAD_HEADER_BYTES)), TF_GRAD_DIGEST_OFFSET);
    encodedOk = true;
    return out;
  } catch (err) {
    if (err instanceof ForgeError) throw err;
    if (err instanceof TfActError) throw mapTfActError(err);
    throw err;
  } finally {
    if (!encodedOk) secureZero(out);
  }
}

export function decodePseudoGradient(
  frame: Uint8Array,
  options?: DecodePseudoGradientOptions,
): DecodedPseudoGradient {
  if (!(frame instanceof Uint8Array)) throw new ForgeError('InvalidInput', 'Expected Uint8Array frame');
  if (options?.maxTotalParams !== undefined) {
    if (!Number.isSafeInteger(options.maxTotalParams) || options.maxTotalParams < 1 || options.maxTotalParams > TF_GRAD_MAX_PARAMS) {
      throw new ForgeError('InvalidHeader', 'maxTotalParams option out of valid bounds');
    }
  }
  if (options?.expectedTotalParams !== undefined) {
    if (!Number.isSafeInteger(options.expectedTotalParams) || options.expectedTotalParams < 1 || options.expectedTotalParams > TF_GRAD_MAX_PARAMS) {
      throw new ForgeError('InvalidHeader', 'expectedTotalParams option out of valid bounds');
    }
  }
  if (frame.byteLength > FORGE_MAX_FRAME_BYTES) throw new ForgeError('FrameTooLarge', 'TF-GRAD frame exceeds 16 MiB');
  if (frame.byteLength < TF_GRAD_HEADER_BYTES) throw new ForgeError('InvalidFrameSize', 'TF-GRAD frame too short');
  for (let i = 0; i < 4; i++) {
    if (frame[i] !== TF_GRAD_MAGIC[i]) throw new ForgeError('InvalidMagic', 'Invalid TF-GRAD magic');
  }
  if (frame[4] !== TF_GRAD_VERSION) throw new ForgeError('UnsupportedVersion', `Unsupported version: ${frame[4]}`);
  const rawMode = frame[5]!;
  if (rawMode !== TF_GRAD_MODE.DENSE_INT8_BLK64 && rawMode !== TF_GRAD_MODE.TOPK_INT8_BLK64) {
    throw new ForgeError('InvalidMode', `Unknown TF-GRAD mode: ${rawMode}`);
  }
  const mode: TfGradMode = rawMode;
  for (let i = 30; i < 36; i++) {
    if (frame[i] !== 0) throw new ForgeError('NonZeroReserved', `Non-zero reserved byte at offset ${i}`);
  }

  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const totalParams = view.getUint32(6, false);
  const nonZeroCount = view.getUint32(10, false);
  const stepIndex = view.getUint32(14, false);
  const innerSteps = view.getUint32(18, false);
  const l2Norm = view.getFloat32(22, false);
  const payloadLen = view.getUint32(26, false);

  if (totalParams < 1 || totalParams > TF_GRAD_MAX_PARAMS) throw new ForgeError('InvalidHeader', 'Invalid totalParams');
  if (options?.maxTotalParams !== undefined && totalParams > options.maxTotalParams) {
    throw new ForgeError('InvalidHeader', `totalParams ${totalParams} exceeds maxTotalParams ${options.maxTotalParams}`);
  }
  if (options?.expectedTotalParams !== undefined && totalParams !== options.expectedTotalParams) {
    throw new ForgeError('LengthMismatch', `totalParams ${totalParams} does not match expectedTotalParams ${options.expectedTotalParams}`);
  }
  if (innerSteps < 1) throw new ForgeError('InvalidHeader', 'innerSteps must be >= 1');
  if (!Number.isFinite(l2Norm) || l2Norm < 0) throw new ForgeError('NonFiniteNumber', 'Invalid l2Norm');
  if (mode === TF_GRAD_MODE.DENSE_INT8_BLK64 && nonZeroCount !== totalParams) {
    throw new ForgeError('InvalidHeader', 'nonZeroCount must equal totalParams in DENSE mode');
  }
  if (mode === TF_GRAD_MODE.TOPK_INT8_BLK64 && (nonZeroCount < 1 || nonZeroCount > totalParams)) {
    throw new ForgeError('InvalidHeader', 'nonZeroCount out of bounds for TOPK mode');
  }
  if (BigInt(payloadLen) !== expectedPayloadBytes(mode, nonZeroCount)) {
    throw new ForgeError('LengthMismatch', 'Header payloadLen does not match expected byte count');
  }
  const expectedTotal = TF_GRAD_HEADER_BYTES + payloadLen;
  if (frame.byteLength !== expectedTotal) {
    throw new ForgeError(
      frame.byteLength > expectedTotal ? 'TrailingGarbage' : 'LengthMismatch',
      'Frame length mismatch',
    );
  }

  // Verify SHA-256 digest BEFORE allocating decoded Float32Array buffers.
  const headerDigest = frame.subarray(TF_GRAD_DIGEST_OFFSET, TF_GRAD_HEADER_BYTES);
  const actualDigest = gradSha256(frame.subarray(0, TF_GRAD_DIGEST_OFFSET), frame.subarray(TF_GRAD_HEADER_BYTES));
  if (!timingSafeEqual(headerDigest, actualDigest)) {
    throw new ForgeError('ChecksumMismatch', 'TF-GRAD frame SHA-256 verification failed');
  }

  let sparseValues: Float32Array | undefined;
  let indices: Uint32Array | undefined;
  let values: Float32Array | undefined;
  let decodedOk = false;
  try {
    if (mode === TF_GRAD_MODE.DENSE_INT8_BLK64) {
      values = dequantizeInt8Blk64(frame.subarray(TF_GRAD_HEADER_BYTES), totalParams);
      decodedOk = true;
      return {
        version: TF_GRAD_VERSION, mode, totalParams, nonZeroCount, stepIndex, innerSteps, l2Norm,
        values,
        frameSha256: headerDigest.slice(),
      };
    }

    // Validate strictly ascending in-bounds Top-K indices BEFORE allocating Float32Array(totalParams).
    let prev = -1;
    for (let i = 0; i < nonZeroCount; i++) {
      const idx = view.getUint32(TF_GRAD_HEADER_BYTES + i * 4, true);
      if (idx >= totalParams) throw new ForgeError('InvalidIndices', `Top-K index ${idx} out of range`);
      if (idx <= prev) throw new ForgeError('InvalidIndices', 'Top-K indices must be strictly ascending');
      prev = idx;
    }

    sparseValues = dequantizeInt8Blk64(frame.subarray(TF_GRAD_HEADER_BYTES + nonZeroCount * 4), nonZeroCount);
    indices = new Uint32Array(nonZeroCount);
    values = new Float32Array(totalParams);
    for (let i = 0; i < nonZeroCount; i++) {
      const idx = view.getUint32(TF_GRAD_HEADER_BYTES + i * 4, true);
      indices[i] = idx;
      values[idx] = sparseValues[i]!;
    }
    decodedOk = true;
    return {
      version: TF_GRAD_VERSION, mode, totalParams, nonZeroCount, stepIndex, innerSteps, l2Norm,
      values, indices, sparseValues, frameSha256: headerDigest.slice(),
    };
  } catch (err) {
    if (err instanceof ForgeError) throw err;
    if (err instanceof TfActError) throw mapTfActError(err);
    throw new ForgeError('InvalidInput', 'Failed to decode TF-GRAD payload', { cause: err });
  } finally {
    if (!decodedOk) {
      if (sparseValues) secureZero(sparseValues);
      if (indices) secureZero(indices);
      if (values) secureZero(values);
    }
  }
}
