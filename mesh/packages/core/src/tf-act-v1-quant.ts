export const TF_ACT_INT8_BLK64_BLOCK_SIZE = 64;
export const TF_ACT_INT8_BLK64_BLOCK_BYTES = 68;

export const TF_ACT_DTYPE = {
  INT8_BLK64: 1,
  BF16: 2,
} as const;

export type TfActDtype = (typeof TF_ACT_DTYPE)[keyof typeof TF_ACT_DTYPE];

export type TfActErrorCode =
  | 'UnsupportedVersion'
  | 'InvalidMagic'
  | 'UnknownDtype'
  | 'InvalidShape'
  | 'ElementCountOverflow'
  | 'InvalidCircuitId'
  | 'InvalidHeaderField'
  | 'InvalidTreeMaskLength'
  | 'PayloadLengthMismatch'
  | 'FrameTooLarge'
  | 'InvalidFrameSize'
  | 'TruncatedOrTrailing'
  | 'ChecksumMismatch'
  | 'NonFiniteValue'
  | 'TruncatedBlock'
  | 'ElementCountMismatch'
  | 'InvalidScale'
  | 'OddBf16Length';

export class TfActError extends Error {
  readonly code: TfActErrorCode;
  constructor(code: TfActErrorCode, message?: string) {
    super(message ?? `TF-ACT/v1 error: ${code}`);
    this.name = 'TfActError';
    this.code = code;
  }
}

const MAX_SAFE_BIG = BigInt(Number.MAX_SAFE_INTEGER);
const SCRATCH_BUF = new ArrayBuffer(4);
const SCRATCH_VIEW = new DataView(SCRATCH_BUF);
const SCRATCH_F32 = new Float32Array(SCRATCH_BUF);
const SCRATCH_U32 = new Uint32Array(SCRATCH_BUF);

export function parseTfActDtype(code: number): TfActDtype {
  if (code === TF_ACT_DTYPE.INT8_BLK64 || code === TF_ACT_DTYPE.BF16) return code;
  throw new TfActError('UnknownDtype');
}

export function expectedPayloadBytes(seqLen: number, dModel: number, dtype: TfActDtype): number {
  parseTfActDtype(dtype);
  if (!Number.isInteger(seqLen) || seqLen <= 0 || seqLen > 0xffffffff) throw new TfActError('InvalidShape');
  if (!Number.isInteger(dModel) || dModel <= 0 || dModel > 0xffffffff) throw new TfActError('InvalidShape');
  const elements = BigInt(seqLen) * BigInt(dModel);
  if (elements > MAX_SAFE_BIG) throw new TfActError('ElementCountOverflow');
  const total =
    dtype === TF_ACT_DTYPE.BF16
      ? elements * 2n
      : ((elements + 63n) / 64n) * 4n + elements;
  if (total > MAX_SAFE_BIG) throw new TfActError('ElementCountOverflow');
  return Number(total);
}

export function roundHalfAway(x: number): number {
  const xd = Math.fround(x);
  if (!Number.isFinite(xd)) throw new TfActError('NonFiniteValue');
  const r = Math.trunc(xd + (xd >= 0 ? 0.5 : -0.5));
  return r < -127 ? -127 : r > 127 ? 127 : r;
}

export function quantizeInt8Blk64(f32Vals: Float32Array | readonly number[]): Uint8Array {
  const n = f32Vals.length;
  if (n === 0) return new Uint8Array(0);
  const blocks = Math.ceil(n / TF_ACT_INT8_BLK64_BLOCK_SIZE);
  const out = new Uint8Array(blocks * 4 + n);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let b = 0; b < blocks; b++) {
    const start = b * TF_ACT_INT8_BLK64_BLOCK_SIZE;
    const count = Math.min(TF_ACT_INT8_BLK64_BLOCK_SIZE, n - start);
    const off = b * TF_ACT_INT8_BLK64_BLOCK_BYTES;
    let maxAbs = 0;
    for (let i = 0; i < count; i++) {
      const v = Math.fround(f32Vals[start + i]!);
      if (!Number.isFinite(v)) throw new TfActError('NonFiniteValue');
      const a = Math.abs(v);
      if (a > maxAbs) maxAbs = a;
    }
    let scale = maxAbs === 0 ? 0 : Math.fround(maxAbs / 127);
    while (scale > 0 && !Number.isFinite(Math.fround(127 * scale))) {
      SCRATCH_F32[0] = scale;
      SCRATCH_U32[0] = (SCRATCH_U32[0]! - 1) >>> 0;
      scale = SCRATCH_F32[0]!;
    }
    view.setFloat32(off, scale, true);
    if (scale > 0) {
      for (let i = 0; i < count; i++) {
        const v = Math.fround(f32Vals[start + i]!);
        view.setInt8(off + 4 + i, roundHalfAway(Math.fround(v / scale)));
      }
    }
  }
  return out;
}

export function dequantizeInt8Blk64(packed: Uint8Array, expectedElements?: number): Float32Array {
  const fullBlocks = Math.floor(packed.length / TF_ACT_INT8_BLK64_BLOCK_BYTES);
  const rem = packed.length % TF_ACT_INT8_BLK64_BLOCK_BYTES;
  if (rem > 0 && rem < 5) throw new TfActError('TruncatedBlock');
  const n = fullBlocks * TF_ACT_INT8_BLK64_BLOCK_SIZE + (rem > 0 ? rem - 4 : 0);
  if (expectedElements !== undefined && n !== expectedElements) throw new TfActError('ElementCountMismatch');
  const out = new Float32Array(n);
  const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  const totalBlocks = fullBlocks + (rem > 0 ? 1 : 0);
  for (let b = 0; b < totalBlocks; b++) {
    const start = b * TF_ACT_INT8_BLK64_BLOCK_SIZE;
    const count = Math.min(TF_ACT_INT8_BLK64_BLOCK_SIZE, n - start);
    const off = b * TF_ACT_INT8_BLK64_BLOCK_BYTES;
    const scale = view.getFloat32(off, true);
    if (!Number.isFinite(scale) || scale < 0) throw new TfActError('InvalidScale');
    for (let i = 0; i < count; i++) {
      const val = Math.fround(view.getInt8(off + 4 + i) * scale);
      if (!Number.isFinite(val)) throw new TfActError('NonFiniteValue');
      out[start + i] = val;
    }
  }
  return out;
}

export function encodeBf16(f32Vals: Float32Array | readonly number[]): Uint8Array {
  const n = f32Vals.length;
  const out = new Uint8Array(n * 2);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < n; i++) {
    const fv = Math.fround(f32Vals[i]!);
    if (!Number.isFinite(fv)) throw new TfActError('NonFiniteValue');
    SCRATCH_VIEW.setFloat32(0, fv, true);
    const bits = SCRATCH_VIEW.getUint32(0, true);
    let rounded = (((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 0) >>> 16) & 0xffff;
    if ((rounded & 0x7fff) >= 0x7f80) rounded = ((bits >>> 16) & 0x8000) | 0x7f7f;
    view.setUint16(i * 2, rounded, true);
  }
  return out;
}

export function decodeBf16(packed: Uint8Array, expectedElements?: number): Float32Array {
  if (packed.length % 2 !== 0) throw new TfActError('OddBf16Length');
  const n = packed.length / 2;
  if (expectedElements !== undefined && n !== expectedElements) throw new TfActError('ElementCountMismatch');
  const out = new Float32Array(n);
  const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  for (let i = 0; i < n; i++) {
    SCRATCH_VIEW.setUint32(0, (view.getUint16(i * 2, true) << 16) >>> 0, true);
    const v = SCRATCH_VIEW.getFloat32(0, true);
    if (!Number.isFinite(v)) throw new TfActError('NonFiniteValue');
    out[i] = v;
  }
  return out;
}
