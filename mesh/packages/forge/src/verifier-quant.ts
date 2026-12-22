import type { ForgeUnpackedTensor, UnpackedForgeArtifact } from './artifact-format.js';
import type { ForgeJobManifest, QuantSliceSlotSpec } from './manifest.js';
import { secureZero } from './types.js';
import {
  allFiniteF32,
  findTensor,
  gateFail,
  readFloat32Tensor,
  type GateFailure,
  type GatePass,
} from './verifier-workloads.js';

export interface QuantSliceVerifyContext {
  readonly refWeights: Float32Array;
  readonly shape: readonly [number, number];
  readonly publicHessian?: Float32Array;
  readonly hessianAxis?: 'rows' | 'cols';
  readonly heldoutInputs?: Float32Array;
  readonly heldoutShape?: readonly [number, number];
}

const DEQUANT_REL_TOL = 1e-5;

// Computes tr(A^T H A) when axis='rows' (H: rows x rows) or tr(A H A^T) when axis='cols' (H: cols x cols).
function quadraticTrace(
  a: Float32Array | Float64Array,
  h: Float32Array,
  rows: number,
  cols: number,
  axis: 'rows' | 'cols',
): number {
  let total = 0;
  if (axis === 'rows') {
    for (let c = 0; c < cols; c++) {
      for (let i = 0; i < rows; i++) {
        let dot = 0;
        const hOff = i * rows;
        for (let j = 0; j < rows; j++) dot += h[hOff + j]! * a[j * cols + c]!;
        total += a[i * cols + c]! * dot;
      }
    }
  } else {
    for (let r = 0; r < rows; r++) {
      const aOff = r * cols;
      for (let i = 0; i < cols; i++) {
        let dot = 0;
        const hOff = i * cols;
        for (let j = 0; j < cols; j++) dot += h[hOff + j]! * a[aOff + j]!;
        total += a[aOff + i]! * dot;
      }
    }
  }
  return total;
}

function resolveHeldoutGeometry(
  x: Float32Array,
  rows: number,
  cols: number,
  ctx: QuantSliceVerifyContext,
): { nTokens: number; useColsAxis: boolean } | GateFailure {
  if (ctx.heldoutShape) {
    const [t, inDim] = ctx.heldoutShape;
    if (!Number.isSafeInteger(t) || t < 1 || !Number.isSafeInteger(inDim) || t * inDim !== x.length) {
      return gateFail('gate3', 'InvalidTensorLayout', 'Invalid heldoutShape');
    }
    if (inDim === rows && (inDim !== cols || ctx.hessianAxis !== 'cols')) return { nTokens: t, useColsAxis: false };
    if (inDim === cols) return { nTokens: t, useColsAxis: true };
    return gateFail('gate3', 'InvalidTensorLayout', 'heldoutShape inDim does not match weight dimensions');
  }
  if (ctx.hessianAxis === 'cols' && x.length % cols === 0) return { nTokens: x.length / cols, useColsAxis: true };
  if (x.length % rows === 0) return { nTokens: x.length / rows, useColsAxis: false };
  if (x.length % cols === 0) return { nTokens: x.length / cols, useColsAxis: true };
  return gateFail('gate3', 'InvalidTensorLayout', 'heldoutInputs length incompatible with weight shape');
}

export function verifyQuantSliceGates(
  manifest: ForgeJobManifest,
  unpacked: UnpackedForgeArtifact,
  ctx?: QuantSliceVerifyContext,
): GatePass | GateFailure {
  if (!ctx) return gateFail('gate2', 'InvalidInput', 'quantSlice verification context is required');
  const [rows, cols] = ctx.shape;
  if (!Number.isSafeInteger(rows) || rows < 1 || !Number.isSafeInteger(cols) || cols < 1) {
    return gateFail('gate2', 'InvalidTensorLayout', 'Invalid reference weight shape');
  }
  const nElems = rows * cols;
  if (!(ctx.refWeights instanceof Float32Array) || ctx.refWeights.length !== nElems || !allFiniteF32(ctx.refWeights)) {
    return gateFail('gate2', 'InvalidTensorLayout', 'Invalid or non-finite refWeights');
  }
  const wTensor: ForgeUnpackedTensor | undefined = findTensor(unpacked, 'weights');
  if (!wTensor || wTensor.shape.length !== 2 || wTensor.shape[0] !== rows || wTensor.shape[1] !== cols) {
    return gateFail('gate2', 'InvalidTensorLayout', 'Missing or shape-mismatched weights tensor');
  }
  const w = readFloat32Tensor(wTensor, nElems);
  if (!w) return gateFail('gate2', 'NonFiniteNumber', 'Weights tensor is not finite f32');

  const qTensor: ForgeUnpackedTensor | undefined = findTensor(unpacked, 'qweight');
  if (!qTensor || qTensor.dtype !== 'i8' || qTensor.shape.length !== 2 || qTensor.shape[0] !== rows || qTensor.shape[1] !== cols || qTensor.data.byteLength !== nElems) {
    secureZero(w);
    return gateFail('gate2', 'InvalidTensorLayout', 'Missing or shape-mismatched i8 qweight tensor');
  }
  const sTensor: ForgeUnpackedTensor | undefined = findTensor(unpacked, 'scales');
  const groupCount =
    !sTensor ? -1
      : sTensor.shape.length === 1 ? sTensor.shape[0]!
        : sTensor.shape.length === 2 && sTensor.shape[1] === 1 ? sTensor.shape[0]!
          : -1;
  if (!sTensor || sTensor.dtype !== 'f32' || !Number.isSafeInteger(groupCount) || groupCount < 1 || groupCount > rows || rows % groupCount !== 0) {
    secureZero(w);
    return gateFail('gate2', 'InvalidTensorLayout', 'Missing or shape-mismatched f32 scales tensor');
  }
  const scales = readFloat32Tensor(sTensor, groupCount);
  if (!scales) {
    secureZero(w);
    return gateFail('gate2', 'NonFiniteNumber', 'Scales tensor is not finite f32');
  }

  const slotSpec = manifest.slotSpec as QuantSliceSlotSpec;
  const maxBits = Math.min(8, Math.max(...slotSpec.targetBitWidths));
  const qMin = maxBits >= 8 ? -127 : -(1 << (maxBits - 1));
  const qMax = maxBits >= 8 ? 127 : (1 << (maxBits - 1)) - 1;
  const qData = new Int8Array(qTensor.data.buffer, qTensor.data.byteOffset, nElems);
  const deqWeights = new Float32Array(nElems);
  const dW = new Float64Array(nElems);
  const policy = manifest.verificationPolicy;
  const metrics: Record<string, number> = {};
  try {
    for (let g = 0; g < groupCount; g++) {
      if (scales[g]! < 0) {
        return gateFail('gate2', 'InvalidTensorLayout', 'Quantization scales must be non-negative');
      }
    }
    const rowsPerGroup = rows / groupCount;
    for (let r = 0; r < rows; r++) {
      const scale = scales[Math.floor(r / rowsPerGroup)]!;
      const rowOff = r * cols;
      for (let c = 0; c < cols; c++) {
        const idx = rowOff + c;
        const qVal = qData[idx]!;
        if (qVal < qMin || qVal > qMax) {
          return gateFail('gate2', 'InvalidQuantization', `qweight value ${qVal} outside [${qMin}, ${qMax}]`);
        }
        const deq = Math.fround(qVal * scale);
        if (!Number.isFinite(deq)) {
          return gateFail('gate2', 'QuantizationMismatch', 'Non-finite dequantized value from (qweight, scales)');
        }
        const wVal = w[idx]!;
        const consistent =
          deq === 0
            ? wVal === 0
            : Math.abs(wVal - deq) <= DEQUANT_REL_TOL * Math.max(Math.abs(deq), Math.abs(wVal));
        if (!consistent) {
          return gateFail('gate2', 'QuantizationMismatch', 'weights tensor does not match dequantized (qweight, scales)');
        }
        deqWeights[idx] = deq;
      }
    }

    let plainNum = 0, plainDen = 0;
    for (let i = 0; i < nElems; i++) {
      const ref = ctx.refWeights[i]!;
      const diff = deqWeights[i]! - ref;
      dW[i] = diff;
      plainNum += diff * diff;
      plainDen += ref * ref;
    }
    if (!Number.isFinite(plainDen) || plainDen <= 0) return gateFail('gate2', 'InvalidMetrics', 'Zero reference norm');
    if (!Number.isFinite(plainNum)) return gateFail('gate2', 'NonFiniteNumber', 'Non-finite plain error numerator');
    const plainErr = plainNum / plainDen;
    if (!Number.isFinite(plainErr)) return gateFail('gate2', 'NonFiniteNumber', 'Non-finite plainErr');
    metrics.plainErr = plainErr;
    if (policy.maxPlainErr !== undefined && plainErr > policy.maxPlainErr) {
      return gateFail('gate2', 'PlainErrExceeded', `plainErr ${plainErr} exceeds maxPlainErr ${policy.maxPlainErr}`);
    }

    if (policy.maxProxyErr !== undefined && ctx.publicHessian === undefined) {
      return gateFail('gate2', 'InvalidInput', 'publicHessian is required when maxProxyErr policy is set');
    }
    if (ctx.publicHessian !== undefined) {
      if (!(ctx.publicHessian instanceof Float32Array) || !allFiniteF32(ctx.publicHessian)) {
        return gateFail('gate2', 'InvalidTensorLayout', 'Invalid or non-finite publicHessian');
      }
      const hLen = ctx.publicHessian.length;
      const axis: 'rows' | 'cols' | null =
        ctx.hessianAxis === 'rows' ? (hLen === rows * rows ? 'rows' : null)
          : ctx.hessianAxis === 'cols' ? (hLen === cols * cols ? 'cols' : null)
            : hLen === rows * rows ? 'rows' : hLen === cols * cols ? 'cols' : null;
      if (!axis) return gateFail('gate2', 'InvalidTensorLayout', 'publicHessian shape mismatches weight dimensions');
      const proxyNum = quadraticTrace(dW, ctx.publicHessian, rows, cols, axis);
      const proxyDen = quadraticTrace(ctx.refWeights, ctx.publicHessian, rows, cols, axis);
      if (!Number.isFinite(proxyDen) || proxyDen <= 0 || !Number.isFinite(proxyNum) || proxyNum < -1e-12 * proxyDen) {
        return gateFail('gate2', 'InvalidMetrics', 'Invalid or non-PSD Hessian quadratic form');
      }
      const proxyErr = Math.max(0, proxyNum) / proxyDen;
      if (!Number.isFinite(proxyErr)) return gateFail('gate2', 'NonFiniteNumber', 'Non-finite proxyErr');
      metrics.proxyErr = proxyErr;
      if (policy.maxProxyErr !== undefined && proxyErr > policy.maxProxyErr) {
        return gateFail('gate2', 'ProxyErrExceeded', `proxyErr ${proxyErr} exceeds maxProxyErr ${policy.maxProxyErr}`);
      }
    }

    if (policy.requireHeldoutChallenge || policy.maxHeldoutErr !== undefined || ctx.heldoutInputs !== undefined) {
      const x = ctx.heldoutInputs;
      if (!(x instanceof Float32Array) || x.length === 0 || !allFiniteF32(x)) {
        return gateFail('gate3', 'HeldoutChallengeMissing', 'Secret heldoutInputs required for Gate 3');
      }
      const geom = resolveHeldoutGeometry(x, rows, cols, ctx);
      if ('ok' in geom) return geom;
      const { nTokens, useColsAxis } = geom;
      const outDim = useColsAxis ? rows : cols;
      const inDim = useColsAxis ? cols : rows;
      let heldNum = 0, heldDen = 0;
      for (let t = 0; t < nTokens; t++) {
        const xOff = t * inDim;
        for (let o = 0; o < outDim; o++) {
          let sDiff = 0, sRef = 0;
          for (let k = 0; k < inDim; k++) {
            const wIdx = useColsAxis ? o * cols + k : k * cols + o;
            const xv = x[xOff + k]!;
            sDiff += xv * dW[wIdx]!;
            sRef += xv * ctx.refWeights[wIdx]!;
          }
          heldNum += sDiff * sDiff;
          heldDen += sRef * sRef;
        }
      }
      if (!Number.isFinite(heldDen) || heldDen <= 0) {
        return gateFail('gate3', 'InvalidMetrics', 'Zero held-out projection denominator');
      }
      if (!Number.isFinite(heldNum)) {
        return gateFail('gate3', 'NonFiniteNumber', 'Non-finite held-out projection numerator');
      }
      const heldoutErr = heldNum / heldDen;
      if (!Number.isFinite(heldoutErr)) {
        return gateFail('gate3', 'NonFiniteNumber', 'Non-finite heldoutErr');
      }
      metrics.heldoutErr = heldoutErr;
      if (policy.requireHeldoutChallenge && policy.maxHeldoutErr === undefined) {
        return gateFail('gate3', 'HeldoutChallengeMissing', 'maxHeldoutErr required when requireHeldoutChallenge is true');
      }
      if (policy.maxHeldoutErr !== undefined && heldoutErr > policy.maxHeldoutErr) {
        return gateFail('gate3', 'HeldoutErrExceeded', `heldoutErr ${heldoutErr} exceeds maxHeldoutErr ${policy.maxHeldoutErr}`);
      }
    }
    return { ok: true, metrics };
  } finally {
    secureZero(w);
    secureZero(scales);
    secureZero(deqWeights);
    secureZero(dW);
  }
}
