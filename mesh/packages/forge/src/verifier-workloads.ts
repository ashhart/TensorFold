import { createHash, timingSafeEqual } from 'node:crypto';
import { ZERO_TOPK_HEX, isLowerHex, sanitizeErrorMessage } from '@tensorfold/core';
import type { ForgeUnpackedTensor, UnpackedForgeArtifact } from './artifact-format.js';
import { decodePseudoGradient, type DecodedPseudoGradient } from './grad-codec.js';
import type {
  CalibStatsSlotSpec,
  DisaggTrainSlotSpec,
  ForgeJobManifest,
  SyntheticBatchSlotSpec,
} from './manifest.js';
import { ForgeError, secureZero } from './types.js';

export const FORGE_SYNTH_SEED_DOMAIN = 'antseed-forge-synth-seed-v1\n';

export type ForgeVerificationStage = 'gate1' | 'gate2' | 'gate3';

export interface DisaggTrainVerifyContext {
  readonly expectedRoundIndex?: number;
  readonly currentWeights?: Float32Array;
  readonly probeStepSize?: number;
  readonly maxAllowedLossDelta?: number;
  readonly evaluateHeldoutLoss?: (weights: Float32Array) => number | Promise<number>;
}

export interface CalibStatsVerifyContext {
  readonly symmetryTolerance?: number;
}

export interface SyntheticBatchVerifyContext {
  readonly expectedSeedCommitmentHex?: string;
  readonly minPromptTokens?: number;
  readonly maxPromptTokens?: number;
  readonly minCompletionTokens?: number;
}

export type GateFailure = {
  readonly ok: false;
  readonly stage: ForgeVerificationStage;
  readonly code: string;
  readonly reason: string;
};

export type GatePass = {
  readonly ok: true;
  readonly metrics: Record<string, number>;
  readonly decodedGradient?: DecodedPseudoGradient;
};

export const gateFail = (stage: ForgeVerificationStage, code: string, reason: string): GateFailure => ({
  ok: false, stage, code, reason,
});

export function deriveWorkerAnonId(publicKeyBytes: Uint8Array): string {
  return createHash('sha256').update(publicKeyBytes).digest('hex').slice(0, 32);
}

export function normalizeModelWitnessSegment(modelId: string): string {
  const seg = modelId
    .replace(/[^A-Za-z0-9._:-]+/g, '-')
    .replace(/\.{2,}/g, '.')
    .replace(/^[^A-Za-z0-9]+/, '')
    .slice(0, 64);
  return seg.length > 0 ? seg : 'model';
}

export function zeroizeDecodedGradient(decoded: DecodedPseudoGradient): void {
  secureZero(decoded.values);
  if (decoded.sparseValues) secureZero(decoded.sparseValues);
  if (decoded.indices) secureZero(decoded.indices);
}

export function computeSyntheticSeedCommitment(
  seedPrefixHex: string,
  jobHash: string,
  roundIndex: number,
  slotIndex: number,
): Uint8Array {
  return new Uint8Array(
    createHash('sha256')
      .update(`${FORGE_SYNTH_SEED_DOMAIN}${seedPrefixHex}:${jobHash}:${roundIndex}:${slotIndex}`, 'utf8')
      .digest(),
  );
}

export function computeSyntheticSeedCommitmentHex(
  seedPrefixHex: string,
  jobHash: string,
  roundIndex: number,
  slotIndex: number,
): string {
  return Buffer.from(computeSyntheticSeedCommitment(seedPrefixHex, jobHash, roundIndex, slotIndex)).toString('hex');
}

export function findTensor(unpacked: UnpackedForgeArtifact, name: string): ForgeUnpackedTensor | undefined {
  return unpacked.tensors.find((t) => t.name === name);
}

export function readFloat32Tensor(tensor: ForgeUnpackedTensor, expectedElems: number): Float32Array | null {
  if (tensor.dtype !== 'f32' || tensor.data.byteLength !== expectedElems * 4) return null;
  const view = new DataView(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength);
  const out = new Float32Array(expectedElems);
  for (let i = 0; i < expectedElems; i++) {
    const v = view.getFloat32(i * 4, true);
    if (!Number.isFinite(v)) { secureZero(out); return null; }
    out[i] = v;
  }
  return out;
}

export function allFiniteF32(arr: Float32Array): boolean {
  for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i]!)) return false;
  return true;
}

export async function verifyDisaggTrainGates(
  manifest: ForgeJobManifest,
  unpacked: UnpackedForgeArtifact,
  ctx?: DisaggTrainVerifyContext,
): Promise<GatePass | GateFailure> {
  const spec = manifest.slotSpec as DisaggTrainSlotSpec;
  const frameTensor = findTensor(unpacked, 'grad_frame');
  if (!frameTensor || frameTensor.dtype !== 'u8' || frameTensor.shape.length !== 1) {
    return gateFail('gate2', 'InvalidTensorLayout', 'Missing u8 1D grad_frame tensor');
  }
  let decoded: DecodedPseudoGradient;
  try {
    decoded = decodePseudoGradient(frameTensor.data, { expectedTotalParams: spec.totalParams });
  } catch (err) {
    return gateFail('gate2', err instanceof ForgeError ? err.code : 'InvalidInput', sanitizeErrorMessage(err));
  }
  let passed = false;
  try {
    if (decoded.totalParams !== spec.totalParams) {
      return gateFail('gate2', 'LengthMismatch', `totalParams ${decoded.totalParams} !== ${spec.totalParams}`);
    }
    if (decoded.stepIndex !== unpacked.header.roundIndex) {
      return gateFail('gate2', 'RoundOutOfBounds', `grad stepIndex ${decoded.stepIndex} !== roundIndex`);
    }
    if (decoded.innerSteps !== spec.innerSteps) {
      return gateFail('gate2', 'InvalidHeader', `innerSteps ${decoded.innerSteps} !== ${spec.innerSteps}`);
    }
    let sumSq = 0;
    for (let i = 0; i < decoded.values.length; i++) {
      const v = decoded.values[i]!;
      if (!Number.isFinite(v)) return gateFail('gate2', 'NonFiniteNumber', 'Non-finite gradient entry');
      sumSq += v * v;
    }
    const actualL2 = Math.sqrt(sumSq);
    const policy = manifest.verificationPolicy;
    if (!Number.isFinite(decoded.l2Norm) || !Number.isFinite(actualL2)) {
      return gateFail('gate2', 'NonFiniteNumber', 'Non-finite gradient L2 norm');
    }
    if (Math.abs(decoded.l2Norm - actualL2) > Math.max(1e-3, Math.max(actualL2, decoded.l2Norm) * 0.05)) {
      return gateFail('gate2', 'GradNormMismatch', 'Header l2Norm does not match decoded gradient L2 norm');
    }
    if (policy.minGradL2Norm !== undefined) {
      if (decoded.l2Norm < policy.minGradL2Norm || actualL2 < policy.minGradL2Norm * 0.98) {
        return gateFail('gate2', 'GradNormOutOfBounds', `grad L2 norm below minGradL2Norm ${policy.minGradL2Norm}`);
      }
    }
    if (policy.maxGradL2Norm !== undefined && (decoded.l2Norm > policy.maxGradL2Norm || actualL2 > policy.maxGradL2Norm * 1.02 + 1e-5)) {
      return gateFail('gate2', 'GradNormOutOfBounds', `grad l2Norm exceeds maxGradL2Norm ${policy.maxGradL2Norm}`);
    }

    const metrics: Record<string, number> = { l2Norm: decoded.l2Norm, decodedL2Norm: actualL2 };
    if (policy.requireHeldoutChallenge || ctx?.evaluateHeldoutLoss !== undefined) {
      if (!ctx?.evaluateHeldoutLoss || !(ctx.currentWeights instanceof Float32Array) || ctx.currentWeights.length !== spec.totalParams || !allFiniteF32(ctx.currentWeights)) {
        return gateFail('gate3', 'HeldoutChallengeMissing', 'currentWeights and evaluateHeldoutLoss required');
      }
      if (actualL2 <= 0) {
        return gateFail('gate3', 'GradNormOutOfBounds', 'Zero gradient cannot satisfy Gate 3 held-out loss check');
      }
      const step = ctx.probeStepSize ?? spec.outerLr;
      const maxDelta = ctx.maxAllowedLossDelta ?? 0;
      if (!Number.isFinite(step) || step <= 0 || !Number.isFinite(maxDelta)) {
        return gateFail('gate3', 'InvalidInput', 'Invalid probeStepSize or maxAllowedLossDelta');
      }
      const candidate = new Float32Array(spec.totalParams);
      try {
        let changed = 0;
        for (let i = 0; i < spec.totalParams; i++) {
          candidate[i] = ctx.currentWeights[i]! - step * decoded.values[i]!;
          if (candidate[i] !== ctx.currentWeights[i]) changed++;
        }
        if (!allFiniteF32(candidate)) {
          return gateFail('gate3', 'NonFiniteNumber', 'Candidate weights overflowed to non-finite f32');
        }
        if (changed === 0) {
          return gateFail('gate3', 'GradNormOutOfBounds', 'Gradient update is absorbed by float32 rounding (no-op step)');
        }
        let baseLoss: number;
        let candidateLoss: number;
        try {
          baseLoss = await ctx.evaluateHeldoutLoss(ctx.currentWeights);
          candidateLoss = await ctx.evaluateHeldoutLoss(candidate);
        } catch (err) {
          return gateFail('gate3', 'HeldoutLossFailed', sanitizeErrorMessage(err));
        }
        if (!Number.isFinite(baseLoss) || !Number.isFinite(candidateLoss)) {
          return gateFail('gate3', 'NonFiniteNumber', 'Held-out loss callback returned non-finite value');
        }
        const lossDelta = candidateLoss - baseLoss;
        metrics.baseLoss = baseLoss;
        metrics.candidateLoss = candidateLoss;
        metrics.lossDelta = lossDelta;
        if (lossDelta > maxDelta) {
          return gateFail('gate3', 'HeldoutLossFailed', `Held-out loss delta ${lossDelta} > ${maxDelta}`);
        }
      } finally {
        secureZero(candidate);
      }
    }
    passed = true;
    return { ok: true, metrics, decodedGradient: decoded };
  } finally {
    if (!passed) zeroizeDecodedGradient(decoded);
  }
}

export function verifyCalibStatsGate(
  manifest: ForgeJobManifest,
  unpacked: UnpackedForgeArtifact,
  ctx?: CalibStatsVerifyContext,
): GatePass | GateFailure {
  const symTol = ctx?.symmetryTolerance ?? 1e-4;
  if (!Number.isFinite(symTol) || symTol < 0) {
    return gateFail('gate2', 'InvalidInput', 'symmetryTolerance must be finite >= 0');
  }
  const spec = manifest.slotSpec as CalibStatsSlotSpec;
  const covTensor = findTensor(unpacked, 'covariance');
  if (!covTensor || covTensor.shape.length !== 2 || covTensor.shape[0] !== spec.hiddenDim || covTensor.shape[1] !== spec.hiddenDim) {
    return gateFail('gate2', 'CovarianceInvalid', 'Missing or shape-mismatched square covariance tensor');
  }
  const dim = spec.hiddenDim;
  const cov = readFloat32Tensor(covTensor, dim * dim);
  if (!cov) return gateFail('gate2', 'CovarianceInvalid', 'Covariance tensor contains non-finite f32');
  try {
    let trace = 0, maxDiag = 0;
    for (let i = 0; i < dim; i++) {
      const d = cov[i * dim + i]!;
      if (d < 0) return gateFail('gate2', 'CovarianceInvalid', `Negative covariance diagonal at ${i}`);
      trace += d;
      if (d > maxDiag) maxDiag = d;
    }
    if (!Number.isFinite(trace) || trace <= 0) {
      return gateFail('gate2', 'CovarianceInvalid', 'Covariance trace must be finite and positive');
    }
    let maxAsymmetry = 0;
    for (let i = 0; i < dim; i++) {
      const cii = cov[i * dim + i]!;
      for (let j = i + 1; j < dim; j++) {
        const cjj = cov[j * dim + j]!;
        const cij = cov[i * dim + j]!;
        const cji = cov[j * dim + i]!;
        const geom = Math.sqrt(cii * cjj);
        const diff = Math.abs(cij - cji);
        if (diff > maxAsymmetry) maxAsymmetry = diff;
        const pairSymTol = symTol * (1 + geom);
        if (!Number.isFinite(diff) || diff > pairSymTol) {
          return gateFail('gate2', 'CovarianceInvalid', `Covariance asymmetry ${diff} > ${pairSymTol}`);
        }
        const csBound = geom + symTol * (1 + Math.max(cii, cjj));
        if (Math.abs(cij) > csBound || Math.abs(cji) > csBound) {
          return gateFail('gate2', 'CovarianceInvalid', `Covariance (${i},${j}) violates Cauchy-Schwarz bound`);
        }
      }
    }
    if (dim >= 3) {
      const probe = new Int8Array(dim);
      const qTol = Math.max(1e-6, symTol) * trace * dim;
      const fillProbe = (kind: number): void => {
        const half = dim >> 1;
        for (let i = 0; i < dim; i++) {
          switch (kind) {
            case 0: probe[i] = 1; break;
            case 1: probe[i] = (i & 1) === 0 ? 1 : -1; break;
            case 2: probe[i] = i < half ? 1 : -1; break;
            case 3: probe[i] = ((i >> 1) & 1) === 0 ? 1 : -1; break;
            case 4: probe[i] = i % 3 === 0 ? 1 : -1; break;
            case 5: probe[i] = i % 3 === 1 ? 1 : -1; break;
            case 6: probe[i] = i % 3 === 2 ? 1 : -1; break;
            case 7: probe[i] = ((i >> 2) & 1) === 0 ? 1 : -1; break;
            case 8: probe[i] = ((Math.imul(i + 1, 2654435761) >>> 24) & 1) === 0 ? 1 : -1; break;
            default: probe[i] = ((Math.imul(i + 1, 2246822519) >>> 23) & 1) === 0 ? 1 : -1; break;
          }
        }
      };
      try {
        for (let kind = 0; kind < 10; kind++) {
          fillProbe(kind);
          let quad = 0;
          for (let i = 0; i < dim; i++) {
            const vi = probe[i]!;
            const rowOff = i * dim;
            quad += cov[rowOff + i]!;
            for (let j = i + 1; j < dim; j++) {
              quad += (cov[rowOff + j]! + cov[j * dim + i]!) * vi * probe[j]!;
            }
          }
          if (!Number.isFinite(quad) || quad < -qTol) {
            return gateFail('gate2', 'CovarianceInvalid', 'Covariance matrix failed PSD quadratic-form probe');
          }
        }
      } finally {
        secureZero(probe);
      }
    }
    return { ok: true, metrics: { hiddenDim: dim, trace, maxDiag, maxAsymmetry } };
  } finally {
    secureZero(cov);
  }
}

export function verifySyntheticBatchGate(
  manifest: ForgeJobManifest,
  manifestHash: string,
  unpacked: UnpackedForgeArtifact,
  ctx?: SyntheticBatchVerifyContext,
): GatePass | GateFailure {
  const spec = manifest.slotSpec as SyntheticBatchSlotSpec;
  const outTensor = findTensor(unpacked, 'outputs');
  if (!outTensor || (outTensor.dtype !== 'u32' && outTensor.dtype !== 'i32')) {
    return gateFail('gate2', 'SyntheticBatchInvalid', 'Missing or invalid outputs tensor (must be u32 or i32)');
  }
  const maxBatchTokens = spec.promptsPerBatch * spec.maxTokensPerPrompt;
  const elemCount = outTensor.byteLength / 4;
  if (!Number.isSafeInteger(elemCount) || elemCount < 1 || elemCount > maxBatchTokens) {
    return gateFail('gate2', 'SyntheticBatchInvalid', `outputs element count ${elemCount} outside [1, ${maxBatchTokens}]`);
  }
  const minPrompt = ctx?.minPromptTokens ?? 1;
  const maxPrompt = ctx?.maxPromptTokens ?? maxBatchTokens;
  const minComp = ctx?.minCompletionTokens ?? 1;
  const h = unpacked.header;
  if (h.promptTokens < minPrompt || h.promptTokens > maxPrompt) {
    return gateFail('gate2', 'SyntheticBatchInvalid', `promptTokens ${h.promptTokens} outside [${minPrompt}, ${maxPrompt}]`);
  }
  if (h.completionTokens < minComp || h.completionTokens > maxBatchTokens) {
    return gateFail('gate2', 'SyntheticBatchInvalid', `completionTokens ${h.completionTokens} outside [${minComp}, ${maxBatchTokens}]`);
  }
  if (h.topkLogitSha256 === ZERO_TOPK_HEX) {
    return gateFail('gate2', 'SyntheticBatchInvalid', 'topkLogitSha256 must be non-zero for synthetic_batch');
  }
  let expectedSeed: Uint8Array;
  if (ctx?.expectedSeedCommitmentHex !== undefined) {
    if (!isLowerHex(ctx.expectedSeedCommitmentHex, 64)) {
      return gateFail('gate2', 'InvalidInput', 'expectedSeedCommitmentHex must be 64-char lowercase hex');
    }
    expectedSeed = new Uint8Array(Buffer.from(ctx.expectedSeedCommitmentHex, 'hex'));
  } else {
    expectedSeed = computeSyntheticSeedCommitment(spec.seedPrefixHex, manifestHash, h.roundIndex, h.slotIndex);
  }
  const seedTensor = findTensor(unpacked, 'seed_commitment');
  if (!seedTensor || seedTensor.dtype !== 'u8' || seedTensor.byteLength !== 32 || !timingSafeEqual(seedTensor.data, expectedSeed)) {
    return gateFail('gate2', 'SyntheticBatchInvalid', 'Missing or mismatched 32-byte seed_commitment tensor');
  }
  return { ok: true, metrics: { outputBytes: outTensor.byteLength, promptTokens: h.promptTokens, completionTokens: h.completionTokens } };
}
