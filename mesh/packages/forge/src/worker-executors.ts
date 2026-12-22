import { createHash, randomBytes } from 'node:crypto';
import { hashTopkLogits, signWitnessReceipt, type LogitEntry, type WitnessKeyPair } from '@tensorfold/core';
import {
  packForgeArtifact,
  unpackForgeArtifact,
  type ForgeArtifactHeader,
  type ForgeArtifactTensorInput,
  type UnpackedForgeArtifact,
} from './artifact-format.js';
import type { ForgeRoundCheckpoint, ForgeSlotLease } from './coordinator.js';
import { TF_GRAD_MODE, encodePseudoGradient } from './grad-codec.js';
import type {
  CalibStatsSlotSpec,
  DisaggTrainSlotSpec,
  ForgeJobManifest,
  QuantSliceSlotSpec,
  SyntheticBatchSlotSpec,
} from './manifest.js';
import { ForgeError, isForgeBackendKind, secureZero, type ForgeBackendKind } from './types.js';
import {
  FORGE_WITNESS_BINDING_DOMAIN,
  computeArtifactWitnessBinding,
  computeSyntheticSeedCommitment,
  normalizeModelWitnessSegment,
} from './verifier.js';

export const WORKER_WITNESS_BINDING_DOMAIN = FORGE_WITNESS_BINDING_DOMAIN;
const PLACEHOLDER_WITNESS_SIG = '0'.repeat(128);
const MAX_REF_CALIB_DIM = 128;
const MAX_REF_TRAIN_PARAMS = 65_536;
const MAX_REF_STEPS = 10_000;
const MAX_REF_STEP_DELAY_MS = 600_000;

export interface ForgeExecuteContext {
  readonly manifest: ForgeJobManifest;
  readonly lease: ForgeSlotLease;
  readonly backend: ForgeBackendKind;
  readonly workerAnonId: string;
  readonly payoutAddress: string;
  readonly witnessKeyPair: WitnessKeyPair;
  readonly witnessInstanceHex: string;
  readonly witnessEpoch: number;
  readonly teeMeasurementSha256?: string;
  readonly signal: AbortSignal;
  readonly effectiveMemBudgetMib: number;
  readonly getRoundCheckpoint?: (roundIndex?: number) => Promise<ForgeRoundCheckpoint | null>;
}

export interface ForgeExecutionOutput { readonly artifactBytes: Uint8Array; }

export interface ForgeBackendExecutor {
  readonly backend: ForgeBackendKind;
  readonly isSimulated?: boolean;
  executeSlot(ctx: ForgeExecuteContext): Promise<ForgeExecutionOutput>;
}

export interface ReferenceForgeExecutorOptions {
  readonly steps?: number;
  readonly stepDelayMs?: number;
  readonly onStep?: (stepIndex: number, ctx: ForgeExecuteContext) => void | Promise<void>;
  readonly buildBindingHex?: (header: Omit<ForgeArtifactHeader, 'witnessReceiptSigHex'>) => string;
}

interface WorkloadRunResult {
  readonly tensors: ForgeArtifactTensorInput[];
  readonly metrics: Record<string, number>;
  readonly promptTokens: number;
  readonly completionTokens: number;
  readonly topkLogitSha256: string;
}

export function buildCanonicalForgeWitnessPath(manifest: ForgeJobManifest, backend: ForgeBackendKind): string {
  const modelSeg = normalizeModelWitnessSegment(manifest.modelId);
  const quantSeg =
    manifest.workloadKind === 'quant_slice' ? 'q4_0'
      : manifest.workloadKind === 'calib_stats' ? 'bf16'
        : manifest.workloadKind === 'disagg_train' ? 'int8_blk64' : 'q8_0';
  return `${modelSeg}/${backend}/tp1/${quantSeg}/text`;
}

export function computeForgeWitnessBindingHex(
  header: Omit<ForgeArtifactHeader, 'witnessReceiptSigHex'> & { readonly witnessReceiptSigHex?: string },
): string {
  return computeArtifactWitnessBinding(header);
}

function makeSeededPrng(seedText: string): () => number {
  let state = createHash('sha256').update(seedText, 'utf8').digest().readUInt32LE(0) || 0x9e3779b9;
  return () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 0x1_0000_0000; };
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  if (signal.aborted) return Promise.reject(new ForgeError('ProbeError', 'Forge slot execution aborted'));
  return new Promise<void>((resolve, reject) => {
    const onAbort = (): void => { clearTimeout(t); reject(new ForgeError('ProbeError', 'Forge slot execution aborted')); };
    const t = setTimeout(() => { signal.removeEventListener('abort', onAbort); resolve(); }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

function runQuantSlice(ctx: ForgeExecuteContext): WorkloadRunResult {
  const spec = ctx.manifest.slotSpec as QuantSliceSlotSpec;
  const maxBits = Math.min(8, Math.max(...spec.targetBitWidths));
  const qMin = maxBits >= 8 ? -127 : -(1 << (maxBits - 1));
  const qMax = maxBits >= 8 ? 127 : (1 << (maxBits - 1)) - 1;
  const scaleDenom = Math.max(1, qMax);
  const groups = 8, groupSize = 32, total = groups * groupSize;
  const rand = makeSeededPrng(`quant|${ctx.lease.jobHash}|${ctx.lease.slotIndex}|${ctx.lease.roundIndex}`);
  const ref = new Float32Array(total), dequant = new Float32Array(total), scales = new Float32Array(groups), qweight = new Int8Array(total);
  try {
    let mseSum = 0, absSum = 0;
    for (let g = 0; g < groups; g++) {
      let maxAbs = 0;
      for (let i = 0; i < groupSize; i++) {
        const v = Math.fround((rand() * 2 - 1) * 1.5);
        ref[g * groupSize + i] = v;
        if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
      }
      const scale = Math.fround(maxAbs > 0 ? maxAbs / scaleDenom : 1);
      scales[g] = scale;
      for (let i = 0; i < groupSize; i++) {
        const idx = g * groupSize + i;
        const q = Math.max(qMin, Math.min(qMax, Math.round(ref[idx]! / scale)));
        qweight[idx] = q;
        const dq = Math.fround(q * scale);
        dequant[idx] = dq;
        const diff = ref[idx]! - dq;
        mseSum += diff * diff;
        absSum += Math.abs(diff);
      }
    }
    const proxyErr = Math.round((mseSum / total) * 1e6) / 1e6;
    const plainErr = Math.round((absSum / total) * 1e6) / 1e6;
    return {
      tensors: [
        { name: 'weights', dtype: 'f32', shape: [groups, groupSize], data: new Uint8Array(dequant.buffer).slice() },
        { name: 'scales', dtype: 'f32', shape: [groups], data: new Uint8Array(scales.buffer).slice() },
        { name: 'qweight', dtype: 'i8', shape: [groups, groupSize], data: new Uint8Array(qweight.buffer).slice() },
      ],
      metrics: { proxy_err: proxyErr, plain_err: plainErr, heldout_err: plainErr },
      promptTokens: 64, completionTokens: 32,
      topkLogitSha256: hashTopkLogits([[{ tokenId: ctx.lease.slotIndex, logit: 2.0 }]]),
    };
  } finally { secureZero(ref); secureZero(dequant); secureZero(scales); secureZero(qweight); }
}

function runCalibStats(ctx: ForgeExecuteContext): WorkloadRunResult {
  const spec = ctx.manifest.slotSpec as CalibStatsSlotSpec;
  if (spec.hiddenDim > MAX_REF_CALIB_DIM) {
    throw new ForgeError('InvalidInput', `Reference calib_stats executor supports hiddenDim <= ${MAX_REF_CALIB_DIM}`);
  }
  const dim = spec.hiddenDim, samples = Math.min(spec.sampleCount, 32);
  const rand = makeSeededPrng(`calib|${ctx.lease.jobHash}|${ctx.lease.slotIndex}`);
  const acts = new Float32Array(dim), cov = new Float32Array(dim * dim), mean = new Float32Array(dim);
  try {
    for (let s = 0; s < samples; s++) {
      for (let d = 0; d < dim; d++) { acts[d] = Math.fround((rand() * 2 - 1) * 0.8); mean[d] = mean[d]! + acts[d]!; }
      for (let i = 0; i < dim; i++) {
        const ai = acts[i]!;
        for (let j = i; j < dim; j++) cov[i * dim + j] = cov[i * dim + j]! + ai * acts[j]!;
      }
    }
    let trace = 0;
    for (let i = 0; i < dim; i++) {
      mean[i] = Math.fround(mean[i]! / samples);
      for (let j = i; j < dim; j++) {
        const val = Math.fround(cov[i * dim + j]! / samples);
        cov[i * dim + j] = val;
        cov[j * dim + i] = val;
      }
      trace += cov[i * dim + i]!;
    }
    return {
      tensors: [
        { name: 'covariance', dtype: 'f32', shape: [dim, dim], data: new Uint8Array(cov.buffer).slice() },
        { name: 'calib.mean', dtype: 'f32', shape: [dim], data: new Uint8Array(mean.buffer).slice() },
      ],
      metrics: { sample_count: samples, hidden_dim: dim, trace: Math.round(trace * 1e6) / 1e6 },
      promptTokens: samples * 8, completionTokens: 0,
      topkLogitSha256: hashTopkLogits([[{ tokenId: ctx.lease.slotIndex, logit: 1.5 }]]),
    };
  } finally { secureZero(acts); secureZero(cov); secureZero(mean); }
}

function runDisaggTrain(ctx: ForgeExecuteContext): WorkloadRunResult {
  const spec = ctx.manifest.slotSpec as DisaggTrainSlotSpec;
  if (spec.totalParams > MAX_REF_TRAIN_PARAMS) {
    throw new ForgeError('InvalidInput', `Reference disagg_train executor supports totalParams <= ${MAX_REF_TRAIN_PARAMS}`);
  }
  const paramCount = spec.totalParams;
  const rand = makeSeededPrng(`train|${ctx.lease.jobHash}|${ctx.lease.roundIndex}|${ctx.lease.slotIndex}`);
  const grads = new Float32Array(paramCount);
  try {
    let sumSq = 0;
    for (let i = 0; i < paramCount; i++) { const g = Math.fround((rand() * 2 - 1) * 0.25); grads[i] = g; sumSq += g * g; }
    const frame = encodePseudoGradient({
      values: grads, mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: ctx.lease.roundIndex, innerSteps: spec.innerSteps,
    });
    return {
      tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [frame.byteLength], data: frame }],
      metrics: { grad_l2_norm: Math.round(Math.sqrt(sumSq) * 1e6) / 1e6, inner_steps: spec.innerSteps, total_params: paramCount },
      promptTokens: spec.innerSteps * 32, completionTokens: spec.innerSteps * 16,
      topkLogitSha256: hashTopkLogits([[{ tokenId: ctx.lease.roundIndex, logit: 2.5 }]]),
    };
  } finally { secureZero(grads); }
}

function runSyntheticBatch(ctx: ForgeExecuteContext): WorkloadRunResult {
  const spec = ctx.manifest.slotSpec as SyntheticBatchSlotSpec;
  const prompts = Math.min(spec.promptsPerBatch, 16), tokensPerPrompt = Math.min(spec.maxTokensPerPrompt, 32);
  const totalTokens = prompts * tokensPerPrompt;
  const rand = makeSeededPrng(`synth|${spec.seedPrefixHex}|${ctx.lease.jobHash}|${ctx.lease.slotIndex}`);
  const tokenIds = new Uint32Array(totalTokens);
  const seedCommitment = computeSyntheticSeedCommitment(
    spec.seedPrefixHex,
    ctx.lease.jobHash,
    ctx.lease.roundIndex,
    ctx.lease.slotIndex,
  );
  const logitSteps: LogitEntry[][] = [];
  try {
    for (let i = 0; i < totalTokens; i++) {
      const tok = Math.floor(rand() * 32_000);
      tokenIds[i] = tok;
      if (i < 4) logitSteps.push([{ tokenId: tok, logit: Math.fround(3.5 + rand()) }, { tokenId: (tok + 1) % 32_000, logit: Math.fround(1.2 + rand()) }]);
    }
    const maxBudget = spec.promptsPerBatch * spec.maxTokensPerPrompt;
    return {
      tensors: [
        { name: 'outputs', dtype: 'u32', shape: [prompts, tokensPerPrompt], data: new Uint8Array(tokenIds.buffer).slice() },
        { name: 'seed_commitment', dtype: 'u8', shape: [32], data: seedCommitment },
      ],
      metrics: { prompts, tokens: totalTokens },
      promptTokens: Math.min(prompts * 4, maxBudget), completionTokens: totalTokens,
      topkLogitSha256: hashTopkLogits(logitSteps),
    };
  } finally { secureZero(tokenIds); }
}

export function createReferenceForgeExecutor(
  backend: ForgeBackendKind,
  options: ReferenceForgeExecutorOptions = {},
): ForgeBackendExecutor {
  if (!isForgeBackendKind(backend)) throw new ForgeError('InvalidInput', `Invalid backend: ${String(backend)}`);
  const steps = options.steps ?? 1, stepDelayMs = options.stepDelayMs ?? 0;
  if (!Number.isSafeInteger(steps) || steps < 1 || steps > MAX_REF_STEPS) {
    throw new ForgeError('InvalidInput', `steps must be an integer in [1, ${MAX_REF_STEPS}]`);
  }
  if (!Number.isSafeInteger(stepDelayMs) || stepDelayMs < 0 || stepDelayMs > MAX_REF_STEP_DELAY_MS) {
    throw new ForgeError('InvalidInput', `stepDelayMs must be an integer in [0, ${MAX_REF_STEP_DELAY_MS}]`);
  }

  return {
    backend,
    isSimulated: true,
    async executeSlot(ctx: ForgeExecuteContext): Promise<ForgeExecutionOutput> {
      for (let s = 0; s < steps; s++) {
        if (ctx.signal.aborted) throw new ForgeError('ProbeError', 'Forge slot execution aborted');
        if (options.onStep) await options.onStep(s, ctx);
        if (stepDelayMs > 0) await sleepAbortable(stepDelayMs, ctx.signal);
      }
      if (ctx.signal.aborted) throw new ForgeError('ProbeError', 'Forge slot execution aborted');

      const res =
        ctx.manifest.workloadKind === 'quant_slice' ? runQuantSlice(ctx)
          : ctx.manifest.workloadKind === 'calib_stats' ? runCalibStats(ctx)
            : ctx.manifest.workloadKind === 'disagg_train' ? runDisaggTrain(ctx) : runSyntheticBatch(ctx);

      let draft: Uint8Array | undefined;
      let unpackedDraft: UnpackedForgeArtifact | undefined;
      try {
        const nonceHex = randomBytes(16).toString('hex');
        const witnessPath = buildCanonicalForgeWitnessPath(ctx.manifest, backend);
        const witnessDigestHex = createHash('sha256')
          .update(`${ctx.manifest.modelId}:${ctx.manifest.modelCommitSha}:${backend}:${witnessPath}`, 'utf8').digest('hex');
        const unsignedBase = {
          jobHash: ctx.lease.jobHash, slotIndex: ctx.lease.slotIndex, roundIndex: ctx.lease.roundIndex,
          workloadKind: ctx.manifest.workloadKind, workerAnonId: ctx.workerAnonId,
          workerPayoutAddress: ctx.payoutAddress, backend, nonceHex, timestampMs: Date.now(),
          witnessPath, witnessDigestHex, witnessSigningPubKeyHex: ctx.witnessKeyPair.publicKeyHex,
          witnessInstanceHex: ctx.witnessInstanceHex, witnessEpoch: ctx.witnessEpoch,
          promptTokens: res.promptTokens, completionTokens: res.completionTokens,
          topkLogitSha256: res.topkLogitSha256,
          ...(ctx.teeMeasurementSha256 !== undefined ? { teeMeasurementSha256: ctx.teeMeasurementSha256 } : {}),
          tensors: res.tensors, metrics: res.metrics,
        };
        draft = packForgeArtifact({ ...unsignedBase, witnessReceiptSigHex: PLACEHOLDER_WITNESS_SIG });
        unpackedDraft = unpackForgeArtifact(draft);
        const { header } = unpackedDraft;
        const bindingHex = options.buildBindingHex ? options.buildBindingHex(header) : computeForgeWitnessBindingHex(header);
        const witnessReceiptSigHex = signWitnessReceipt(ctx.witnessKeyPair, {
          witnessHex: witnessDigestHex, bindingHex, promptTokens: res.promptTokens,
          completionTokens: res.completionTokens, topkLogitSha256: res.topkLogitSha256,
          instanceHex: ctx.witnessInstanceHex, epoch: ctx.witnessEpoch,
        });
        return { artifactBytes: packForgeArtifact({ ...unsignedBase, witnessReceiptSigHex }) };
      } finally {
        if (draft) secureZero(draft);
        if (unpackedDraft) {
          for (const t of unpackedDraft.tensors) secureZero(t.data);
        }
        for (const t of res.tensors) secureZero(t.data);
      }
    },
  };
}
