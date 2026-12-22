import { createHash, randomBytes } from 'node:crypto';
import {
  hashTopkLogits,
  isLowerHex,
  parseP256PublicKey,
  verifyOwnerOnlySocket,
  zeroize,
} from '@tensorfold/core';
import type { ForgeArtifactTensorInput } from './artifact-format.js';
import { computeTensorByteLength } from './artifact-schema.js';
import type { ForgeRoundCheckpoint } from './coordinator.js';
import { TF_GRAD_MODE, decodePseudoGradient, encodePseudoGradient } from './grad-codec.js';
import type { DisaggTrainSlotSpec } from './manifest.js';
import {
  NATIVE_EXECUTION_BINDING_DOMAIN,
  computeNativeExecutionBindingHex,
  decodeBase64Strict,
  parseEngineMetrics,
  sendUnixExecutePost,
  verifyOptionalEngineWitness,
  type NativeExecutionBindingInput,
  type NativeExecutionBindingTensorInput,
} from './native-executor-ipc.js';
import {
  FORGE_MAX_FRAME_BYTES,
  ForgeError,
  isForgeBackendKind,
  isForgeDtype,
  parseJsonStrict,
  type ForgeBackendKind,
} from './types.js';
import { signAndPackForgeArtifact } from './verifier.js';
import { zeroizeDecodedGradient } from './verifier-workloads.js';
import {
  buildCanonicalForgeWitnessPath,
  type ForgeBackendExecutor,
  type ForgeExecuteContext,
  type ForgeExecutionOutput,
} from './worker-executors.js';

export {
  NATIVE_EXECUTION_BINDING_DOMAIN,
  computeNativeExecutionBindingHex,
  type NativeExecutionBindingInput,
  type NativeExecutionBindingTensorInput,
};

export type ForgeWorkloadExecutor = ForgeBackendExecutor;

export interface NativeTensorFoldExecutorOptions {
  readonly socketPath: string;
  readonly backend: ForgeBackendKind;
  readonly apiKey?: string;
  readonly timeoutMs?: number;
  readonly maxResponseBytes?: number;
  readonly requireEngineWitnessReceipt?: boolean;
  readonly expectedEnginePubKeyHex?: string;
}

const DEFAULT_NATIVE_TIMEOUT_MS = 120_000;

interface ExtractedResponseTensors {
  readonly tensors: ForgeArtifactTensorInput[];
  readonly bindingOutput: Pick<NativeExecutionBindingInput, 'deltaF32Sha256' | 'tensors'>;
}

function validateTensorNumericValues(name: string, dtype: string, data: Uint8Array): void {
  if (dtype === 'f32') {
    const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < data.byteLength; i += 4) {
      if (!Number.isFinite(dv.getFloat32(i, true))) {
        throw new ForgeError('NonFiniteNumber', `Native engine tensor ${name} contains non-finite float32`);
      }
    }
  } else if (dtype === 'bf16') {
    const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < data.byteLength; i += 2) {
      if ((dv.getUint16(i, true) & 0x7f80) === 0x7f80) {
        throw new ForgeError('NonFiniteNumber', `Native engine tensor ${name} contains non-finite bf16`);
      }
    }
  }
}

function validateDisaggTrainGradFrame(ctx: ForgeExecuteContext, tensors: readonly ForgeArtifactTensorInput[]): void {
  const spec = ctx.manifest.slotSpec as DisaggTrainSlotSpec;
  const gradTensor = tensors.find((t) => t.name === 'grad_frame');
  if (!gradTensor || gradTensor.dtype !== 'u8' || gradTensor.shape.length !== 1) {
    throw new ForgeError('InvalidTensorLayout', 'disagg_train native response requires a 1D u8 grad_frame tensor');
  }
  const decoded = decodePseudoGradient(gradTensor.data, { expectedTotalParams: spec.totalParams });
  try {
    if (decoded.stepIndex !== ctx.lease.roundIndex) {
      throw new ForgeError('InvalidHeader', 'grad_frame stepIndex does not match lease roundIndex');
    }
    if (decoded.innerSteps !== spec.innerSteps) {
      throw new ForgeError('InvalidHeader', 'grad_frame innerSteps does not match manifest slotSpec');
    }
    for (let i = 0; i < decoded.values.length; i++) {
      if (!Number.isFinite(decoded.values[i]!)) {
        throw new ForgeError('NonFiniteNumber', 'Decoded grad_frame contains non-finite gradient value');
      }
    }
  } finally {
    zeroizeDecodedGradient(decoded);
  }
}

function extractResponseTensors(
  ctx: ForgeExecuteContext,
  resp: Record<string, unknown>,
  toZero: ArrayBufferView[],
): ExtractedResponseTensors {
  if (resp.deltaF32Base64 !== undefined && resp.tensors !== undefined) {
    throw new ForgeError('InvalidInput', 'Native engine response cannot contain both deltaF32Base64 and tensors');
  }
  const tensors: ForgeArtifactTensorInput[] = [];
  if (resp.deltaF32Base64 !== undefined) {
    const rawDelta = decodeBase64Strict(resp.deltaF32Base64, 'deltaF32Base64', FORGE_MAX_FRAME_BYTES);
    toZero.push(rawDelta);
    if (rawDelta.byteLength === 0 || rawDelta.byteLength % 4 !== 0) {
      throw new ForgeError('InvalidInput', 'deltaF32Base64 byteLength must be a positive multiple of 4');
    }
    const paramCount = rawDelta.byteLength / 4;
    if (ctx.manifest.workloadKind === 'disagg_train') {
      const spec = ctx.manifest.slotSpec as DisaggTrainSlotSpec;
      if (paramCount !== spec.totalParams) {
        throw new ForgeError('LengthMismatch', `deltaF32 length ${paramCount} does not match totalParams ${spec.totalParams}`);
      }
    }
    const deltaF32 = new Float32Array(paramCount);
    toZero.push(deltaF32);
    const dv = new DataView(rawDelta.buffer, rawDelta.byteOffset, rawDelta.byteLength);
    for (let i = 0; i < paramCount; i++) {
      const v = dv.getFloat32(i * 4, true);
      if (!Number.isFinite(v)) throw new ForgeError('NonFiniteNumber', 'Native engine delta contains non-finite float32');
      deltaF32[i] = v;
    }
    const deltaF32Sha256 = createHash('sha256').update(rawDelta).digest('hex');
    if (ctx.manifest.workloadKind === 'disagg_train') {
      const spec = ctx.manifest.slotSpec as DisaggTrainSlotSpec;
      const frame = encodePseudoGradient({
        values: deltaF32, mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
        stepIndex: ctx.lease.roundIndex, innerSteps: spec.innerSteps,
      });
      toZero.push(frame);
      tensors.push({ name: 'grad_frame', dtype: 'u8', shape: [frame.byteLength], data: frame });
    } else {
      const copy = new Uint8Array(deltaF32.buffer).slice();
      toZero.push(copy);
      tensors.push({ name: 'delta', dtype: 'f32', shape: [paramCount], data: copy });
    }
    return { tensors, bindingOutput: { deltaF32Sha256 } };
  }
  if (Array.isArray(resp.tensors) && resp.tensors.length > 0) {
    const bindingTensors: NativeExecutionBindingTensorInput[] = [];
    for (const rawT of resp.tensors) {
      if (!rawT || typeof rawT !== 'object' || Array.isArray(rawT)) throw new ForgeError('InvalidTensorLayout', 'Invalid engine tensor');
      const t = rawT as Record<string, unknown>;
      if (typeof t.name !== 'string' || t.name.length === 0 || !isForgeDtype(t.dtype) || !Array.isArray(t.shape)) {
        throw new ForgeError('InvalidTensorLayout', 'Malformed engine tensor metadata');
      }
      const expectedBytes = computeTensorByteLength(t.dtype, t.shape as number[]);
      const data = decodeBase64Strict(t.dataBase64, t.name, FORGE_MAX_FRAME_BYTES);
      toZero.push(data);
      if (data.byteLength !== expectedBytes) throw new ForgeError('LengthMismatch', `Tensor ${t.name} byteLength mismatch`);
      validateTensorNumericValues(t.name, t.dtype, data);
      const shape = [...(t.shape as number[])];
      tensors.push({ name: t.name, dtype: t.dtype, shape, data });
      bindingTensors.push({
        name: t.name,
        dtype: t.dtype,
        shape,
        sha256: createHash('sha256').update(data).digest('hex'),
      });
    }
    if (ctx.manifest.workloadKind === 'disagg_train') {
      validateDisaggTrainGradFrame(ctx, tensors);
    }
    return { tensors, bindingOutput: { tensors: bindingTensors } };
  }
  throw new ForgeError('InvalidInput', 'Native engine response missing deltaF32Base64 or tensors');
}

export function createNativeTensorFoldExecutor(options: NativeTensorFoldExecutorOptions): ForgeWorkloadExecutor {
  if (!options || typeof options !== 'object') throw new ForgeError('InvalidInput', 'Missing NativeTensorFoldExecutorOptions');
  if (typeof options.socketPath !== 'string' || options.socketPath.length === 0 || options.socketPath.includes('\0')) {
    throw new ForgeError('InvalidInput', 'socketPath must be a non-empty path without NUL bytes');
  }
  if (!isForgeBackendKind(options.backend)) throw new ForgeError('InvalidInput', `Unsupported backend: ${String(options.backend)}`);
  if (options.apiKey !== undefined) {
    if (
      typeof options.apiKey !== 'string'
      || options.apiKey.length === 0
      || options.apiKey !== options.apiKey.trim()
      || /[\x00-\x1f\x7f]/.test(options.apiKey)
    ) {
      throw new ForgeError('InvalidInput', 'apiKey must be a trimmed non-empty string without control characters');
    }
  }
  const timeoutMs = options.timeoutMs ?? DEFAULT_NATIVE_TIMEOUT_MS;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new ForgeError('InvalidInput', 'timeoutMs must be finite > 0');
  const defaultMaxResponseBytes = Math.ceil((FORGE_MAX_FRAME_BYTES * 4) / 3) + 64 * 1024;
  const maxResponseBytes = options.maxResponseBytes ?? defaultMaxResponseBytes;
  if (!Number.isSafeInteger(maxResponseBytes) || maxResponseBytes < 1024 || maxResponseBytes > FORGE_MAX_FRAME_BYTES * 2) {
    throw new ForgeError('InvalidInput', 'Invalid maxResponseBytes');
  }
  if (options.requireEngineWitnessReceipt !== undefined && typeof options.requireEngineWitnessReceipt !== 'boolean') {
    throw new ForgeError('InvalidInput', 'requireEngineWitnessReceipt must be a boolean');
  }
  if (options.expectedEnginePubKeyHex !== undefined) {
    if (typeof options.expectedEnginePubKeyHex !== 'string') {
      throw new ForgeError('InvalidInput', 'expectedEnginePubKeyHex must be a string');
    }
    try {
      parseP256PublicKey(options.expectedEnginePubKeyHex);
    } catch {
      throw new ForgeError('InvalidInput', 'Invalid P-256 expectedEnginePubKeyHex');
    }
  }
  const requireEngineWitnessReceipt =
    options.requireEngineWitnessReceipt === true || options.expectedEnginePubKeyHex !== undefined;

  return {
    backend: options.backend,
    isSimulated: false,
    async executeSlot(ctx: ForgeExecuteContext): Promise<ForgeExecutionOutput> {
      if (ctx.signal.aborted) throw new ForgeError('Timeout', 'Native execution aborted');
      await verifyOwnerOnlySocket(options.socketPath);
      if (ctx.signal.aborted) throw new ForgeError('Timeout', 'Native execution aborted');

      let ckpt: ForgeRoundCheckpoint | null = null;
      let reqBytes: Uint8Array | null = null;
      let resBytes: Uint8Array | null = null;
      const toZero: ArrayBufferView[] = [];
      try {
        if (ctx.manifest.workloadKind === 'disagg_train' && ctx.getRoundCheckpoint) {
          ckpt = await ctx.getRoundCheckpoint(ctx.lease.roundIndex);
        }
        const reqPayload: Record<string, unknown> = {
          version: 1,
          jobHash: ctx.lease.jobHash,
          jobId: ctx.manifest.jobId,
          modelId: ctx.manifest.modelId,
          modelCommitSha: ctx.manifest.modelCommitSha,
          weightsMerkleRoot: ctx.manifest.weightsMerkleRoot,
          workloadKind: ctx.manifest.workloadKind,
          backend: options.backend,
          slotIndex: ctx.lease.slotIndex,
          roundIndex: ctx.lease.roundIndex,
          slotSpec: ctx.manifest.slotSpec,
          effectiveMemBudgetMib: ctx.effectiveMemBudgetMib,
          ...(ckpt ? {
            checkpointSha256: ckpt.checkpointSha256,
            baseWeightsF32Base64: Buffer.from(ckpt.weights.buffer, ckpt.weights.byteOffset, ckpt.weights.byteLength).toString('base64'),
          } : ctx.lease.checkpointSha256 ? { checkpointSha256: ctx.lease.checkpointSha256 } : {}),
        };
        reqBytes = Buffer.from(JSON.stringify(reqPayload), 'utf8');
        resBytes = await sendUnixExecutePost(options.socketPath, reqBytes, maxResponseBytes, timeoutMs, ctx.signal, options.apiKey);
        const parsed = parseJsonStrict(Buffer.from(resBytes).toString('utf8'));
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new ForgeError('InvalidInput', 'Native engine response must be a JSON object');
        }
        const resp = parsed as Record<string, unknown>;
        if (requireEngineWitnessReceipt && resp.witness_receipt === undefined) {
          throw new ForgeError('InvalidWitness', 'Native engine response missing required witness_receipt');
        }
        const { tensors, bindingOutput } = extractResponseTensors(ctx, resp, toZero);
        const checkpointSha256 = ckpt ? ckpt.checkpointSha256 : ctx.lease.checkpointSha256;
        const expectedBindingHex = computeNativeExecutionBindingHex({
          jobHash: ctx.lease.jobHash,
          slotIndex: ctx.lease.slotIndex,
          roundIndex: ctx.lease.roundIndex,
          ...(checkpointSha256 !== undefined ? { checkpointSha256 } : {}),
          ...bindingOutput,
        });
        const witnessMeta = verifyOptionalEngineWitness(
          resp.witness_receipt, requireEngineWitnessReceipt, options.expectedEnginePubKeyHex, expectedBindingHex,
        );
        const witnessPath = buildCanonicalForgeWitnessPath(ctx.manifest, options.backend);
        const witnessDigestHex = witnessMeta.witnessHex ?? createHash('sha256')
          .update(`${ctx.manifest.modelId}:${ctx.manifest.modelCommitSha}:${options.backend}:${witnessPath}`, 'utf8')
          .digest('hex');
        const promptTokens = witnessMeta.promptTokens ?? (typeof resp.promptTokens === 'number' ? resp.promptTokens : 32);
        const completionTokens = witnessMeta.completionTokens ?? (typeof resp.completionTokens === 'number' ? resp.completionTokens : 16);
        const topkLogitSha256 = witnessMeta.topkLogitSha256 ?? (typeof resp.topkLogitSha256 === 'string' && isLowerHex(resp.topkLogitSha256, 64)
          ? resp.topkLogitSha256
          : hashTopkLogits([[{ tokenId: ctx.lease.slotIndex, logit: 1.0 }]]));
        const metrics = parseEngineMetrics(resp.metrics);

        const artifactBytes = signAndPackForgeArtifact(
          {
            jobHash: ctx.lease.jobHash,
            slotIndex: ctx.lease.slotIndex,
            roundIndex: ctx.lease.roundIndex,
            workloadKind: ctx.manifest.workloadKind,
            workerAnonId: ctx.workerAnonId,
            workerPayoutAddress: ctx.payoutAddress,
            backend: options.backend,
            nonceHex: randomBytes(16).toString('hex'),
            timestampMs: Date.now(),
            witnessPath,
            witnessDigestHex,
            witnessSigningPubKeyHex: ctx.witnessKeyPair.publicKeyHex,
            witnessInstanceHex: ctx.witnessInstanceHex,
            witnessEpoch: ctx.witnessEpoch,
            promptTokens,
            completionTokens,
            topkLogitSha256,
            ...(ctx.teeMeasurementSha256 !== undefined ? { teeMeasurementSha256: ctx.teeMeasurementSha256 } : {}),
            tensors,
            ...(metrics !== undefined ? { metrics } : {}),
          },
          ctx.witnessKeyPair,
        );
        return { artifactBytes };
      } finally {
        if (ckpt) zeroize(ckpt.weights);
        if (reqBytes) zeroize(reqBytes);
        if (resBytes) zeroize(resBytes);
        for (const buf of toZero) zeroize(buf);
      }
    },
  };
}
