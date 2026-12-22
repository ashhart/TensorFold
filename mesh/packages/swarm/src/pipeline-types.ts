import type { ActivationFrame, ShadowLogitComparisonResult } from '@tensorfold/core';
import type { ActivationRing } from './activation-ring.js';
import type { HopResult } from './transport.js';

export const DEFAULT_HOP_TIMEOUT_MS = 500;
export const DEFAULT_WAVE_SIZE = 4;
export const DEFAULT_SHADOW_SAMPLE_RATE = 0.1;
export const DEFAULT_SHADOW_MAX_ABS_DIFF = 0.15;
export const DEFAULT_SHADOW_MIN_COSINE = 0.995;
export const DEFAULT_MAX_FAILOVERS_PER_CIRCUIT = 3;
export const DEFAULT_MAX_IN_FLIGHT_SHADOWS = 4;
export const DEFAULT_MAX_NEAR_TIE_LOSSES = 3;

export type SwarmPipelineErrorCode =
  | 'InvalidConfig'
  | 'InvalidRequest'
  | 'Aborted'
  | 'FailoverBudgetExhausted'
  | 'NoReplacementPeer'
  | 'ReplayHistoryUnavailable'
  | 'ShadowViolation'
  | 'ShadowVerificationFailed'
  | 'HopFailed';

export class SwarmPipelineError extends Error {
  readonly code: SwarmPipelineErrorCode;
  readonly shadowViolation?: SwarmShadowViolation;
  constructor(code: SwarmPipelineErrorCode, message: string, shadowViolation?: SwarmShadowViolation) {
    super(message);
    this.name = 'SwarmPipelineError';
    this.code = code;
    this.shadowViolation = shadowViolation;
  }
}

export interface SwarmPipelineConfig {
  readonly hopTimeoutMs?: number;
  readonly waveSize?: number;
  readonly shadowSampleRate?: number;
  readonly shadowMaxAbsDiff?: number;
  readonly shadowMinCosine?: number;
  readonly maxFailoversPerCircuit?: number;
  readonly ringMaxFrames?: number;
  readonly ringMaxBytes?: number;
  readonly requireWitnessReceipts?: boolean;
  readonly abortOnShadowViolation?: boolean;
  readonly allowUnverifiedTwoPartyFailover?: boolean;
  readonly asyncShadowVerification?: boolean;
  readonly maxInFlightShadows?: number;
  readonly maxNearTieLosses?: number;
  readonly probeRate?: number;
  readonly rng?: () => number;
  readonly nowMs?: () => number;
  readonly onRingCreated?: (ring: ActivationRing) => void;
}

export interface SwarmTokenEvent {
  readonly waveIndex: number;
  readonly tokenIndex: number;
  readonly stagePeerId: string;
}

export interface SwarmFailoverRecord {
  readonly waveIndex: number;
  readonly stageIndex: number;
  readonly failedPeerId: string;
  readonly replacementPeerId: string;
  readonly replayedFrames: number;
  readonly recoveryMs: number;
  readonly reason: string;
}

export type ShadowDisputeVerdict =
  | 'primary_faulty'
  | 'shadow_faulty'
  | 'three_way_divergence'
  | 'two_party_standoff';

export interface SwarmShadowViolation {
  readonly waveIndex: number;
  readonly stageIndex: number;
  readonly peerId: string;
  readonly primaryPeerId?: string;
  readonly shadowPeerId: string;
  readonly tieBreakerPeerId?: string;
  readonly verdict?: ShadowDisputeVerdict;
  readonly cosineSimilarity: number;
  readonly maxAbsDiff: number;
  readonly reason: string;
}

export type SwarmPipelineEvent =
  | { readonly type: 'failover'; readonly detail: SwarmFailoverRecord }
  | { readonly type: 'shadow_violation'; readonly detail: SwarmShadowViolation };

export interface SwarmInferenceRequest {
  readonly circuitId?: Uint8Array;
  readonly initialActivations: Float32Array;
  readonly promptTokens: number;
  readonly maxTokens: number;
  readonly waveSize?: number;
  readonly signal?: AbortSignal;
  readonly onToken?: (token: string, meta: SwarmTokenEvent) => void | Promise<void>;
  readonly onEvent?: (event: SwarmPipelineEvent) => void;
  readonly treeMaskForWave?: (waveIndex: number, seqLen: number) => Uint8Array | undefined;
  readonly nextWaveInput?: (
    lastOutputActivations: Float32Array,
    emittedTokens: readonly string[],
    waveIndex: number,
    nextSeqLen: number,
    dModel: number,
  ) => Float32Array;
}

export interface SwarmPipelineResult {
  readonly circuitIdHex: string;
  readonly manifestHash: string;
  readonly tokens: readonly string[];
  readonly wavesExecuted: number;
  readonly failovers: readonly SwarmFailoverRecord[];
  readonly shadowChecksPassed: number;
  readonly shadowViolations: readonly SwarmShadowViolation[];
  readonly witnessReceiptsVerified: number;
  readonly activePeerIdsByStage: readonly string[];
  readonly ringZeroized: boolean;
}

export interface HopOutputComparisonResult extends ShadowLogitComparisonResult {
  readonly nearTie?: boolean;
}

export interface VerifiedHopExecution {
  readonly result: HopResult;
  readonly decoded: ActivationFrame;
  readonly witnessVerified: boolean;
  readonly hopMs: number;
}

export function buildDefaultNextWaveInput(lastOut: Float32Array, nextSeqLen: number, dModel: number): Float32Array {
  const out = new Float32Array(nextSeqLen * dModel);
  const availRows = Math.max(1, Math.floor(lastOut.length / dModel));
  for (let r = 0; r < nextSeqLen; r++) {
    const srcRow = Math.min(availRows - 1, Math.max(0, availRows - nextSeqLen + r));
    out.set(lastOut.subarray(srcRow * dModel, (srcRow + 1) * dModel), r * dModel);
  }
  return out;
}

export interface ResolvedPipelineConfig {
  readonly hopTimeoutMs: number;
  readonly waveSize: number;
  readonly shadowSampleRate: number;
  readonly shadowMaxAbsDiff: number;
  readonly shadowMinCosine: number;
  readonly maxFailovers: number;
  readonly ringMaxFrames?: number;
  readonly ringMaxBytes?: number;
  readonly requireWitnessReceipts: boolean;
  readonly abortOnShadowViolation: boolean;
  readonly allowUnverifiedTwoPartyFailover: boolean;
  readonly asyncShadowVerification: boolean;
  readonly maxInFlightShadows: number;
  readonly maxNearTieLosses: number;
  readonly probeRate?: number;
  readonly rng: () => number;
  readonly nowMs: () => number;
  readonly onRingCreated?: (ring: ActivationRing) => void;
}

export function resolvePipelineConfig(config: SwarmPipelineConfig): ResolvedPipelineConfig {
  const resolved: ResolvedPipelineConfig = {
    hopTimeoutMs: config.hopTimeoutMs ?? DEFAULT_HOP_TIMEOUT_MS,
    waveSize: config.waveSize ?? DEFAULT_WAVE_SIZE,
    shadowSampleRate: config.shadowSampleRate ?? DEFAULT_SHADOW_SAMPLE_RATE,
    shadowMaxAbsDiff: config.shadowMaxAbsDiff ?? DEFAULT_SHADOW_MAX_ABS_DIFF,
    shadowMinCosine: config.shadowMinCosine ?? DEFAULT_SHADOW_MIN_COSINE,
    maxFailovers: config.maxFailoversPerCircuit ?? DEFAULT_MAX_FAILOVERS_PER_CIRCUIT,
    ringMaxFrames: config.ringMaxFrames,
    ringMaxBytes: config.ringMaxBytes,
    requireWitnessReceipts: config.requireWitnessReceipts ?? false,
    abortOnShadowViolation: config.abortOnShadowViolation ?? true,
    allowUnverifiedTwoPartyFailover: config.allowUnverifiedTwoPartyFailover ?? false,
    asyncShadowVerification: config.asyncShadowVerification ?? false,
    maxInFlightShadows: config.maxInFlightShadows ?? DEFAULT_MAX_IN_FLIGHT_SHADOWS,
    maxNearTieLosses: config.maxNearTieLosses ?? DEFAULT_MAX_NEAR_TIE_LOSSES,
    probeRate: config.probeRate,
    rng: config.rng ?? Math.random,
    nowMs: config.nowMs ?? Date.now,
    onRingCreated: config.onRingCreated,
  };
  validatePipelineConfigValues(resolved);
  return resolved;
}

export function validatePipelineConfigValues(
  params: Pick<
    ResolvedPipelineConfig,
    'hopTimeoutMs' | 'waveSize' | 'shadowSampleRate' | 'shadowMinCosine' | 'shadowMaxAbsDiff' | 'maxFailovers' | 'maxInFlightShadows' | 'maxNearTieLosses'
  >,
): void {
  if (!Number.isFinite(params.hopTimeoutMs) || params.hopTimeoutMs <= 0) {
    throw new SwarmPipelineError('InvalidConfig', 'hopTimeoutMs must be positive');
  }
  if (!Number.isSafeInteger(params.waveSize) || params.waveSize < 1) {
    throw new SwarmPipelineError('InvalidConfig', 'waveSize must be a positive integer');
  }
  if (!Number.isFinite(params.shadowSampleRate) || params.shadowSampleRate < 0 || params.shadowSampleRate > 1) {
    throw new SwarmPipelineError('InvalidConfig', 'shadowSampleRate must be in [0, 1]');
  }
  if (!Number.isFinite(params.shadowMinCosine) || params.shadowMinCosine <= 0 || params.shadowMinCosine > 1) {
    throw new SwarmPipelineError('InvalidConfig', 'shadowMinCosine must be in (0, 1]');
  }
  if (!Number.isFinite(params.shadowMaxAbsDiff) || params.shadowMaxAbsDiff < 0) {
    throw new SwarmPipelineError('InvalidConfig', 'shadowMaxAbsDiff must be a non-negative finite number');
  }
  if (!Number.isSafeInteger(params.maxFailovers) || params.maxFailovers < 0) {
    throw new SwarmPipelineError('InvalidConfig', 'maxFailoversPerCircuit must be a non-negative integer');
  }
  if (!Number.isSafeInteger(params.maxInFlightShadows) || params.maxInFlightShadows < 1) {
    throw new SwarmPipelineError('InvalidConfig', 'maxInFlightShadows must be a positive integer');
  }
  if (!Number.isSafeInteger(params.maxNearTieLosses) || params.maxNearTieLosses < 1) {
    throw new SwarmPipelineError('InvalidConfig', 'maxNearTieLosses must be a positive integer');
  }
}

export function validateInferenceRequest(
  request: SwarmInferenceRequest,
  dModel: number,
  defaultWaveSize: number,
  circuitIdBytes: number,
): number {
  if (!Number.isSafeInteger(request.promptTokens) || request.promptTokens < 1 || !Number.isSafeInteger(request.maxTokens) || request.maxTokens < 1) {
    throw new SwarmPipelineError('InvalidRequest', 'promptTokens and maxTokens must be positive integers');
  }
  if (!(request.initialActivations instanceof Float32Array) || request.initialActivations.length !== request.promptTokens * dModel) {
    throw new SwarmPipelineError('InvalidRequest', 'initialActivations length must equal promptTokens * dModel');
  }
  if (request.circuitId !== undefined && request.circuitId.byteLength !== circuitIdBytes) {
    throw new SwarmPipelineError('InvalidRequest', `circuitId must be ${circuitIdBytes} bytes`);
  }
  const waveSize = request.waveSize ?? defaultWaveSize;
  if (!Number.isSafeInteger(waveSize) || waveSize < 1) {
    throw new SwarmPipelineError('InvalidRequest', 'waveSize must be a positive integer');
  }
  return waveSize;
}
