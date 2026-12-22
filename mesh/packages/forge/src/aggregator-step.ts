import type { ForgePayoutAttestation } from './eip712.js';
import {
  DEFAULT_COSINE_THRESHOLD,
  DEFAULT_MIN_NORM_RATIO,
  DEFAULT_NORM_RATIO_LIMIT,
  aggregateRobustGradient,
  allFiniteF32,
  computeCheckpointSha256,
  type ByzantineAggregationMode,
  type RobustAggregateResult,
} from './aggregator-math.js';
import type { DiLoCoRoundResult, RoundSubmission, StreamingDiLoCoOptions } from './aggregator-types.js';
import {
  FORGE_MAX_SLOTS,
  computeForgeManifestHash,
  validateForgeManifest,
  type DisaggTrainSlotSpec,
} from './manifest.js';
import { ForgeError, secureZero } from './types.js';

export interface ValidatedAggregatorConfig {
  readonly manifestHash: string;
  readonly outerLr: number;
  readonly outerMomentum: number;
  readonly byzantineMode: ByzantineAggregationMode;
  readonly maxByzantineFraction: number;
  readonly cosineThreshold: number;
  readonly normRatioLimit: number;
  readonly minNormRatio: number;
  readonly targetQuorum: number;
  readonly maxRounds: number;
  readonly maxSlots: number;
  readonly totalParams: number;
}

export type ComputedNextRound =
  | { readonly aborted: true; readonly rejectedByzantineWorkers: readonly string[] }
  | {
      readonly aborted: false;
      readonly nextV: Float32Array;
      readonly nextW: Float32Array;
      readonly nextRoundIndex: number;
      readonly nextCheckpointSha256: string;
      readonly result: DiLoCoRoundResult;
    };

export function validateAggregatorOptions(options: StreamingDiLoCoOptions): ValidatedAggregatorConfig {
  validateForgeManifest(options.manifest);
  if (options.manifest.workloadKind !== 'disagg_train') {
    throw new ForgeError('InvalidManifest', 'StreamingDiLoCoAggregator requires workloadKind disagg_train');
  }
  const manifestHash = computeForgeManifestHash(options.manifest);
  if (options.manifestHash !== undefined && options.manifestHash !== manifestHash) {
    throw new ForgeError('InvalidManifest', 'manifestHash does not match canonical manifest');
  }
  const spec = options.manifest.slotSpec as DisaggTrainSlotSpec;
  if (!(options.initialWeights instanceof Float32Array) || options.initialWeights.length !== spec.totalParams || !allFiniteF32(options.initialWeights)) {
    throw new ForgeError('InvalidInput', `initialWeights must be a finite Float32Array of length ${spec.totalParams}`);
  }
  const outerLr = options.outerLr ?? spec.outerLr;
  const outerMomentum = options.outerMomentum ?? spec.outerMomentum;
  const byzantineMode = options.byzantineMode ?? spec.byzantineMode;
  const maxByzantineFraction = options.maxByzantineFraction ?? spec.maxByzantineFraction;
  const cosineThreshold = options.cosineThreshold ?? DEFAULT_COSINE_THRESHOLD;
  const normRatioLimit = options.normRatioLimit ?? DEFAULT_NORM_RATIO_LIMIT;
  const minNormRatio = options.minNormRatio ?? DEFAULT_MIN_NORM_RATIO;
  const targetQuorum = options.targetQuorum ?? spec.targetQuorum;

  if (!Number.isFinite(outerLr) || outerLr <= 0) throw new ForgeError('InvalidInput', 'outerLr must be finite > 0');
  if (!Number.isFinite(outerMomentum) || outerMomentum < 0 || outerMomentum >= 1) {
    throw new ForgeError('InvalidInput', 'outerMomentum must be in [0, 1)');
  }
  if (byzantineMode !== 'trimmed_mean' && byzantineMode !== 'krum_median') {
    throw new ForgeError('InvalidInput', 'Invalid byzantineMode');
  }
  if (!Number.isFinite(maxByzantineFraction) || maxByzantineFraction < 0 || maxByzantineFraction >= 0.5) {
    throw new ForgeError('InvalidInput', 'maxByzantineFraction must be in [0, 0.5)');
  }
  if (!Number.isFinite(cosineThreshold) || cosineThreshold < -1 || cosineThreshold >= 1) {
    throw new ForgeError('InvalidInput', 'cosineThreshold must be in [-1, 1)');
  }
  if (!Number.isFinite(normRatioLimit) || normRatioLimit <= 1) {
    throw new ForgeError('InvalidInput', 'normRatioLimit must be > 1');
  }
  if (!Number.isFinite(minNormRatio) || minNormRatio <= 0 || minNormRatio >= 1) {
    throw new ForgeError('InvalidInput', 'minNormRatio must be in (0, 1)');
  }
  if (!Number.isSafeInteger(targetQuorum) || targetQuorum < 1) {
    throw new ForgeError('InvalidInput', 'targetQuorum must be a positive safe integer');
  }
  return {
    manifestHash,
    outerLr,
    outerMomentum,
    byzantineMode,
    maxByzantineFraction,
    cosineThreshold,
    normRatioLimit,
    minNormRatio,
    targetQuorum,
    maxRounds: spec.maxRounds,
    maxSlots: Math.max(options.manifest.slotCount, Math.min(FORGE_MAX_SLOTS, spec.targetQuorum + spec.overcommitExtra)),
    totalParams: spec.totalParams,
  };
}

export function computeNextRoundStep(
  params: {
    readonly entries: readonly RoundSubmission[];
    readonly weights: Float32Array;
    readonly velocity: Float32Array;
    readonly roundIndex: number;
    readonly outerLr: number;
    readonly outerMomentum: number;
    readonly byzantineMode: ByzantineAggregationMode;
    readonly maxByzantineFraction: number;
    readonly cosineThreshold: number;
    readonly normRatioLimit: number;
    readonly minNormRatio: number;
  },
): ComputedNextRound {
  const { entries, weights, velocity, roundIndex, outerLr, outerMomentum } = params;
  const d = weights.length;
  const nextV = new Float32Array(d);
  const nextW = new Float32Array(d);
  let weightsSnapshot: Float32Array | undefined;
  let agg: RobustAggregateResult | undefined;
  let succeeded = false;
  try {
    agg = aggregateRobustGradient(entries, {
      mode: params.byzantineMode,
      maxByzantineFraction: params.maxByzantineFraction,
      cosineThreshold: params.cosineThreshold,
      normRatioLimit: params.normRatioLimit,
      minNormRatio: params.minNormRatio,
    });
    if (agg.roundAborted) {
      return { aborted: true, rejectedByzantineWorkers: agg.rejectedByzantineWorkers };
    }
    for (let j = 0; j < d; j++) {
      const g = agg.aggregate[j]!;
      const vNext = Math.fround(outerMomentum * velocity[j]! + g);
      const wNext = Math.fround(weights[j]! - outerLr * (outerMomentum * vNext + g));
      if (!Number.isFinite(vNext) || !Number.isFinite(wNext)) {
        throw new ForgeError('NonFiniteNumber', 'Outer Nesterov step produced non-finite weight');
      }
      nextV[j] = vNext;
      nextW[j] = wNext;
    }
    const nextRoundIndex = roundIndex + 1;
    const nextCheckpointSha256 = computeCheckpointSha256(nextRoundIndex, nextW);
    weightsSnapshot = new Float32Array(nextW);
    const entryByWorker = new Map<string, ForgePayoutAttestation>();
    for (const entry of entries) entryByWorker.set(entry.workerAnonId, entry.attestation);
    const acceptedAttestations = agg.acceptedWorkers.map((id) => entryByWorker.get(id)!);
    const result: DiLoCoRoundResult = {
      roundIndex,
      checkpointSha256: nextCheckpointSha256,
      acceptedWorkers: agg.acceptedWorkers,
      acceptedAttestations,
      rejectedByzantineWorkers: agg.rejectedByzantineWorkers,
      aggregateL2Norm: agg.aggregateL2Norm,
      weightsSnapshot,
    };
    succeeded = true;
    return { aborted: false, nextV, nextW, nextRoundIndex, nextCheckpointSha256, result };
  } finally {
    if (agg) secureZero(agg.aggregate);
    if (!succeeded) {
      secureZero(nextV);
      secureZero(nextW);
      if (weightsSnapshot) secureZero(weightsSnapshot);
    }
  }
}
