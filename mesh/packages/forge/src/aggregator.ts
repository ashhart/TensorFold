import type { ForgeJobManifest } from './manifest.js';
import { ForgeError, secureZero } from './types.js';
import {
  DEFAULT_COSINE_THRESHOLD,
  DEFAULT_MIN_NORM_RATIO,
  DEFAULT_NORM_RATIO_LIMIT,
  FORGE_CHECKPOINT_DOMAIN,
  aggregateRobustGradient,
  allFiniteF32,
  computeCheckpointSha256,
  type ByzantineAggregationMode,
  type RobustAggregateOptions,
  type RobustAggregateResult,
  type RobustGradientEntry,
} from './aggregator-math.js';
import { computeNextRoundStep, validateAggregatorOptions, type ComputedNextRound } from './aggregator-step.js';
import type {
  DiLoCoRoundResult,
  PreparedGradientTransition,
  RoundSubmission,
  StreamingDiLoCoOptions,
  SubmitGradientResult,
} from './aggregator-types.js';

export {
  DEFAULT_COSINE_THRESHOLD,
  DEFAULT_MIN_NORM_RATIO,
  DEFAULT_NORM_RATIO_LIMIT,
  FORGE_CHECKPOINT_DOMAIN,
  aggregateRobustGradient,
  computeCheckpointSha256,
  type ByzantineAggregationMode,
  type DiLoCoRoundResult,
  type PreparedGradientTransition,
  type RobustAggregateOptions,
  type RobustAggregateResult,
  type RobustGradientEntry,
  type RoundSubmission,
  type StreamingDiLoCoOptions,
  type SubmitGradientResult,
};

type FinalizeInternalResult =
  | { readonly aborted: true; readonly rejectedByzantineWorkers: readonly string[] }
  | { readonly aborted: false; readonly result: DiLoCoRoundResult };

export class StreamingDiLoCoAggregator {
  readonly manifest: ForgeJobManifest;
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
  private readonly maxSlots: number;
  private readonly weights: Float32Array;
  private readonly velocity: Float32Array;
  private readonly submissions = new Map<string, RoundSubmission>();
  private _roundIndex = 0;
  private _checkpointSha256: string;
  private pendingTransition = false;
  private destroyed = false;

  constructor(options: StreamingDiLoCoOptions) {
    const cfg = validateAggregatorOptions(options);
    this.manifest = options.manifest;
    this.manifestHash = cfg.manifestHash;
    this.outerLr = cfg.outerLr;
    this.outerMomentum = cfg.outerMomentum;
    this.byzantineMode = cfg.byzantineMode;
    this.maxByzantineFraction = cfg.maxByzantineFraction;
    this.cosineThreshold = cfg.cosineThreshold;
    this.normRatioLimit = cfg.normRatioLimit;
    this.minNormRatio = cfg.minNormRatio;
    this.targetQuorum = cfg.targetQuorum;
    this.maxRounds = cfg.maxRounds;
    this.maxSlots = cfg.maxSlots;
    this.weights = new Float32Array(options.initialWeights);
    this.velocity = new Float32Array(cfg.totalParams);
    this._checkpointSha256 = computeCheckpointSha256(0, this.weights);
  }

  get roundIndex(): number { return this._roundIndex; }
  get checkpointSha256(): string { return this._checkpointSha256; }
  get pendingSubmissions(): number { return this.submissions.size; }
  getWeightsSnapshot(): Float32Array { return new Float32Array(this.weights); }

  zeroize(): void {
    secureZero(this.weights);
    secureZero(this.velocity);
    for (const s of this.submissions.values()) secureZero(s.delta);
    this.submissions.clear();
  }

  destroy(): void {
    this.destroyed = true;
    this.pendingTransition = false;
    this.zeroize();
  }

  prepareVerifiedGradient(submission: RoundSubmission): PreparedGradientTransition {
    const noop = (): void => {};
    if (this.destroyed) {
      return { outcome: { accepted: false, finalized: false, reason: 'Aggregator has been destroyed' }, commit: noop, abort: noop };
    }
    if (this.pendingTransition) {
      throw new ForgeError('InvalidInput', 'A prepared aggregator transition is already pending');
    }
    if (typeof submission.workerAnonId !== 'string' || submission.workerAnonId.length === 0) {
      return { outcome: { accepted: false, finalized: false, reason: 'Invalid workerAnonId' }, commit: noop, abort: noop };
    }
    if (this._roundIndex >= this.maxRounds) {
      return { outcome: { accepted: false, finalized: false, reason: 'Training has reached maxRounds' }, commit: noop, abort: noop };
    }
    if (submission.roundIndex !== this._roundIndex) {
      return {
        outcome: { accepted: false, finalized: false, reason: `Stale or mismatched round ${submission.roundIndex} !== ${this._roundIndex}` },
        commit: noop,
        abort: noop,
      };
    }
    if (!Number.isSafeInteger(submission.slotIndex) || submission.slotIndex < 0 || submission.slotIndex >= this.maxSlots) {
      return {
        outcome: { accepted: false, finalized: false, reason: `slotIndex ${submission.slotIndex} out of bounds` },
        commit: noop,
        abort: noop,
      };
    }
    if (this.submissions.has(submission.workerAnonId)) {
      return {
        outcome: { accepted: false, finalized: false, reason: `Duplicate submission from worker ${submission.workerAnonId}` },
        commit: noop,
        abort: noop,
      };
    }
    if (!(submission.delta instanceof Float32Array) || submission.delta.length !== this.weights.length || !allFiniteF32(submission.delta)) {
      return { outcome: { accepted: false, finalized: false, reason: 'Invalid or non-finite gradient delta' }, commit: noop, abort: noop };
    }

    const staged: RoundSubmission = { ...submission, delta: new Float32Array(submission.delta) };

    if (this.submissions.size + 1 < this.targetQuorum) {
      this.pendingTransition = true;
      let settled = false;
      return {
        outcome: {
          accepted: true,
          finalized: false,
          roundIndex: this._roundIndex,
          submittedCount: this.submissions.size + 1,
          targetQuorum: this.targetQuorum,
        },
        commit: () => {
          if (settled) return;
          settled = true;
          this.pendingTransition = false;
          if (this.destroyed) {
            secureZero(staged.delta);
            return;
          }
          this.submissions.set(staged.workerAnonId, staged);
        },
        abort: () => {
          if (settled) return;
          settled = true;
          this.pendingTransition = false;
          secureZero(staged.delta);
        },
      };
    }

    const existingEntries = Array.from(this.submissions.values());
    const allEntries = [...existingEntries, staged];
    const buildAbortTransition = (
      rejectedByzantineWorkers: readonly string[],
      reason: string,
    ): PreparedGradientTransition => {
      this.pendingTransition = true;
      let settled = false;
      return {
        outcome: { accepted: false, finalized: false, aborted: true, rejectedByzantineWorkers, reason },
        commit: () => {
          if (settled) return;
          settled = true;
          this.pendingTransition = false;
          secureZero(staged.delta);
          for (const s of existingEntries) secureZero(s.delta);
          this.submissions.clear();
        },
        abort: () => {
          if (settled) return;
          settled = true;
          this.pendingTransition = false;
          secureZero(staged.delta);
        },
      };
    };

    try {
      const computed = this.computeNextRound(allEntries);
      if (computed.aborted) {
        return buildAbortTransition(computed.rejectedByzantineWorkers, 'Round aborted: insufficient honest gradient quorum');
      }
      const { nextV, nextW, nextRoundIndex, nextCheckpointSha256, result } = computed;
      this.pendingTransition = true;
      let settled = false;
      return {
        outcome: { accepted: true, finalized: true, roundIndex: result.roundIndex, result },
        commit: () => {
          if (settled) return;
          settled = true;
          this.pendingTransition = false;
          try {
            if (!this.destroyed) {
              this.velocity.set(nextV);
              this.weights.set(nextW);
              this._roundIndex = nextRoundIndex;
              this._checkpointSha256 = nextCheckpointSha256;
            }
          } finally {
            secureZero(nextV);
            secureZero(nextW);
            secureZero(staged.delta);
            for (const s of existingEntries) secureZero(s.delta);
            this.submissions.clear();
          }
        },
        abort: () => {
          if (settled) return;
          settled = true;
          this.pendingTransition = false;
          secureZero(nextV);
          secureZero(nextW);
          secureZero(staged.delta);
          secureZero(result.weightsSnapshot);
        },
      };
    } catch (err) {
      return buildAbortTransition([], err instanceof ForgeError ? err.message : 'Round finalization failed');
    }
  }

  submitVerifiedGradient(submission: RoundSubmission): SubmitGradientResult {
    const prep = this.prepareVerifiedGradient(submission);
    prep.commit();
    return prep.outcome;
  }

  finalizeRound(): DiLoCoRoundResult {
    if (this.pendingTransition) {
      throw new ForgeError('InvalidInput', 'A prepared aggregator transition is already pending');
    }
    const outcome = this.finalizeRoundInternal();
    if (outcome.aborted) {
      throw new ForgeError('InvalidMetrics', 'Round aborted: insufficient honest gradient quorum');
    }
    return outcome.result;
  }

  private computeNextRound(entries: readonly RoundSubmission[]): ComputedNextRound {
    return computeNextRoundStep({
      entries,
      weights: this.weights,
      velocity: this.velocity,
      roundIndex: this._roundIndex,
      outerLr: this.outerLr,
      outerMomentum: this.outerMomentum,
      byzantineMode: this.byzantineMode,
      maxByzantineFraction: this.maxByzantineFraction,
      cosineThreshold: this.cosineThreshold,
      normRatioLimit: this.normRatioLimit,
      minNormRatio: this.minNormRatio,
    });
  }

  private finalizeRoundInternal(): FinalizeInternalResult {
    if (this.destroyed) throw new ForgeError('InvalidInput', 'Aggregator has been destroyed');
    if (this.submissions.size === 0) throw new ForgeError('InvalidInput', 'No submissions to finalize');
    const entries = Array.from(this.submissions.values());
    let nextV: Float32Array | undefined;
    let nextW: Float32Array | undefined;
    try {
      const computed = this.computeNextRound(entries);
      if (computed.aborted) {
        return { aborted: true, rejectedByzantineWorkers: computed.rejectedByzantineWorkers };
      }
      nextV = computed.nextV;
      nextW = computed.nextW;
      this.velocity.set(nextV);
      this.weights.set(nextW);
      this._roundIndex = computed.nextRoundIndex;
      this._checkpointSha256 = computed.nextCheckpointSha256;
      return { aborted: false, result: computed.result };
    } finally {
      if (nextV) secureZero(nextV);
      if (nextW) secureZero(nextW);
      for (const s of entries) secureZero(s.delta);
      this.submissions.clear();
    }
  }
}
