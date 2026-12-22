import type { UnpackedForgeArtifact } from './artifact-format.js';
import type { DiLoCoRoundResult, StreamingDiLoCoAggregator } from './aggregator.js';
import type {
  ForgeRoundCheckpoint,
  ForgeSubmissionContext,
  ForgeSubmissionOutcome,
} from './coordinator-auth.js';
import { clonePayoutAttestation, type ForgePayoutAttestation } from './eip712.js';
import type { ForgeJobManifest } from './manifest.js';
import {
  buildSubmissionCommitHandler,
  type NormalizedPipeline,
  type RuntimeCommitHost,
} from './runtime-commit.js';
import {
  ForgeNotificationDispatcher,
  type ForgeAttestedSlotMetadata,
  type ForgeNotificationAsyncRetryResult,
  type ForgeNotificationEvent,
  type ForgeNotificationRetryResult,
} from './runtime-notifications.js';
import { validateAndBuildPipeline } from './runtime-pipeline.js';
import {
  buildQuorumFailureOutcome,
  collectQuorumVerifications,
  zeroizeVerifyResult,
  type OkVerificationResult,
} from './runtime-quorum.js';
import { ForgeError, secureZero } from './types.js';
import type {
  CalibStatsVerifyContext,
  DisaggTrainVerifyContext,
  ForgeVerifier,
  ForgeVerifyContext,
  QuantSliceVerifyContext,
  SyntheticBatchVerifyContext,
} from './verifier.js';
import type { GateFailure } from './verifier-workloads.js';

export type {
  ForgeAttestedSlotMetadata,
  ForgeNotificationAsyncRetryResult,
  ForgeNotificationEvent,
  ForgeNotificationRetryResult,
};

export interface ForgeJobPipelineConfig {
  readonly manifest: ForgeJobManifest;
  readonly verifier?: ForgeVerifier;
  readonly verifiers?: readonly ForgeVerifier[];
  readonly requireOnChainQuorum?: boolean;
  readonly verifierTimeoutMs?: number;
  readonly aggregator?: StreamingDiLoCoAggregator;
  readonly quantContextForSlot?: (slotIndex: number, roundIndex: number) => QuantSliceVerifyContext;
  readonly calibContextForSlot?: (slotIndex: number) => CalibStatsVerifyContext;
  readonly syntheticContextForSlot?: (slotIndex: number, roundIndex: number) => SyntheticBatchVerifyContext;
  readonly customHeldoutCheck?: (unpacked: UnpackedForgeArtifact) => boolean | Promise<boolean>;
  readonly disaggTrainLossProbe?: (weights: Float32Array) => number | Promise<number>;
  readonly disaggProbeStepSize?: number;
  readonly disaggMaxAllowedLossDelta?: number;
  readonly onRoundCompleted?: (result: DiLoCoRoundResult) => void | Promise<void>;
  readonly onSlotAttested?: (attestation: ForgePayoutAttestation, meta: ForgeAttestedSlotMetadata) => void | Promise<void>;
  readonly onNotificationError?: (error: Error, event: ForgeNotificationEvent) => void | Promise<void>;
}

export interface ForgeRuntimeEvaluatorOptions {
  readonly maxStoredAttestations?: number;
  readonly maxStoredRounds?: number;
  readonly maxFailedNotifications?: number;
}

export interface ForgeRuntimeSubmissionEvaluator {
  readonly evaluate: (ctx: ForgeSubmissionContext) => Promise<ForgeSubmissionOutcome>;
  readonly registerPipeline: (config: ForgeJobPipelineConfig) => string;
  readonly getAcceptedAttestations: (jobHash: string) => readonly ForgePayoutAttestation[];
  readonly getCompletedRounds: (jobHash: string) => readonly DiLoCoRoundResult[];
  readonly getInitialRoundCheckpoint: (jobHash: string) => ForgeRoundCheckpoint | undefined;
  readonly retryFailedNotifications: () => ForgeNotificationRetryResult;
  readonly retryFailedNotificationsAsync: () => Promise<ForgeNotificationAsyncRetryResult>;
  readonly getPendingNotificationCount: () => number;
  readonly destroy: () => void;
}

const DEFAULT_MAX_STORED_ATTESTATIONS = 16_384;
const DEFAULT_MAX_STORED_ROUNDS = 256;
const DEFAULT_MAX_FAILED_NOTIFICATIONS = 1_024;

export function createForgeSubmissionEvaluator(
  initialPipelines: readonly ForgeJobPipelineConfig[] = [],
  options: ForgeRuntimeEvaluatorOptions = {},
): ForgeRuntimeSubmissionEvaluator {
  const maxStoredAttestations = options.maxStoredAttestations ?? DEFAULT_MAX_STORED_ATTESTATIONS;
  const maxStoredRounds = options.maxStoredRounds ?? DEFAULT_MAX_STORED_ROUNDS;
  const maxFailedNotifications = options.maxFailedNotifications ?? DEFAULT_MAX_FAILED_NOTIFICATIONS;
  if (!Number.isSafeInteger(maxStoredAttestations) || maxStoredAttestations < 1) {
    throw new ForgeError('InvalidInput', 'maxStoredAttestations must be a positive safe integer');
  }
  if (!Number.isSafeInteger(maxStoredRounds) || maxStoredRounds < 1) {
    throw new ForgeError('InvalidInput', 'maxStoredRounds must be a positive safe integer');
  }
  if (!Number.isSafeInteger(maxFailedNotifications) || maxFailedNotifications < 1) {
    throw new ForgeError('InvalidInput', 'maxFailedNotifications must be a positive safe integer');
  }

  const pipelines = new Map<string, NormalizedPipeline>();
  const acceptedAttestations = new Map<string, ForgePayoutAttestation[]>();
  const completedRounds = new Map<string, DiLoCoRoundResult[]>();
  const initialCheckpoints = new Map<string, ForgeRoundCheckpoint>();
  const notifications = new ForgeNotificationDispatcher(maxFailedNotifications);
  const activeCollectorAborts = new Set<() => void>();
  let destroyed = false;

  const pushAttestation = (list: ForgePayoutAttestation[], att: ForgePayoutAttestation): void => {
    if (list.length >= maxStoredAttestations) list.shift();
    list.push(clonePayoutAttestation(att));
  };

  const pushRound = (list: DiLoCoRoundResult[], round: DiLoCoRoundResult): void => {
    if (list.length >= maxStoredRounds) {
      const evicted = list.shift();
      if (evicted) secureZero(evicted.weightsSnapshot);
    }
    list.push(round);
  };

  const commitHost: RuntimeCommitHost = {
    isDestroyed: () => destroyed,
    isEntryActive: (jobHash, entry) => pipelines.get(jobHash) === entry,
    getAttestationsList: (jobHash) => acceptedAttestations.get(jobHash),
    getRoundsList: (jobHash) => completedRounds.get(jobHash),
    pushAttestation,
    pushRound,
    notifications,
  };

  const destroy = (): void => {
    destroyed = true;
    for (const abortCollector of [...activeCollectorAborts]) abortCollector();
    activeCollectorAborts.clear();
    for (const cp of initialCheckpoints.values()) secureZero(cp.weights);
    initialCheckpoints.clear();
    for (const rounds of completedRounds.values()) {
      for (const r of rounds) secureZero(r.weightsSnapshot);
      rounds.length = 0;
    }
    completedRounds.clear();
    for (const list of acceptedAttestations.values()) list.length = 0;
    acceptedAttestations.clear();
    notifications.destroy();
    for (const entry of pipelines.values()) entry.pendingParticipants.clear();
    pipelines.clear();
  };

  const registerPipeline = (config: ForgeJobPipelineConfig): string => {
    if (destroyed) throw new ForgeError('InvalidInput', 'Submission evaluator has been destroyed');
    const { jobHash, normalized } = validateAndBuildPipeline(config);
    const priorEntry = pipelines.get(jobHash);
    if (priorEntry) priorEntry.pendingParticipants.clear();
    pipelines.set(jobHash, normalized);
    if (!acceptedAttestations.has(jobHash)) acceptedAttestations.set(jobHash, []);
    if (!completedRounds.has(jobHash)) completedRounds.set(jobHash, []);

    const priorInitial = initialCheckpoints.get(jobHash);
    if (priorInitial) {
      secureZero(priorInitial.weights);
      initialCheckpoints.delete(jobHash);
    }
    if (config.aggregator) {
      const weights = config.aggregator.getWeightsSnapshot();
      initialCheckpoints.set(jobHash, {
        jobHash,
        roundIndex: config.aggregator.roundIndex,
        checkpointSha256: config.aggregator.checkpointSha256,
        totalParams: weights.length,
        weights,
      });
    }
    return jobHash;
  };

  for (const p of initialPipelines) registerPipeline(p);

  const evaluate = async (ctx: ForgeSubmissionContext): Promise<ForgeSubmissionOutcome> => {
    if (destroyed) {
      return { accepted: false, byzantine: false, infraFailure: true, nonPenalizing: true, payoutReady: false, reason: 'Submission evaluator has been destroyed' };
    }
    const entry = pipelines.get(ctx.lease.jobHash);
    if (!entry) {
      return {
        accepted: false, byzantine: false, infraFailure: true, nonPenalizing: true, payoutReady: false,
        reason: `No verification pipeline registered for job ${ctx.lease.jobHash}`,
      };
    }
    const { config: pipeline, verifiers, minQuorumVerifiers, requireOnChainQuorum, verifierTimeoutMs } = entry;
    const artifactCopy = new Uint8Array(ctx.artifactBytes);
    const currentWeights = pipeline.aggregator ? pipeline.aggregator.getWeightsSnapshot() : undefined;
    const okResults: OkVerificationResult[] = [];
    const failures: GateFailure[] = [];
    let clonedDelta: Float32Array | undefined;
    let handoffToCommit = false;
    let launched = false;
    let sharedBuffersZeroed = false;
    const zeroSharedBuffers = (): void => {
      if (sharedBuffersZeroed) return;
      sharedBuffersZeroed = true;
      secureZero(artifactCopy);
      if (currentWeights) secureZero(currentWeights);
    };

    try {
      const verifyCtx: ForgeVerifyContext = {
        nowMs: ctx.nowMs,
        expectedWorkerAnonId: ctx.lease.workerAnonId,
        expectedSlotIndex: ctx.lease.slotIndex,
        expectedRoundIndex: ctx.lease.roundIndex,
        ...(ctx.lease.verifiedTeeMeasurement !== undefined ? { expectedTeeMeasurementSha256: ctx.lease.verifiedTeeMeasurement } : {}),
        ...(ctx.lease.verifiedEnclavePubKeyHex !== undefined ? { expectedEnclavePubKeyHex: ctx.lease.verifiedEnclavePubKeyHex } : {}),
        ...(pipeline.quantContextForSlot ? { quantSlice: pipeline.quantContextForSlot(ctx.lease.slotIndex, ctx.lease.roundIndex) } : {}),
        ...(pipeline.calibContextForSlot ? { calibStats: pipeline.calibContextForSlot(ctx.lease.slotIndex) } : {}),
        ...(pipeline.syntheticContextForSlot ? { syntheticBatch: pipeline.syntheticContextForSlot(ctx.lease.slotIndex, ctx.lease.roundIndex) } : {}),
        ...(pipeline.customHeldoutCheck ? { customHeldoutCheck: pipeline.customHeldoutCheck } : {}),
        ...(pipeline.aggregator && currentWeights
          ? {
              disaggTrain: {
                expectedRoundIndex: pipeline.aggregator.roundIndex,
                currentWeights,
                ...(pipeline.disaggProbeStepSize !== undefined ? { probeStepSize: pipeline.disaggProbeStepSize } : {}),
                ...(pipeline.disaggMaxAllowedLossDelta !== undefined ? { maxAllowedLossDelta: pipeline.disaggMaxAllowedLossDelta } : {}),
                ...(pipeline.disaggTrainLossProbe ? { evaluateHeldoutLoss: pipeline.disaggTrainLossProbe } : {}),
              } satisfies DisaggTrainVerifyContext,
            }
          : {}),
      };

      const collectorOutcome = await collectQuorumVerifications({
        verifiers, artifactCopy, verifyCtx, minQuorumVerifiers, requireOnChainQuorum, verifierTimeoutMs,
        okResults, failures, activeCollectorAborts,
        onLaunched: () => { launched = true; },
        onAllVerifiersSettled: zeroSharedBuffers,
      });

      if (destroyed || pipelines.get(ctx.lease.jobHash) !== entry) {
        return {
          accepted: false, byzantine: false, infraFailure: true, nonPenalizing: true, payoutReady: false,
          reason: destroyed ? 'Submission evaluator has been destroyed' : 'Submission pipeline no longer active',
        };
      }
      if (!collectorOutcome.ok) {
        return buildQuorumFailureOutcome(collectorOutcome.quorum, okResults, failures, verifiers.length, minQuorumVerifiers);
      }

      const mergedAtt = clonePayoutAttestation(collectorOutcome.merged.attestation);
      const payoutReady = collectorOutcome.merged.payoutReady;
      const primaryOk = collectorOutcome.group[0]!;
      if (pipeline.manifest.workloadKind === 'disagg_train') {
        if (!primaryOk.decodedGradient) {
          return { accepted: false, reason: 'Missing decoded gradient from verified disagg_train artifact' };
        }
        clonedDelta = new Float32Array(primaryOk.decodedGradient.values);
      }

      const meta: ForgeAttestedSlotMetadata = Object.freeze({
        leaseId: ctx.lease.leaseId,
        jobHash: ctx.lease.jobHash,
        slotIndex: ctx.lease.slotIndex,
        roundIndex: ctx.lease.roundIndex,
        workloadKind: ctx.lease.workloadKind,
        workerAnonId: ctx.lease.workerAnonId,
        backend: primaryOk.unpacked.header.backend,
        artifactSha256Hex: Buffer.from(primaryOk.unpacked.artifactSha256).toString('hex'),
        metrics: Object.freeze({ ...primaryOk.metrics }),
        verifiedAtMs: ctx.nowMs,
        payoutReady,
      });

      const commitFn = buildSubmissionCommitHandler({
        host: commitHost, ctx, entry, mergedAtt, payoutReady, meta, deltaForCommit: clonedDelta,
      });

      if (ctx.deferCommit === true) {
        handoffToCommit = true;
        return { accepted: true, commit: commitFn };
      }
      const committed = commitFn();
      committed.finalizeCommit?.();
      committed.postCommitNotify?.();
      const { finalizeCommit: _f, rollbackCommit: _r, ...directOutcome } = committed;
      return directOutcome;
    } finally {
      if (!launched) zeroSharedBuffers();
      if (clonedDelta && !handoffToCommit) secureZero(clonedDelta);
      for (const r of okResults) zeroizeVerifyResult(r);
    }
  };

  return {
    evaluate,
    registerPipeline,
    getAcceptedAttestations: (jobHash) => (acceptedAttestations.get(jobHash) ?? []).map((a) => clonePayoutAttestation(a)),
    getCompletedRounds: (jobHash) =>
      (completedRounds.get(jobHash) ?? []).map((r) => ({
        ...r,
        acceptedWorkers: [...r.acceptedWorkers],
        acceptedAttestations: r.acceptedAttestations.map((a) => clonePayoutAttestation(a)),
        rejectedByzantineWorkers: [...r.rejectedByzantineWorkers],
        weightsSnapshot: new Float32Array(r.weightsSnapshot),
      })),
    getInitialRoundCheckpoint: (jobHash) => {
      const cp = initialCheckpoints.get(jobHash);
      return cp ? { ...cp, weights: new Float32Array(cp.weights) } : undefined;
    },
    retryFailedNotifications: () => notifications.retryFailed(),
    retryFailedNotificationsAsync: () => notifications.retryFailedAsync(),
    getPendingNotificationCount: () => notifications.getPendingCount(),
    destroy,
  };
}
