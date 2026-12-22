import { sanitizeErrorMessage } from '@tensorfold/core';
import { validateCheckpointInput, type ValidatedCheckpointData } from './coordinator-checkpoints.js';
import { recordLeaseReceipt } from './coordinator-receipts.js';
import {
  defaultEvaluateSubmission,
  toPublicLease,
  type InternalJob,
  type InternalLease,
  type InternalRep,
  type LeaseState,
} from './coordinator-state.js';
import { settleAcceptedSubmission, settleRejectedSubmission } from './coordinator-submit-settle.js';
import {
  ForgeCoordinatorError,
  assertSafeId,
  assertValidTimestamp,
  type ForgeReceiptStore,
  type ForgeSubmissionContext,
  type ForgeSubmissionOutcome,
  type ForgeSubmitArtifactRequest,
} from './coordinator-types.js';
import { FORGE_MAX_FRAME_BYTES, ForgeError, secureZero } from './types.js';

export interface SubmitArtifactHost {
  readonly jobs: ReadonlyMap<string, InternalJob>;
  readonly receiptStore: ForgeReceiptStore;
  readonly chokedWorkers: ReadonlySet<string>;
  readonly verifyGraceMs: number;
  readonly maxWorkerFailures: number;
  readonly hasCustomNow: boolean;
  readonly now: () => number;
  readonly onEvaluateSubmission?: (ctx: ForgeSubmissionContext) => Promise<ForgeSubmissionOutcome> | ForgeSubmissionOutcome;
  readonly requireOwnedLease: (leaseId: string, workerAnonId: string) => InternalLease;
  readonly transitionLeaseOut: (
    lease: InternalLease,
    nextState: Exclude<LeaseState, 'active' | 'verifying'>,
    reopenSlot: boolean,
  ) => void;
  readonly closeLease: (lease: InternalLease, nextState: Exclude<LeaseState, 'active' | 'verifying'>) => void;
  readonly cancelRoundStragglers: (job: InternalJob) => void;
  readonly getOrCreateRep: (workerAnonId: string) => InternalRep;
  readonly chokeWorker: (workerAnonId: string) => void;
  readonly finalizeExpiredPendingRounds: (nowMs: number) => void;
}

function abortDeferredCommit(outcome: ForgeSubmissionOutcome | undefined): void {
  if (!outcome || typeof outcome.commit !== 'function') return;
  try {
    (outcome.commit as (shouldCommit?: boolean) => ForgeSubmissionOutcome)(false);
  } catch {
    // Best-effort cleanup of deferred evaluator buffers.
  }
}

export async function executeSubmitArtifact(
  host: SubmitArtifactHost,
  request: ForgeSubmitArtifactRequest,
): Promise<ForgeSubmissionOutcome> {
  assertSafeId(request.workerAnonId, 'workerAnonId');
  if (!(request.artifactBytes instanceof Uint8Array) || request.artifactBytes.byteLength === 0) {
    throw new ForgeError('InvalidInput', 'artifactBytes must be a non-empty Uint8Array');
  }
  if (request.artifactBytes.byteLength > FORGE_MAX_FRAME_BYTES) throw new ForgeError('FrameTooLarge', 'Artifact > 16 MiB');
  if (host.chokedWorkers.has(request.workerAnonId)) throw new ForgeCoordinatorError('WorkerChoked', 'Worker is choked');
  const nowMs = assertValidTimestamp(request.nowMs ?? host.now(), 'nowMs');
  const lease = host.requireOwnedLease(request.leaseId, request.workerAnonId);
  if (lease.state === 'verifying') throw new ForgeCoordinatorError('SubmissionInProgress', 'Submission already verifying');
  if (lease.state !== 'active') throw new ForgeCoordinatorError('LeaseClosed', `Lease is ${lease.state}`);
  const job = host.jobs.get(lease.jobHash);
  if (nowMs >= lease.expiresAtMs || nowMs >= lease.maxDeadlineMs) {
    host.transitionLeaseOut(lease, 'expired', job !== undefined && nowMs < job.manifest.expiresAtUnix * 1000);
    host.finalizeExpiredPendingRounds(nowMs);
    throw new ForgeCoordinatorError('LeaseExpired', 'Lease expired before submission');
  }
  if (!job) throw new ForgeCoordinatorError('JobNotFound', 'Unknown job for lease');

  lease.state = 'verifying';
  let preCommitOutcome: ForgeSubmissionOutcome | undefined;
  let outcome: ForgeSubmissionOutcome | undefined;
  let commitSettled = false;
  let phase2Settled = false;
  let validatedCheckpoint: ValidatedCheckpointData | undefined;
  let checkpointStored = false;
  const evalStartWallMs = Date.now();
  const resolveCurrentEvalNowMs = (): number =>
    request.nowMs === undefined || host.hasCustomNow
      ? Math.max(nowMs, assertValidTimestamp(host.now(), 'nowMs'))
      : nowMs + Math.max(0, Date.now() - evalStartWallMs);
  const finalizePhase2 = (): void => {
    if (phase2Settled) return;
    phase2Settled = true;
    outcome?.finalizeCommit?.();
  };
  const rollbackPhase2 = (): void => {
    if (phase2Settled) return;
    phase2Settled = true;
    try {
      outcome?.rollbackCommit?.();
    } catch {
      // Best-effort rollback of prepared evaluator state.
    }
  };
  let criticalNowMs: number | undefined;
  try {
    try {
      const ctx: ForgeSubmissionContext = {
        manifest: job.manifest,
        lease: toPublicLease(lease),
        artifactBytes: request.artifactBytes,
        nowMs,
        deferCommit: true,
        twoPhaseCommit: true,
        isLeaseActiveForCommit: () =>
          lease.state === 'verifying' &&
          (criticalNowMs ?? resolveCurrentEvalNowMs()) < lease.maxDeadlineMs + host.verifyGraceMs &&
          !host.chokedWorkers.has(request.workerAnonId) &&
          !job.completed &&
          job.currentRound === lease.roundIndex,
      };
      preCommitOutcome = host.onEvaluateSubmission ? await host.onEvaluateSubmission(ctx) : defaultEvaluateSubmission(ctx);
    } catch (err) {
      preCommitOutcome = { accepted: false, reason: sanitizeErrorMessage(err) };
    }

    const postEvalNowMs = resolveCurrentEvalNowMs();
    criticalNowMs = postEvalNowMs;

    if (lease.state === 'verifying' && postEvalNowMs >= lease.maxDeadlineMs + host.verifyGraceMs) {
      commitSettled = true;
      abortDeferredCommit(preCommitOutcome);
      host.transitionLeaseOut(lease, 'expired', postEvalNowMs < job.manifest.expiresAtUnix * 1000);
      try {
        recordLeaseReceipt(
          host.receiptStore,
          host.jobs,
          {
            leaseId: lease.leaseId,
            jobHash: lease.jobHash,
            slotIndex: lease.slotIndex,
            roundIndex: lease.roundIndex,
            workerAnonId: lease.workerAnonId,
            status: 'expired',
            payoutReady: false,
            reason: 'Verification exceeded verifyGraceMs deadline',
          },
          postEvalNowMs,
        );
      } catch {
        // Best-effort expiry receipt write; expired lease still fails closed cleanly.
      }
      host.finalizeExpiredPendingRounds(postEvalNowMs);
      return {
        accepted: false,
        byzantine: false,
        nonPenalizing: true,
        payoutReady: false,
        reason: 'Lease transitioned to expired during verification',
      };
    }
    if (lease.state !== 'verifying') {
      commitSettled = true;
      abortDeferredCommit(preCommitOutcome);
      return {
        accepted: false,
        ...(lease.state === 'expired' ? { byzantine: false, nonPenalizing: true, payoutReady: false } : {}),
        reason: `Lease transitioned to ${lease.state} during verification`,
      };
    }
    if (host.chokedWorkers.has(request.workerAnonId)) {
      commitSettled = true;
      abortDeferredCommit(preCommitOutcome);
      host.transitionLeaseOut(lease, 'cancelled', postEvalNowMs < job.manifest.expiresAtUnix * 1000);
      if (postEvalNowMs >= job.manifest.expiresAtUnix * 1000) host.finalizeExpiredPendingRounds(postEvalNowMs);
      return { accepted: false, reason: 'Worker was choked during verification' };
    }
    if (job.completed || job.currentRound !== lease.roundIndex) {
      commitSettled = true;
      abortDeferredCommit(preCommitOutcome);
      host.transitionLeaseOut(lease, 'cancelled', false);
      if (postEvalNowMs >= job.manifest.expiresAtUnix * 1000) host.finalizeExpiredPendingRounds(postEvalNowMs);
      return { accepted: false, reason: 'Job completed or round advanced during verification' };
    }

    commitSettled = true;
    if (typeof preCommitOutcome.commit === 'function') {
      try {
        outcome = preCommitOutcome.commit();
      } catch (err) {
        outcome = { accepted: false, reason: sanitizeErrorMessage(err) };
      }
    } else {
      outcome = preCommitOutcome;
    }

    const {
      nextRound: _staleNext,
      roundClosed: _staleClosed,
      commit: _internalCommit,
      finalizeCommit: _internalFinalize,
      rollbackCommit: _internalRollback,
      roundReceipts,
      publishedCheckpoint,
      postCommitNotify,
      ...publicOutcome
    } = outcome;

    const isDisagg = job.manifest.workloadKind === 'disagg_train';
    const jobExpired = postEvalNowMs >= job.manifest.expiresAtUnix * 1000;
    const completedIfAccepted = job.slots.reduce(
      (n, s) =>
        n +
        (s.state === 'completed' || (outcome!.accepted && s.slotIndex === lease.slotIndex && s.leaseId === lease.leaseId)
          ? 1
          : 0),
      0,
    );
    const willCloseRound = isDisagg && (outcome.roundClosed ?? (outcome.accepted && completedIfAccepted >= job.targetQuorum));
    const candidateNext =
      outcome.nextRound !== undefined && Number.isSafeInteger(outcome.nextRound) && outcome.nextRound > job.currentRound
        ? outcome.nextRound
        : job.currentRound + 1;
    const willStoreCheckpoint = Boolean(
      publishedCheckpoint &&
        !(outcome.roundAborted === true && !outcome.accepted) &&
        willCloseRound &&
        candidateNext < job.maxRounds,
    );

    if (willStoreCheckpoint && publishedCheckpoint) {
      try {
        validatedCheckpoint = validateCheckpointInput(
          host.jobs,
          publishedCheckpoint.jobHash,
          publishedCheckpoint.roundIndex,
          publishedCheckpoint.weights,
          publishedCheckpoint.checkpointSha256,
        );
        if (validatedCheckpoint.job !== job) {
          throw new ForgeCoordinatorError('InvalidRequest', 'publishedCheckpoint jobHash does not match lease jobHash');
        }
      } catch (err) {
        rollbackPhase2();
        host.transitionLeaseOut(lease, 'cancelled', !jobExpired);
        throw err;
      }
    }

    const failOnReceiptStoreWrite = (reason: string): ForgeSubmissionOutcome => {
      rollbackPhase2();
      host.transitionLeaseOut(lease, 'cancelled', !jobExpired);
      if (jobExpired) host.finalizeExpiredPendingRounds(postEvalNowMs);
      return { accepted: false, byzantine: false, infraFailure: true, nonPenalizing: true, payoutReady: false, reason };
    };

    const settlement = {
      host, job, lease, workerAnonId: request.workerAnonId, outcome, publicOutcome,
      roundReceipts, publishedCheckpoint, postCommitNotify, validatedCheckpoint,
      isDisagg, jobExpired, willCloseRound, postEvalNowMs, finalizePhase2, failOnReceiptStoreWrite,
      markCheckpointStored: () => { checkpointStored = true; },
    };
    return outcome.accepted ? settleAcceptedSubmission(settlement) : settleRejectedSubmission(settlement);
  } finally {
    try {
      if (!commitSettled) abortDeferredCommit(preCommitOutcome);
      if (!phase2Settled) rollbackPhase2();
      if (lease.state === 'verifying') {
        let finalNowMs = nowMs;
        try {
          finalNowMs = resolveCurrentEvalNowMs();
        } catch {
          // Fall back to submission start timestamp if clock callback throws during cleanup.
        }
        host.transitionLeaseOut(lease, 'cancelled', finalNowMs < job.manifest.expiresAtUnix * 1000);
      }
    } finally {
      if (preCommitOutcome?.publishedCheckpoint && preCommitOutcome.publishedCheckpoint !== outcome?.publishedCheckpoint) {
        secureZero(preCommitOutcome.publishedCheckpoint.weights);
      }
      if (outcome?.publishedCheckpoint) secureZero(outcome.publishedCheckpoint.weights);
      if (validatedCheckpoint && !checkpointStored) secureZero(validatedCheckpoint.encodedFrame);
    }
  }
}
