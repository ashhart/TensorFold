import { sanitizeErrorMessage } from '@tensorfold/core';
import { storeValidatedCheckpoint, type ValidatedCheckpointData } from './coordinator-checkpoints.js';
import { isValidAttestationObject } from './coordinator-receipt-store.js';
import {
  buildPendingRejectBatch,
  buildRoundReceiptBatch,
  writeReceiptBatchAtomic,
} from './coordinator-receipts.js';
import {
  advanceJobAfterAccept,
  makeOpenSlots,
  type InternalJob,
  type InternalLease,
} from './coordinator-state.js';
import type { SubmitArtifactHost } from './coordinator-submit.js';
import type {
  ForgeLeaseReceiptRecord,
  ForgeLeaseReceiptStatus,
  ForgeRoundCheckpoint,
  ForgeRoundParticipantOutcome,
  ForgeSubmissionOutcome,
} from './coordinator-types.js';

export interface SettlementContext {
  readonly host: SubmitArtifactHost;
  readonly job: InternalJob;
  readonly lease: InternalLease;
  readonly workerAnonId: string;
  readonly outcome: ForgeSubmissionOutcome;
  readonly publicOutcome: Omit<
    ForgeSubmissionOutcome,
    'nextRound' | 'roundClosed' | 'commit' | 'finalizeCommit' | 'rollbackCommit' | 'roundReceipts' | 'publishedCheckpoint' | 'postCommitNotify'
  >;
  readonly roundReceipts?: readonly ForgeRoundParticipantOutcome[];
  readonly publishedCheckpoint?: ForgeRoundCheckpoint;
  readonly postCommitNotify?: () => void;
  readonly validatedCheckpoint?: ValidatedCheckpointData;
  readonly isDisagg: boolean;
  readonly jobExpired: boolean;
  readonly willCloseRound: boolean;
  readonly postEvalNowMs: number;
  readonly finalizePhase2: () => void;
  readonly failOnReceiptStoreWrite: (reason: string) => ForgeSubmissionOutcome;
  readonly markCheckpointStored: () => void;
}

export function invokePostCommit(fn?: () => void): void {
  if (!fn) return;
  try {
    fn();
  } catch {
    // Post-commit observer failures are isolated from committed coordinator state.
  }
}

function commitRejectedState(
  host: SubmitArtifactHost,
  lease: InternalLease,
  outcome: ForgeSubmissionOutcome,
  workerAnonId: string,
  noWorkerPenalty: boolean,
  shouldReopenSlot: boolean,
  finalizePhase2: () => void,
): void {
  finalizePhase2();
  if (outcome.rejectedByzantineWorkers) {
    for (const bad of outcome.rejectedByzantineWorkers) host.chokeWorker(bad);
  }
  host.transitionLeaseOut(lease, noWorkerPenalty ? 'cancelled' : 'rejected', shouldReopenSlot);
  if (!noWorkerPenalty) {
    const rep = host.getOrCreateRep(workerAnonId);
    rep.rejectedCount += 1;
    rep.consecutiveFailures += 1;
    if (outcome.byzantine === true || rep.rejectedCount >= host.maxWorkerFailures) {
      host.chokeWorker(workerAnonId);
    }
  }
}

export function settleRejectedSubmission(s: SettlementContext): ForgeSubmissionOutcome {
  const {
    host, job, lease, workerAnonId, outcome, publicOutcome, roundReceipts,
    publishedCheckpoint, postCommitNotify, validatedCheckpoint,
    isDisagg, jobExpired, postEvalNowMs, finalizePhase2, failOnReceiptStoreWrite, markCheckpointStored,
  } = s;
  const innocentRoundAbort = outcome.roundAborted === true && outcome.byzantine !== true;
  const nonPenalizingFailure =
    outcome.byzantine !== true && (outcome.infraFailure === true || outcome.nonPenalizing === true);
  const noWorkerPenalty = innocentRoundAbort || nonPenalizingFailure;
  const shouldReopenSlot = outcome.roundClosed !== true && outcome.roundAborted !== true && !jobExpired;
  const selfFailReceipt: ForgeLeaseReceiptRecord = {
    leaseId: lease.leaseId,
    jobHash: lease.jobHash,
    slotIndex: lease.slotIndex,
    roundIndex: lease.roundIndex,
    workerAnonId: lease.workerAnonId,
    status: jobExpired ? 'expired' : 'rejected',
    payoutReady: false,
    ...(outcome.reason !== undefined ? { reason: outcome.reason } : {}),
  };

  if (outcome.roundAborted === true && isDisagg && job.currentRound === lease.roundIndex && !job.completed) {
    let records: ForgeLeaseReceiptRecord[];
    if (roundReceipts) {
      records = buildRoundReceiptBatch(job, roundReceipts).records;
    } else {
      const pendingRejects = buildPendingRejectBatch(host.receiptStore, job, outcome.reason ?? 'Round aborted');
      if (!pendingRejects.ok) return failOnReceiptStoreWrite(pendingRejects.reason);
      records = [...pendingRejects.records, selfFailReceipt];
    }
    const writeRes = writeReceiptBatchAtomic(host.receiptStore, host.jobs, records, postEvalNowMs);
    if (!writeRes.ok) return failOnReceiptStoreWrite(writeRes.reason);

    commitRejectedState(host, lease, outcome, workerAnonId, noWorkerPenalty, shouldReopenSlot, finalizePhase2);
    host.cancelRoundStragglers(job);
    job.roundWorkers.clear();
    job.slots = makeOpenSlots(job.currentRound, job.slotsPerRound);
    job.pendingRoundLeaseIds.clear();
    if (jobExpired) host.finalizeExpiredPendingRounds(postEvalNowMs);
    invokePostCommit(postCommitNotify);
    return { ...publicOutcome };
  }

  if (outcome.roundClosed === true) {
    let built: { readonly records: ForgeLeaseReceiptRecord[]; readonly acceptedDelta: number; readonly payoutReadyDelta: number };
    if (roundReceipts) {
      built = buildRoundReceiptBatch(job, roundReceipts);
    } else if (job.pendingRoundLeaseIds.size > 0) {
      const pendingRejects = buildPendingRejectBatch(host.receiptStore, job, outcome.reason ?? 'Round closed without attestation');
      if (!pendingRejects.ok) return failOnReceiptStoreWrite(pendingRejects.reason);
      built = { records: pendingRejects.records, acceptedDelta: 0, payoutReadyDelta: 0 };
    } else {
      built = { records: [], acceptedDelta: 0, payoutReadyDelta: 0 };
    }
    const writeRes = writeReceiptBatchAtomic(host.receiptStore, host.jobs, [selfFailReceipt, ...built.records], postEvalNowMs);
    if (!writeRes.ok) return failOnReceiptStoreWrite(writeRes.reason);

    commitRejectedState(host, lease, outcome, workerAnonId, noWorkerPenalty, shouldReopenSlot, finalizePhase2);
    const adv = advanceJobAfterAccept(job, lease, outcome, (j) => host.cancelRoundStragglers(j));
    job.acceptedSlots += built.acceptedDelta;
    job.payoutReadySlots += built.payoutReadyDelta;
    job.pendingRoundLeaseIds.clear();
    if (adv.roundClosed && !job.completed && validatedCheckpoint && publishedCheckpoint) {
      storeValidatedCheckpoint(
        job,
        publishedCheckpoint.roundIndex,
        publishedCheckpoint.weights,
        validatedCheckpoint.computedSha,
        validatedCheckpoint.encodedFrame,
      );
      markCheckpointStored();
    }
    if (jobExpired) host.finalizeExpiredPendingRounds(postEvalNowMs);
    invokePostCommit(postCommitNotify);
    return {
      ...publicOutcome,
      ...(adv.roundClosed ? { roundClosed: true } : {}),
      ...(adv.nextRound !== undefined ? { nextRound: adv.nextRound } : {}),
    };
  }

  const writeRes = writeReceiptBatchAtomic(host.receiptStore, host.jobs, [selfFailReceipt], postEvalNowMs);
  if (!writeRes.ok) return failOnReceiptStoreWrite(writeRes.reason);

  commitRejectedState(host, lease, outcome, workerAnonId, noWorkerPenalty, shouldReopenSlot, finalizePhase2);
  if (jobExpired) host.finalizeExpiredPendingRounds(postEvalNowMs);
  invokePostCommit(postCommitNotify);
  return { ...publicOutcome };
}

export function settleAcceptedSubmission(s: SettlementContext): ForgeSubmissionOutcome {
  const {
    host, job, lease, workerAnonId, outcome, publicOutcome, roundReceipts,
    publishedCheckpoint, postCommitNotify, validatedCheckpoint,
    isDisagg, jobExpired, willCloseRound, postEvalNowMs, finalizePhase2, failOnReceiptStoreWrite, markCheckpointStored,
  } = s;
  let receiptBatch: ForgeLeaseReceiptRecord[] = [];
  let acceptedSlotsDelta = 0;
  let payoutReadySlotsDelta = 0;
  let effectivePayoutReady = false;
  let effectiveAttestation: unknown = undefined;
  let addPendingLease = false;
  let clearPendingLeases = false;

  if (isDisagg && !willCloseRound) {
    receiptBatch = [
      {
        leaseId: lease.leaseId,
        jobHash: lease.jobHash,
        slotIndex: lease.slotIndex,
        roundIndex: lease.roundIndex,
        workerAnonId: lease.workerAnonId,
        status: 'pending',
        payoutReady: false,
        expiresAtUnix: job.manifest.expiresAtUnix + Math.ceil(host.verifyGraceMs / 1000),
      },
    ];
    addPendingLease = true;
  } else if (roundReceipts) {
    const built = buildRoundReceiptBatch(job, roundReceipts);
    receiptBatch = built.records;
    acceptedSlotsDelta = built.acceptedDelta;
    payoutReadySlotsDelta = built.payoutReadyDelta;
    clearPendingLeases = true;
    const selfReceipt = roundReceipts.find((p) => p.leaseId === lease.leaseId);
    const rawAtt = selfReceipt !== undefined ? selfReceipt.attestation : outcome.attestation;
    if (isValidAttestationObject(rawAtt)) {
      effectiveAttestation = rawAtt;
      effectivePayoutReady = (selfReceipt !== undefined ? selfReceipt.payoutReady : outcome.payoutReady) === true;
    }
  } else {
    const hasAttestation = isValidAttestationObject(outcome.attestation);
    const isPayoutReady = hasAttestation && outcome.payoutReady === true;
    effectivePayoutReady = isPayoutReady;
    if (hasAttestation) effectiveAttestation = outcome.attestation;
    const status: ForgeLeaseReceiptStatus = hasAttestation ? 'attested' : 'accepted_unattested';
    receiptBatch.push({
      leaseId: lease.leaseId,
      jobHash: lease.jobHash,
      slotIndex: lease.slotIndex,
      roundIndex: lease.roundIndex,
      workerAnonId: lease.workerAnonId,
      status,
      payoutReady: isPayoutReady,
      ...(hasAttestation ? { attestation: outcome.attestation } : {}),
    });
    acceptedSlotsDelta += 1;
    if (isPayoutReady) payoutReadySlotsDelta += 1;
    if (isDisagg && willCloseRound) {
      for (const pendingId of job.pendingRoundLeaseIds) {
        if (pendingId === lease.leaseId) continue;
        let prev: ForgeLeaseReceiptRecord | undefined;
        try {
          prev = host.receiptStore.get(pendingId);
        } catch (err) {
          return failOnReceiptStoreWrite(`Receipt store read failed: ${sanitizeErrorMessage(err)}`);
        }
        if (prev && prev.status === 'pending') {
          receiptBatch.push({ ...prev, status: 'accepted_unattested', payoutReady: false });
          acceptedSlotsDelta += 1;
        }
      }
      clearPendingLeases = true;
    }
  }

  const writeRes = writeReceiptBatchAtomic(host.receiptStore, host.jobs, receiptBatch, postEvalNowMs);
  if (!writeRes.ok) return failOnReceiptStoreWrite(writeRes.reason);

  finalizePhase2();
  if (outcome.rejectedByzantineWorkers) {
    for (const bad of outcome.rejectedByzantineWorkers) host.chokeWorker(bad);
  }
  host.closeLease(lease, 'completed');
  const rep = host.getOrCreateRep(workerAnonId);
  rep.acceptedCount += 1;
  rep.consecutiveFailures = 0;
  const adv = advanceJobAfterAccept(job, lease, outcome, (j) => host.cancelRoundStragglers(j));
  job.acceptedSlots += acceptedSlotsDelta;
  job.payoutReadySlots += payoutReadySlotsDelta;
  if (addPendingLease) {
    job.pendingRoundLeaseIds.add(lease.leaseId);
    if (jobExpired) host.finalizeExpiredPendingRounds(postEvalNowMs);
  } else if (clearPendingLeases) {
    job.pendingRoundLeaseIds.clear();
  }
  if (adv.roundClosed && !job.completed && validatedCheckpoint && publishedCheckpoint) {
    storeValidatedCheckpoint(
      job,
      publishedCheckpoint.roundIndex,
      publishedCheckpoint.weights,
      validatedCheckpoint.computedSha,
      validatedCheckpoint.encodedFrame,
    );
    markCheckpointStored();
  }
  invokePostCommit(postCommitNotify);
  const { attestation: _rawAtt, payoutReady: _rawPayoutReady, ...sanitizedPublicOutcome } = publicOutcome;
  return {
    ...sanitizedPublicOutcome,
    ...(effectiveAttestation !== undefined ? { attestation: effectiveAttestation } : {}),
    ...(publicOutcome.payoutReady !== undefined || effectivePayoutReady ? { payoutReady: effectivePayoutReady } : {}),
    ...(adv.roundClosed ? { roundClosed: true } : outcome.roundClosed === false ? { roundClosed: false } : {}),
    ...(adv.nextRound !== undefined ? { nextRound: adv.nextRound } : {}),
  };
}
