import { isLowerHex, sanitizeErrorMessage } from '@tensorfold/core';
import {
  cloneLeaseReceipt,
  extractAttestationExpiryUnix,
  isValidAttestationObject,
} from './coordinator-receipt-store.js';
import type { InternalJob } from './coordinator-state.js';
import {
  ForgeCoordinatorError,
  assertSafeId,
  assertValidTimestamp,
  type ForgeLeaseReceiptRecord,
  type ForgeLeaseReceiptStatus,
  type ForgeReceiptStore,
  type ForgeRoundParticipantOutcome,
} from './coordinator-types.js';
import { FORGE_CLAIM_GRACE_PERIOD_SEC } from './types.js';

export function normalizeReceiptRecord(
  jobs: ReadonlyMap<string, InternalJob>,
  record: ForgeLeaseReceiptRecord,
  nowMs: number,
): ForgeLeaseReceiptRecord {
  const expiresAtUnix =
    record.expiresAtUnix ??
    extractAttestationExpiryUnix(record.attestation) ??
    (jobs.get(record.jobHash)?.manifest.expiresAtUnix ?? Math.floor(nowMs / 1000)) + FORGE_CLAIM_GRACE_PERIOD_SEC;
  return cloneLeaseReceipt({ ...record, expiresAtUnix });
}

export function recordLeaseReceipt(
  receiptStore: ForgeReceiptStore,
  jobs: ReadonlyMap<string, InternalJob>,
  record: ForgeLeaseReceiptRecord,
  nowMs: number,
): void {
  const clean = normalizeReceiptRecord(jobs, record, nowMs);
  receiptStore.set(clean.leaseId, clean, Math.floor(nowMs / 1000));
}

export function writeReceiptBatchAtomic(
  receiptStore: ForgeReceiptStore,
  jobs: ReadonlyMap<string, InternalJob>,
  records: readonly ForgeLeaseReceiptRecord[],
  nowMs: number,
): { readonly ok: true } | { readonly ok: false; readonly reason: string } {
  if (records.length === 0) return { ok: true };
  const nowUnix = Math.floor(nowMs / 1000);
  const deduped = new Map<string, ForgeLeaseReceiptRecord>();
  for (const rec of records) {
    if (!isLowerHex(rec.leaseId, 32)) continue;
    deduped.set(rec.leaseId, normalizeReceiptRecord(jobs, rec, nowMs));
  }
  const batch = Array.from(deduped.values());
  if (batch.length === 0) return { ok: true };
  const prior: Array<{ readonly leaseId: string; readonly prev: ForgeLeaseReceiptRecord | undefined }> = [];
  for (const rec of batch) {
    try {
      prior.push({ leaseId: rec.leaseId, prev: receiptStore.get(rec.leaseId) });
    } catch (err) {
      return { ok: false, reason: `Receipt store read failed: ${sanitizeErrorMessage(err)}` };
    }
  }
  for (let i = 0; i < batch.length; i++) {
    const rec = batch[i]!;
    try {
      receiptStore.set(rec.leaseId, rec, nowUnix);
    } catch (err) {
      for (let j = i - 1; j >= 0; j--) {
        const rollbackEntry = prior[j]!;
        try {
          if (rollbackEntry.prev !== undefined) {
            receiptStore.set(rollbackEntry.leaseId, rollbackEntry.prev, nowUnix);
          } else {
            receiptStore.delete(rollbackEntry.leaseId);
          }
        } catch {
          // Best-effort rollback of partial batch writes.
        }
      }
      return { ok: false, reason: `Receipt store write failed: ${sanitizeErrorMessage(err)}` };
    }
  }
  return { ok: true };
}

export function buildRoundReceiptBatch(
  job: InternalJob,
  roundReceipts: readonly ForgeRoundParticipantOutcome[],
): {
  readonly records: ForgeLeaseReceiptRecord[];
  readonly acceptedDelta: number;
  readonly payoutReadyDelta: number;
} {
  const records: ForgeLeaseReceiptRecord[] = [];
  let acceptedDelta = 0;
  let payoutReadyDelta = 0;
  for (const p of roundReceipts) {
    const accepted = p.accepted === true;
    const hasAttestation = accepted && isValidAttestationObject(p.attestation);
    const payoutReady = hasAttestation && p.payoutReady === true;
    const status: ForgeLeaseReceiptStatus = accepted
      ? (hasAttestation ? 'attested' : 'accepted_unattested')
      : 'rejected';
    if (isLowerHex(p.leaseId, 32)) {
      records.push({
        leaseId: p.leaseId,
        jobHash: job.jobHash,
        slotIndex: p.slotIndex,
        roundIndex: p.roundIndex,
        workerAnonId: p.workerAnonId,
        status,
        payoutReady,
        ...(hasAttestation ? { attestation: p.attestation } : {}),
        ...(!accepted && p.reason !== undefined ? { reason: p.reason } : {}),
      });
    }
    if (accepted) {
      acceptedDelta += 1;
      if (payoutReady) payoutReadyDelta += 1;
    }
  }
  return { records, acceptedDelta, payoutReadyDelta };
}

export function buildPendingRejectBatch(
  receiptStore: ForgeReceiptStore,
  job: InternalJob,
  reason: string,
): { readonly ok: true; readonly records: ForgeLeaseReceiptRecord[] } | { readonly ok: false; readonly reason: string } {
  const records: ForgeLeaseReceiptRecord[] = [];
  for (const pendingId of job.pendingRoundLeaseIds) {
    let prev: ForgeLeaseReceiptRecord | undefined;
    try {
      prev = receiptStore.get(pendingId);
    } catch (err) {
      return { ok: false, reason: `Receipt store read failed: ${sanitizeErrorMessage(err)}` };
    }
    if (prev && prev.status === 'pending') {
      records.push({
        ...prev,
        status: 'rejected',
        payoutReady: false,
        reason,
      });
    }
  }
  return { ok: true, records };
}

export function finalizeExpiredPendingRounds(
  receiptStore: ForgeReceiptStore,
  jobs: ReadonlyMap<string, InternalJob>,
  hasActiveOrVerifyingLease: (jobHash: string) => boolean,
  nowMs: number,
): void {
  for (const job of jobs.values()) {
    if (job.completed || job.manifest.workloadKind !== 'disagg_train' || job.pendingRoundLeaseIds.size === 0) {
      continue;
    }
    if (nowMs < job.manifest.expiresAtUnix * 1000) continue;
    if (hasActiveOrVerifyingLease(job.jobHash)) continue;
    for (const pendingId of [...job.pendingRoundLeaseIds]) {
      try {
        const prev = receiptStore.get(pendingId);
        if (prev && prev.status === 'pending') {
          recordLeaseReceipt(
            receiptStore,
            jobs,
            {
              ...prev,
              status: 'expired',
              payoutReady: false,
              reason: 'Job expired before round reached quorum',
            },
            nowMs,
          );
        }
        job.pendingRoundLeaseIds.delete(pendingId);
      } catch {
        // Best-effort expiry transition; retry on next reclamation or read-time fallback.
      }
    }
  }
}

export function readLeaseReceipt(
  host: {
    readonly jobs: ReadonlyMap<string, InternalJob>;
    readonly receiptStore: ForgeReceiptStore;
    readonly reclaimExpiredLeases: (nowMs: number) => number;
    readonly hasActiveOrVerifyingLease: (jobHash: string) => boolean;
  },
  leaseId: string,
  workerAnonId: string,
  nowMs: number,
): ForgeLeaseReceiptRecord {
  assertSafeId(workerAnonId, 'workerAnonId');
  const validNowMs = assertValidTimestamp(nowMs, 'nowMs');
  host.reclaimExpiredLeases(validNowMs);
  if (typeof leaseId !== 'string' || !isLowerHex(leaseId, 32)) {
    throw new ForgeCoordinatorError('LeaseNotFound', 'Unknown leaseId');
  }
  const rec = host.receiptStore.get(leaseId);
  if (!rec) throw new ForgeCoordinatorError('LeaseNotFound', 'Unknown leaseId');
  if (rec.workerAnonId !== workerAnonId) {
    throw new ForgeCoordinatorError('UnauthorizedWorker', 'Receipt belongs to another worker');
  }
  if (rec.status === 'pending') {
    const job = host.jobs.get(rec.jobHash);
    const isTrackedByLiveJob = job !== undefined && job.pendingRoundLeaseIds.has(rec.leaseId);
    const hasActiveOrVerifying = host.hasActiveOrVerifyingLease(rec.jobHash);
    const nowUnix = Math.floor(validNowMs / 1000);
    const pastReceiptDeadline = rec.expiresAtUnix !== undefined && nowUnix >= rec.expiresAtUnix;
    const pastJobDeadline = job !== undefined && !job.completed && validNowMs >= job.manifest.expiresAtUnix * 1000;
    const jobAlreadyCompleted = job !== undefined && job.completed;
    const roundAlreadyPassed = job !== undefined && job.currentRound > rec.roundIndex;
    const shouldExpire = isTrackedByLiveJob
      ? !hasActiveOrVerifying && (pastJobDeadline || pastReceiptDeadline)
      : jobAlreadyCompleted || roundAlreadyPassed || pastReceiptDeadline || (!hasActiveOrVerifying && pastJobDeadline);
    if (shouldExpire) {
      const expiredRec: ForgeLeaseReceiptRecord = {
        ...rec,
        status: 'expired',
        payoutReady: false,
        reason: 'Job expired before round reached quorum',
      };
      try {
        recordLeaseReceipt(host.receiptStore, host.jobs, expiredRec, validNowMs);
      } catch {
        // Best-effort persistence on read-time expiration.
      }
      job?.pendingRoundLeaseIds.delete(rec.leaseId);
      return cloneLeaseReceipt(expiredRec);
    }
  }
  return cloneLeaseReceipt(rec);
}
