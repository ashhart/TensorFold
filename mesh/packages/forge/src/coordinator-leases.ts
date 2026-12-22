import { randomBytes } from 'node:crypto';
import type { ZeroLogLogger } from '@tensorfold/core';
import { isLowerHex } from '@tensorfold/core';
import { recordLeaseReceipt } from './coordinator-receipts.js';
import {
  assertClaimEligible,
  selectNextOpenSlot,
  toPublicLease,
  type InternalJob,
  type InternalLease,
  type InternalRep,
  type LeaseState,
} from './coordinator-state.js';
import type { ForgeSybilGuard } from './coordinator-sybil.js';
import {
  ForgeCoordinatorError,
  assertSafeId,
  assertValidTimestamp,
  validateClaimShape,
  type ForgeClaimRequest,
  type ForgeReceiptStore,
  type ForgeSlotLease,
} from './coordinator-types.js';
import { effectiveRequiredPrivacyTier } from './manifest.js';
import { STAGE_ACTIVE, type ForgeStageState } from './preemption.js';
import type { ForgeTeeQuoteVerifier } from './privacy-tier.js';

const MAX_IDEMPOTENCY_ENTRIES = 16_384;
const MAX_CLOSED_LEASES = 16_384;
const MAX_TRACKED_WORKERS = 16_384;

export interface CoordinatorLedger {
  readonly defaultLeaseMs: number;
  readonly verifyGraceMs: number;
  readonly maxConcurrentLeasesPerWorker: number;
  readonly verifyTeeQuote?: ForgeTeeQuoteVerifier;
  readonly requireTeeChallengeNonce: boolean;
  readonly allowSchedulingOnlyMode: boolean;
  readonly hasSubmissionEvaluator: boolean;
  readonly sybil: ForgeSybilGuard;
  readonly logger: ZeroLogLogger;
  readonly jobs: Map<string, InternalJob>;
  readonly activeLeases: Map<string, InternalLease>;
  readonly closedLeases: Map<string, InternalLease>;
  readonly receiptStore: ForgeReceiptStore;
  readonly workerActiveLeases: Map<string, Set<string>>;
  readonly idempotency: Map<string, string>;
  readonly teeChallenges: Map<string, { readonly workerAnonId: string; readonly expiresAtMs: number }>;
  readonly reputation: Map<string, InternalRep>;
  readonly chokedWorkers: Set<string>;
  readonly getStageState: () => ForgeStageState;
  readonly finalizeExpiredPendingRounds: (nowMs: number) => void;
}

export function requireOwnedLease(ledger: CoordinatorLedger, leaseId: string, workerAnonId: string): InternalLease {
  if (typeof leaseId !== 'string' || !isLowerHex(leaseId, 32)) throw new ForgeCoordinatorError('LeaseNotFound', 'Unknown leaseId');
  const lease = ledger.activeLeases.get(leaseId) ?? ledger.closedLeases.get(leaseId);
  if (!lease) throw new ForgeCoordinatorError('LeaseNotFound', 'Unknown leaseId');
  if (lease.workerAnonId !== workerAnonId) throw new ForgeCoordinatorError('UnauthorizedWorker', 'Lease belongs to another worker');
  return lease;
}

export function closeLease(
  ledger: CoordinatorLedger,
  lease: InternalLease,
  nextState: Exclude<LeaseState, 'active' | 'verifying'>,
): void {
  lease.state = nextState;
  ledger.activeLeases.delete(lease.leaseId);
  const active = ledger.workerActiveLeases.get(lease.workerAnonId);
  if (active) {
    active.delete(lease.leaseId);
    if (active.size === 0) ledger.workerActiveLeases.delete(lease.workerAnonId);
  }
  if (ledger.closedLeases.has(lease.leaseId)) ledger.closedLeases.delete(lease.leaseId);
  if (ledger.closedLeases.size >= MAX_CLOSED_LEASES) {
    const oldest = ledger.closedLeases.keys().next().value;
    if (oldest !== undefined) ledger.closedLeases.delete(oldest);
  }
  ledger.closedLeases.set(lease.leaseId, lease);
}

export function transitionLeaseOut(
  ledger: CoordinatorLedger,
  lease: InternalLease,
  nextState: Exclude<LeaseState, 'active' | 'verifying'>,
  reopenSlot: boolean,
): void {
  closeLease(ledger, lease, nextState);
  const job = ledger.jobs.get(lease.jobHash);
  if (!job || job.completed || job.currentRound !== lease.roundIndex) return;
  if (job.manifest.workloadKind === 'disagg_train' && nextState !== 'completed') {
    job.roundWorkers.delete(lease.workerAnonId);
  }
  const slot = job.slots[lease.slotIndex];
  if (slot && slot.leaseId === lease.leaseId && slot.state === 'leased') {
    slot.state = reopenSlot ? 'open' : 'cancelled';
    slot.leaseId = undefined;
    if (nextState === 'rejected' || nextState === 'expired') slot.failures += 1;
  }
}

export function cancelRoundStragglers(ledger: CoordinatorLedger, job: InternalJob): void {
  for (const slot of job.slots) {
    if (slot.state === 'leased' && slot.leaseId) {
      const s = ledger.activeLeases.get(slot.leaseId);
      if (s && (s.state === 'active' || s.state === 'verifying')) closeLease(ledger, s, 'cancelled');
      slot.state = 'cancelled';
      slot.leaseId = undefined;
    } else if (slot.state === 'open') {
      slot.state = 'cancelled';
    }
  }
}

export function getOrCreateRep(ledger: CoordinatorLedger, workerAnonId: string): InternalRep {
  let rep = ledger.reputation.get(workerAnonId);
  if (!rep) {
    if (ledger.reputation.size >= MAX_TRACKED_WORKERS) {
      let evictKey: string | undefined;
      for (const [k, v] of ledger.reputation) {
        if (!v.choked) { evictKey = k; break; }
      }
      if (evictKey === undefined) evictKey = ledger.reputation.keys().next().value;
      if (evictKey !== undefined) ledger.reputation.delete(evictKey);
    }
    rep = { acceptedCount: 0, rejectedCount: 0, consecutiveFailures: 0, choked: false };
    ledger.reputation.set(workerAnonId, rep);
  }
  return rep;
}

export function chokeWorker(ledger: CoordinatorLedger, workerAnonId: string): void {
  if (!ledger.chokedWorkers.has(workerAnonId)) {
    if (ledger.chokedWorkers.size >= MAX_TRACKED_WORKERS) {
      const oldest = ledger.chokedWorkers.values().next().value;
      if (oldest !== undefined) {
        ledger.chokedWorkers.delete(oldest);
        const oldestRep = ledger.reputation.get(oldest);
        if (oldestRep) oldestRep.choked = false;
      }
    }
    ledger.chokedWorkers.add(workerAnonId);
  }
  getOrCreateRep(ledger, workerAnonId).choked = true;
  const active = ledger.workerActiveLeases.get(workerAnonId);
  if (active) {
    for (const id of [...active]) {
      const l = ledger.activeLeases.get(id);
      if (l && (l.state === 'active' || l.state === 'verifying')) {
        transitionLeaseOut(ledger, l, 'cancelled', true);
      }
    }
  }
}

export function reclaimExpiredLeasesFromLedger(ledger: CoordinatorLedger, nowMs: number): number {
  assertValidTimestamp(nowMs, 'nowMs');
  let reclaimed = 0;
  for (const lease of [...ledger.activeLeases.values()]) {
    if (lease.state === 'active' && (nowMs >= lease.expiresAtMs || nowMs >= lease.maxDeadlineMs)) {
      const job = ledger.jobs.get(lease.jobHash);
      transitionLeaseOut(ledger, lease, 'expired', job !== undefined && nowMs < job.manifest.expiresAtUnix * 1000);
      reclaimed++;
    } else if (lease.state === 'verifying' && nowMs >= lease.maxDeadlineMs + ledger.verifyGraceMs) {
      const job = ledger.jobs.get(lease.jobHash);
      transitionLeaseOut(ledger, lease, 'expired', job !== undefined && nowMs < job.manifest.expiresAtUnix * 1000);
      try {
        recordLeaseReceipt(
          ledger.receiptStore,
          ledger.jobs,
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
          nowMs,
        );
      } catch {
        // Best-effort expiry receipt write during lease reclamation.
      }
      reclaimed++;
    }
  }
  ledger.finalizeExpiredPendingRounds(nowMs);
  return reclaimed;
}

export function claimSlotFromLedger(ledger: CoordinatorLedger, request: ForgeClaimRequest, defaultNowMs: () => number): ForgeSlotLease | null {
  validateClaimShape(request);
  const nowMs = assertValidTimestamp(request.nowMs ?? defaultNowMs(), 'nowMs');
  reclaimExpiredLeasesFromLedger(ledger, nowMs);
  if (ledger.getStageState() !== STAGE_ACTIVE) return null;

  const idemKey = `${request.workerAnonId}\0${request.jobHash}\0${request.claimRequestId}`;
  const priorId = ledger.idempotency.get(idemKey);
  if (priorId !== undefined) {
    const prior = ledger.activeLeases.get(priorId);
    if (
      prior &&
      prior.state === 'active' &&
      prior.workerAnonId === request.workerAnonId &&
      prior.jobHash === request.jobHash &&
      nowMs < prior.expiresAtMs &&
      nowMs < prior.maxDeadlineMs
    ) {
      return toPublicLease(prior);
    }
    throw new ForgeCoordinatorError('DuplicateClaimRequest', 'claimRequestId was already used');
  }
  if (ledger.chokedWorkers.has(request.workerAnonId)) throw new ForgeCoordinatorError('WorkerChoked', 'Worker is choked');
  const activeSet = ledger.workerActiveLeases.get(request.workerAnonId);
  const candidateJob = ledger.jobs.get(request.jobHash);
  let expectedChallengeNonceHex: string | undefined;
  if (candidateJob && ledger.requireTeeChallengeNonce && effectiveRequiredPrivacyTier(candidateJob.manifest) === 'hardware_tee') {
    const rawNonce = request.teeAttestation?.challengeNonceHex;
    if (typeof rawNonce !== 'string') {
      throw new ForgeCoordinatorError('PrivacyTierNotSatisfied', 'TEE attestation requires fresh coordinator challengeNonceHex');
    }
    const challengeEntry = ledger.teeChallenges.get(rawNonce);
    if (!challengeEntry || nowMs >= challengeEntry.expiresAtMs) {
      if (challengeEntry) ledger.teeChallenges.delete(rawNonce);
      throw new ForgeCoordinatorError('PrivacyTierNotSatisfied', 'TEE challengeNonceHex is unknown, expired, or already used');
    }
    if (challengeEntry.workerAnonId !== request.workerAnonId) {
      throw new ForgeCoordinatorError('PrivacyTierNotSatisfied', 'TEE challengeNonceHex was issued to a different worker');
    }
    expectedChallengeNonceHex = rawNonce;
  }
  const { job, verifiedPrivacyTier, verifiedTeeMeasurement, verifiedEnclavePubKeyHex } = assertClaimEligible(
    candidateJob,
    request,
    nowMs,
    activeSet?.size ?? 0,
    ledger.maxConcurrentLeasesPerWorker,
    ledger.verifyTeeQuote,
    expectedChallengeNonceHex,
  );
  if (job.manifest.workloadKind === 'disagg_train' && job.roundWorkers.has(request.workerAnonId)) return null;
  const chosen = selectNextOpenSlot(job.slots);
  if (!chosen) return null;

  const maxDeadlineMs = Math.min(nowMs + job.manifest.maxLeaseMs, job.manifest.expiresAtUnix * 1000);
  if (maxDeadlineMs <= nowMs) throw new ForgeCoordinatorError('JobExpired', 'Forge job has expired');

  if (ledger.hasSubmissionEvaluator || !ledger.allowSchedulingOnlyMode) {
    const capacity = ledger.receiptStore.getProtectedCapacity?.(Math.floor(nowMs / 1000));
    if (capacity !== undefined) {
      let pendingObligations = ledger.activeLeases.size;
      for (const j of ledger.jobs.values()) {
        if (!j.completed) pendingObligations += j.pendingRoundLeaseIds.size;
      }
      if (pendingObligations >= capacity.available) {
        throw new ForgeCoordinatorError(
          'ReceiptStoreFull',
          'Protected receipt store has no remaining capacity for new unexpired receipts',
        );
      }
    }
  }

  ledger.sybil.verifyClaimCredential(request, nowMs);
  if (expectedChallengeNonceHex !== undefined) ledger.teeChallenges.delete(expectedChallengeNonceHex);

  const leaseId = randomBytes(16).toString('hex');
  const initialMs = Math.min(request.leaseMs ?? ledger.defaultLeaseMs, job.manifest.maxLeaseMs);
  const expiresAtMs = Math.min(maxDeadlineMs, nowMs + initialMs);
  const checkpointSha256 = job.checkpoints.get(job.currentRound)?.checkpointSha256;
  const lease: InternalLease = {
    leaseId, jobHash: job.jobHash, slotIndex: chosen.slotIndex, roundIndex: job.currentRound,
    workloadKind: job.manifest.workloadKind, workerAnonId: request.workerAnonId,
    leasedAtMs: nowMs, expiresAtMs, maxDeadlineMs, verifiedPrivacyTier,
    ...(verifiedTeeMeasurement !== undefined ? { verifiedTeeMeasurement } : {}),
    ...(verifiedEnclavePubKeyHex !== undefined ? { verifiedEnclavePubKeyHex } : {}),
    ...(checkpointSha256 !== undefined ? { checkpointSha256 } : {}),
    state: 'active',
  };
  chosen.state = 'leased';
  chosen.leaseId = leaseId;
  if (job.manifest.workloadKind === 'disagg_train') job.roundWorkers.add(request.workerAnonId);
  ledger.activeLeases.set(leaseId, lease);
  if (!activeSet) ledger.workerActiveLeases.set(request.workerAnonId, new Set([leaseId]));
  else activeSet.add(leaseId);
  if (ledger.idempotency.size >= MAX_IDEMPOTENCY_ENTRIES) {
    const oldest = ledger.idempotency.keys().next().value;
    if (oldest !== undefined) ledger.idempotency.delete(oldest);
  }
  ledger.idempotency.set(idemKey, leaseId);
  ledger.logger.info('slot_claimed', { jobHash: job.jobHash, slotIndex: chosen.slotIndex, roundIndex: job.currentRound });
  return toPublicLease(lease);
}

export function heartbeatLeaseInLedger(
  ledger: CoordinatorLedger,
  leaseId: string,
  workerAnonId: string,
  nowMs: number,
  extendMs?: number,
): ForgeSlotLease {
  assertSafeId(workerAnonId, 'workerAnonId');
  assertValidTimestamp(nowMs, 'nowMs');
  const lease = requireOwnedLease(ledger, leaseId, workerAnonId);
  if (lease.state !== 'active') throw new ForgeCoordinatorError('LeaseClosed', `Lease is ${lease.state}`);
  const job = ledger.jobs.get(lease.jobHash);
  if (!job || nowMs >= job.manifest.expiresAtUnix * 1000 || nowMs >= lease.expiresAtMs || nowMs >= lease.maxDeadlineMs) {
    transitionLeaseOut(ledger, lease, 'expired', job !== undefined && nowMs < job.manifest.expiresAtUnix * 1000);
    ledger.finalizeExpiredPendingRounds(nowMs);
    throw new ForgeCoordinatorError('LeaseExpired', 'Lease has expired');
  }
  const delta = extendMs !== undefined && Number.isSafeInteger(extendMs) && extendMs > 0 ? extendMs : ledger.defaultLeaseMs;
  lease.expiresAtMs = Math.min(lease.maxDeadlineMs, Math.max(lease.expiresAtMs, nowMs + delta));
  return toPublicLease(lease);
}

export function releaseLeaseInLedger(ledger: CoordinatorLedger, leaseId: string, workerAnonId: string): boolean {
  assertSafeId(workerAnonId, 'workerAnonId');
  const lease = requireOwnedLease(ledger, leaseId, workerAnonId);
  if (lease.state !== 'active') return false;
  transitionLeaseOut(ledger, lease, 'released', true);
  ledger.logger.info('lease_released', { jobHash: lease.jobHash, slotIndex: lease.slotIndex });
  return true;
}
