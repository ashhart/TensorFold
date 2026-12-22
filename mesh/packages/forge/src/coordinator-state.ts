import { createHash, timingSafeEqual } from 'node:crypto';
import { isLowerHex, parseP256PublicKey, sanitizeErrorMessage } from '@tensorfold/core';
import { unpackForgeArtifact, type UnpackedForgeArtifact } from './artifact-format.js';
import {
  ForgeCoordinatorError,
  type ForgeClaimRequest,
  type ForgeJobProgress,
  type ForgeRoundCheckpoint,
  type ForgeSlotLease,
  type ForgeSubmissionContext,
  type ForgeSubmissionOutcome,
} from './coordinator-auth.js';
import {
  FORGE_MAX_SLOTS,
  effectiveRequiredPrivacyTier,
  type DisaggTrainSlotSpec,
  type ForgeJobManifest,
} from './manifest.js';
import { evaluatePrivacyTierMatch, type ForgePrivacyTier, type ForgeTeeQuoteVerifier } from './privacy-tier.js';
import { secureZero } from './types.js';

export type SlotState = 'open' | 'leased' | 'completed' | 'cancelled';
export type LeaseState = 'active' | 'verifying' | 'completed' | 'released' | 'expired' | 'rejected' | 'cancelled';

export interface InternalSlot {
  readonly slotIndex: number;
  readonly roundIndex: number;
  state: SlotState;
  leaseId?: string;
  failures: number;
}

export interface InternalLease {
  readonly leaseId: string;
  readonly jobHash: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly workloadKind: ForgeJobManifest['workloadKind'];
  readonly workerAnonId: string;
  readonly leasedAtMs: number;
  expiresAtMs: number;
  readonly maxDeadlineMs: number;
  readonly verifiedPrivacyTier: ForgePrivacyTier;
  readonly verifiedTeeMeasurement?: string;
  readonly verifiedEnclavePubKeyHex?: string;
  readonly checkpointSha256?: string;
  state: LeaseState;
}

export interface StoredRoundCheckpoint extends ForgeRoundCheckpoint {
  readonly encodedFrame: Uint8Array;
}

export interface InternalJob {
  readonly jobHash: string;
  readonly manifest: ForgeJobManifest;
  readonly slotsPerRound: number;
  readonly targetQuorum: number;
  readonly maxRounds: number;
  currentRound: number;
  completedRounds: number;
  completed: boolean;
  acceptedSlots: number;
  payoutReadySlots: number;
  slots: InternalSlot[];
  readonly roundWorkers: Set<string>;
  readonly pendingRoundLeaseIds: Set<string>;
  readonly checkpoints: Map<number, StoredRoundCheckpoint>;
}

export interface InternalRep {
  acceptedCount: number;
  rejectedCount: number;
  consecutiveFailures: number;
  choked: boolean;
}

export function makeOpenSlots(roundIndex: number, count: number): InternalSlot[] {
  return Array.from({ length: count }, (_, slotIndex) => ({ slotIndex, roundIndex, state: 'open', failures: 0 }));
}

export function createInternalJob(jobHash: string, manifest: ForgeJobManifest): InternalJob {
  let slotsPerRound = manifest.slotCount;
  let targetQuorum = manifest.slotCount;
  let maxRounds = 1;
  if (manifest.workloadKind === 'disagg_train') {
    const spec = manifest.slotSpec as DisaggTrainSlotSpec;
    targetQuorum = spec.targetQuorum;
    slotsPerRound = Math.min(FORGE_MAX_SLOTS, spec.targetQuorum + spec.overcommitExtra);
    maxRounds = spec.maxRounds;
  }
  return {
    jobHash, manifest, slotsPerRound, targetQuorum, maxRounds,
    currentRound: 0, completedRounds: 0, completed: false,
    acceptedSlots: 0, payoutReadySlots: 0,
    slots: makeOpenSlots(0, slotsPerRound),
    roundWorkers: new Set<string>(),
    pendingRoundLeaseIds: new Set<string>(),
    checkpoints: new Map<number, StoredRoundCheckpoint>(),
  };
}

export function assertClaimEligible(
  job: InternalJob | undefined,
  req: ForgeClaimRequest,
  nowMs: number,
  activeLeaseCount: number,
  maxConcurrent: number,
  verifyTeeQuote?: ForgeTeeQuoteVerifier,
  expectedChallengeNonceHex?: string,
): {
  readonly job: InternalJob;
  readonly verifiedPrivacyTier: ForgePrivacyTier;
  readonly verifiedTeeMeasurement?: string;
  readonly verifiedEnclavePubKeyHex?: string;
} {
  if (!job) throw new ForgeCoordinatorError('JobNotFound', 'Unknown forge jobHash');
  if (job.completed) throw new ForgeCoordinatorError('JobCompleted', 'Job is already completed');
  const nowUnix = Math.floor(nowMs / 1000);
  if (nowUnix >= job.manifest.expiresAtUnix) throw new ForgeCoordinatorError('JobExpired', 'Job expired');
  if (!job.manifest.allowedBackends.includes(req.backend) || req.freeMemMib < job.manifest.minFreeMemMib) {
    throw new ForgeCoordinatorError('IncompatibleWorker', 'Worker backend or memory incompatible with job');
  }
  const requiredTier: ForgePrivacyTier = effectiveRequiredPrivacyTier(job.manifest);
  const workerTier: ForgePrivacyTier = req.privacyTier ?? 'public_open';
  const tierMatch = evaluatePrivacyTierMatch({
    requiredTier,
    requiredTeeMeasurements: job.manifest.requiredTeeMeasurements,
    workerTier,
    teeAttestation: req.teeAttestation,
    verifyTeeQuote,
    ...(expectedChallengeNonceHex !== undefined ? { expectedChallengeNonceHex } : {}),
    nowUnix,
  });
  if (!tierMatch.ok) {
    throw new ForgeCoordinatorError('PrivacyTierNotSatisfied', tierMatch.reason);
  }
  if (activeLeaseCount >= maxConcurrent) {
    throw new ForgeCoordinatorError('LeaseLimitReached', 'Worker reached maxConcurrentLeasesPerWorker');
  }
  return {
    job,
    verifiedPrivacyTier: workerTier,
    ...(tierMatch.verifiedTeeMeasurement !== undefined ? { verifiedTeeMeasurement: tierMatch.verifiedTeeMeasurement } : {}),
    ...(tierMatch.verifiedEnclavePubKeyHex !== undefined ? { verifiedEnclavePubKeyHex: tierMatch.verifiedEnclavePubKeyHex } : {}),
  };
}

export function toPublicLease(l: InternalLease): ForgeSlotLease {
  return {
    leaseId: l.leaseId,
    jobHash: l.jobHash,
    slotIndex: l.slotIndex,
    roundIndex: l.roundIndex,
    workloadKind: l.workloadKind,
    workerAnonId: l.workerAnonId,
    leasedAtMs: l.leasedAtMs,
    expiresAtMs: l.expiresAtMs,
    maxDeadlineMs: l.maxDeadlineMs,
    verifiedPrivacyTier: l.verifiedPrivacyTier,
    ...(l.verifiedTeeMeasurement !== undefined ? { verifiedTeeMeasurement: l.verifiedTeeMeasurement } : {}),
    ...(l.verifiedEnclavePubKeyHex !== undefined ? { verifiedEnclavePubKeyHex: l.verifiedEnclavePubKeyHex } : {}),
    ...(l.checkpointSha256 !== undefined ? { checkpointSha256: l.checkpointSha256 } : {}),
  };
}

export function selectNextOpenSlot(slots: readonly InternalSlot[]): InternalSlot | undefined {
  let chosen: InternalSlot | undefined;
  for (const slot of slots) {
    if (slot.state !== 'open') continue;
    if (!chosen || slot.failures < chosen.failures || (slot.failures === chosen.failures && slot.slotIndex < chosen.slotIndex)) {
      chosen = slot;
    }
  }
  return chosen;
}

export function defaultEvaluateSubmission(ctx: ForgeSubmissionContext): ForgeSubmissionOutcome {
  let unpacked: UnpackedForgeArtifact | undefined;
  try {
    unpacked = unpackForgeArtifact(ctx.artifactBytes);
    const h = unpacked.header;
    if (
      h.jobHash !== ctx.lease.jobHash ||
      h.slotIndex !== ctx.lease.slotIndex ||
      h.roundIndex !== ctx.lease.roundIndex ||
      h.workerAnonId !== ctx.lease.workerAnonId ||
      h.workloadKind !== ctx.lease.workloadKind
    ) {
      return { accepted: false, reason: 'Artifact header does not match active lease' };
    }
    if (effectiveRequiredPrivacyTier(ctx.manifest) === 'hardware_tee') {
      if (!ctx.lease.verifiedTeeMeasurement || h.teeMeasurementSha256 !== ctx.lease.verifiedTeeMeasurement) {
        return { accepted: false, byzantine: true, reason: 'Artifact teeMeasurementSha256 does not match attested TEE lease' };
      }
      if (!ctx.lease.verifiedEnclavePubKeyHex || !isLowerHex(ctx.lease.verifiedEnclavePubKeyHex, 64)) {
        return { accepted: false, byzantine: true, reason: 'Missing attested TEE enclavePubKeyHex on lease' };
      }
      try {
        parseP256PublicKey(h.witnessSigningPubKeyHex);
      } catch {
        return { accepted: false, byzantine: true, reason: 'Invalid witnessSigningPubKeyHex' };
      }
      const derivedBinding = createHash('sha256').update(Buffer.from(h.witnessSigningPubKeyHex, 'hex')).digest();
      if (!timingSafeEqual(derivedBinding, Buffer.from(ctx.lease.verifiedEnclavePubKeyHex, 'hex'))) {
        return { accepted: false, byzantine: true, reason: 'Artifact witnessSigningPubKeyHex does not match attested TEE enclavePubKeyHex' };
      }
    }
    return { accepted: true };
  } catch (err) {
    return { accepted: false, reason: sanitizeErrorMessage(err) };
  } finally {
    if (unpacked) {
      for (const t of unpacked.tensors) secureZero(t.data);
    }
  }
}

export function buildJobProgress(job: InternalJob, chokedWorkersCount: number): ForgeJobProgress {
  let open = 0, leased = 0, completed = 0;
  for (const s of job.slots) {
    if (s.state === 'open') open++;
    else if (s.state === 'leased') leased++;
    else if (s.state === 'completed') completed++;
  }
  const expectedPayoutSlots = job.acceptedSlots > 0 ? job.acceptedSlots : job.targetQuorum;
  const currentCheckpointSha256 = job.checkpoints.get(job.currentRound)?.checkpointSha256;
  return {
    jobHash: job.jobHash,
    jobId: job.manifest.jobId,
    workloadKind: job.manifest.workloadKind,
    open, leased, completed,
    totalSlots: job.slots.length,
    currentRound: job.currentRound,
    maxRounds: job.maxRounds,
    completedRounds: job.completedRounds,
    jobCompleted: job.completed,
    payoutReadySlots: job.payoutReadySlots,
    payoutReady: job.completed && job.payoutReadySlots >= expectedPayoutSlots,
    ...(currentCheckpointSha256 !== undefined ? { currentCheckpointSha256 } : {}),
    chokedWorkersCount,
  };
}

export function advanceJobAfterAccept(
  job: InternalJob,
  lease: InternalLease,
  outcome: ForgeSubmissionOutcome,
  cancelStragglers: (j: InternalJob) => void,
): { readonly roundClosed: boolean; readonly nextRound?: number } {
  if (job.currentRound !== lease.roundIndex || job.completed) {
    return { roundClosed: false };
  }

  const slot = job.slots[lease.slotIndex];
  if (outcome.accepted && slot && slot.leaseId === lease.leaseId) {
    slot.state = 'completed';
  }

  const completedInRound = job.slots.reduce((n, s) => n + (s.state === 'completed' ? 1 : 0), 0);
  let roundClosed = false;
  let nextRound: number | undefined;

  if (job.manifest.workloadKind === 'disagg_train') {
    const shouldClose = outcome.roundClosed ?? (completedInRound >= job.targetQuorum);
    if (shouldClose) {
      roundClosed = true;
      cancelStragglers(job);
      job.roundWorkers.clear();
      job.completedRounds += 1;
      const candidateNext =
        outcome.nextRound !== undefined && Number.isSafeInteger(outcome.nextRound) && outcome.nextRound > job.currentRound
          ? outcome.nextRound
          : job.currentRound + 1;
      if (candidateNext < job.maxRounds) {
        job.currentRound = candidateNext;
        job.slots = makeOpenSlots(candidateNext, job.slotsPerRound);
        nextRound = candidateNext;
      } else {
        job.completed = true;
        nextRound = undefined;
      }
    }
  } else if (completedInRound >= job.targetQuorum) {
    job.completedRounds = 1;
    job.completed = true;
  }
  return { roundClosed, ...(nextRound !== undefined ? { nextRound } : {}) };
}
