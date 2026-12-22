import { isLowerHex } from '@tensorfold/core';
import type {
  BoundedNonceCache,
  HashcashChallenge,
  ScopedVoucherKey,
  SpentVoucherStoreLike,
  UnblindedVoucher,
  VoucherIssuerPublicKey,
} from '@tensorfold/privacy';
import type { ForgeJobManifest } from './manifest.js';
import {
  isForgePrivacyTier,
  type ForgePrivacyTier,
  type ForgeTeeAttestationQuote,
} from './privacy-tier.js';
import {
  isForgeBackendKind,
  type ForgeBackendKind,
  type ForgeWorkloadKind,
} from './types.js';

export type ForgeCoordinatorErrorCode =
  | 'InvalidRequest'
  | 'InvalidConfig'
  | 'EvaluatorRequired'
  | 'JobAlreadyExists'
  | 'JobNotFound'
  | 'JobExpired'
  | 'JobCompleted'
  | 'WorkerChoked'
  | 'IncompatibleWorker'
  | 'PrivacyTierNotSatisfied'
  | 'LeaseLimitReached'
  | 'DuplicateClaimRequest'
  | 'SybilCheckFailed'
  | 'PowNotEnabled'
  | 'LeaseNotFound'
  | 'LeaseExpired'
  | 'LeaseClosed'
  | 'UnauthorizedWorker'
  | 'SubmissionInProgress'
  | 'CheckpointNotFound'
  | 'ReceiptStoreFull';

export class ForgeCoordinatorError extends Error {
  readonly code: ForgeCoordinatorErrorCode;

  constructor(code: ForgeCoordinatorErrorCode, message?: string) {
    super(message ?? `Forge coordinator error: ${code}`);
    this.name = 'ForgeCoordinatorError';
    this.code = code;
  }
}

export interface ForgePowProof {
  readonly challenge: HashcashChallenge;
  readonly counter: number;
}

export interface ForgeClaimRequest {
  readonly jobHash: string;
  readonly workerAnonId: string;
  readonly backend: ForgeBackendKind;
  readonly freeMemMib: number;
  readonly claimRequestId: string;
  readonly privacyTier?: ForgePrivacyTier;
  readonly teeAttestation?: ForgeTeeAttestationQuote;
  readonly leaseMs?: number;
  readonly pow?: ForgePowProof;
  readonly voucher?: UnblindedVoucher;
  readonly nowMs?: number;
}

export interface ForgeSlotLease {
  readonly leaseId: string;
  readonly jobHash: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly workloadKind: ForgeWorkloadKind;
  readonly workerAnonId: string;
  readonly leasedAtMs: number;
  readonly expiresAtMs: number;
  readonly maxDeadlineMs: number;
  readonly verifiedPrivacyTier?: ForgePrivacyTier;
  readonly verifiedTeeMeasurement?: string;
  readonly verifiedEnclavePubKeyHex?: string;
  readonly checkpointSha256?: string;
}

export interface ForgeRoundCheckpoint {
  readonly jobHash: string;
  readonly roundIndex: number;
  readonly checkpointSha256: string;
  readonly totalParams: number;
  readonly weights: Float32Array;
}

export type ForgeLeaseReceiptStatus =
  | 'pending'
  | 'accepted_unattested'
  | 'attested'
  | 'rejected'
  | 'expired';

export interface ForgeLeaseReceiptRecord {
  readonly leaseId: string;
  readonly jobHash: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly workerAnonId: string;
  readonly status: ForgeLeaseReceiptStatus;
  readonly payoutReady: boolean;
  readonly attestation?: unknown;
  readonly reason?: string;
  readonly expiresAtUnix?: number;
}

export interface ForgeReceiptStoreCapacity {
  readonly used: number;
  readonly max: number;
  readonly available: number;
}

export interface ForgeReceiptStore {
  get(leaseId: string): ForgeLeaseReceiptRecord | undefined;
  set(leaseId: string, record: ForgeLeaseReceiptRecord, nowUnix?: number): void;
  delete(leaseId: string): boolean;
  getProtectedCapacity?(nowUnix?: number): ForgeReceiptStoreCapacity | undefined;
  entries?(): IterableIterator<[string, ForgeLeaseReceiptRecord]>;
  readonly size?: number;
  clear?(): void;
}

export interface ForgeRoundParticipantOutcome {
  readonly leaseId: string;
  readonly workerAnonId: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly accepted: boolean;
  readonly payoutReady: boolean;
  readonly attestation?: unknown;
  readonly reason?: string;
}

export interface ForgeSubmitArtifactRequest {
  readonly leaseId: string;
  readonly workerAnonId: string;
  readonly artifactBytes: Uint8Array;
  readonly nowMs?: number;
}

export interface ForgeSubmissionContext {
  readonly manifest: ForgeJobManifest;
  readonly lease: ForgeSlotLease;
  readonly artifactBytes: Uint8Array;
  readonly nowMs: number;
  readonly isLeaseActiveForCommit?: () => boolean;
  readonly deferCommit?: boolean;
  readonly twoPhaseCommit?: boolean;
}

export interface ForgeSubmissionOutcome {
  readonly accepted: boolean;
  readonly reason?: string;
  readonly byzantine?: boolean;
  readonly infraFailure?: boolean;
  readonly nonPenalizing?: boolean;
  readonly roundClosed?: boolean;
  readonly roundAborted?: boolean;
  readonly nextRound?: number;
  readonly rejectedByzantineWorkers?: readonly string[];
  readonly attestation?: unknown;
  readonly payoutReady?: boolean;
  readonly commit?: (shouldCommit?: boolean) => ForgeSubmissionOutcome;
  readonly finalizeCommit?: () => void;
  readonly rollbackCommit?: () => void;
  readonly roundReceipts?: readonly ForgeRoundParticipantOutcome[];
  readonly publishedCheckpoint?: ForgeRoundCheckpoint;
  readonly postCommitNotify?: () => void;
}

export interface ForgeJobProgress {
  readonly jobHash: string;
  readonly jobId: string;
  readonly workloadKind: ForgeWorkloadKind;
  readonly open: number;
  readonly leased: number;
  readonly completed: number;
  readonly totalSlots: number;
  readonly currentRound: number;
  readonly maxRounds: number;
  readonly completedRounds: number;
  readonly jobCompleted: boolean;
  readonly payoutReadySlots: number;
  readonly payoutReady: boolean;
  readonly currentCheckpointSha256?: string;
  readonly chokedWorkersCount: number;
}

export interface ForgeWorkerReputation {
  readonly workerAnonId: string;
  readonly acceptedCount: number;
  readonly rejectedCount: number;
  readonly consecutiveFailures: number;
  readonly choked: boolean;
}

export interface ForgeSybilConfig {
  readonly powSecret?: Uint8Array;
  readonly powDifficultyBits?: number;
  readonly powTtlMs?: number;
  readonly powResource?: string;
  readonly powSpentCache?: BoundedNonceCache;
  readonly voucherScopedKeys?: readonly ScopedVoucherKey[];
  readonly voucherIssuerPubKey?: VoucherIssuerPublicKey;
  readonly spentVoucherStore?: SpentVoucherStoreLike;
  readonly voucherExpectedTierId?: string;
  readonly voucherCurrentEpoch?: number;
  readonly voucherMinEpoch?: number;
  readonly voucherMaxEpoch?: number;
}

const ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;

export function assertSafeId(value: unknown, field: string): string {
  if (typeof value !== 'string' || !ID_RE.test(value) || value.includes('..')) {
    throw new ForgeCoordinatorError('InvalidRequest', `Invalid ${field}`);
  }
  return value;
}

export function assertValidTimestamp(value: unknown, field = 'nowMs'): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new ForgeCoordinatorError('InvalidRequest', `${field} must be a non-negative safe integer`);
  }
  return value;
}

export function validateClaimShape(req: ForgeClaimRequest): void {
  if (!req || typeof req !== 'object') throw new ForgeCoordinatorError('InvalidRequest', 'Missing claim request');
  if (typeof req.jobHash !== 'string' || !isLowerHex(req.jobHash, 64)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'jobHash must be 64-char lowercase hex');
  }
  assertSafeId(req.workerAnonId, 'workerAnonId');
  assertSafeId(req.claimRequestId, 'claimRequestId');
  if (!isForgeBackendKind(req.backend)) throw new ForgeCoordinatorError('InvalidRequest', 'Invalid backend');
  if (!Number.isSafeInteger(req.freeMemMib) || req.freeMemMib < 1) {
    throw new ForgeCoordinatorError('InvalidRequest', 'freeMemMib must be a positive integer');
  }
  if (req.privacyTier !== undefined && !isForgePrivacyTier(req.privacyTier)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'Invalid privacyTier');
  }
  if (req.leaseMs !== undefined && (!Number.isSafeInteger(req.leaseMs) || req.leaseMs < 1)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'leaseMs must be a positive integer');
  }
  if (req.nowMs !== undefined) {
    assertValidTimestamp(req.nowMs, 'nowMs');
  }
}
