import { randomBytes } from 'node:crypto';
import { ZeroLogLogger, isLowerHex } from '@tensorfold/core';
import type { HashcashChallenge } from '@tensorfold/privacy';
import {
  ForgeCoordinatorError, ForgeSybilGuard, InMemoryForgeReceiptStore,
  assertSafeId, assertValidTimestamp,
  type ForgeClaimRequest, type ForgeJobProgress, type ForgeLeaseReceiptRecord,
  type ForgeReceiptStore, type ForgeRoundCheckpoint, type ForgeSlotLease,
  type ForgeSubmissionContext, type ForgeSubmissionOutcome, type ForgeSubmitArtifactRequest,
  type ForgeSybilConfig, type ForgeWorkerReputation,
} from './coordinator-auth.js';
import {
  clonePublicCheckpoint, getRoundCheckpointFromJobs, resolveStoredCheckpointForLease,
  storeValidatedCheckpoint, validateCheckpointInput, zeroizeStoredCheckpoint,
  type LeaseCheckpointHost,
} from './coordinator-checkpoints.js';
import {
  cancelRoundStragglers, chokeWorker, claimSlotFromLedger, closeLease,
  getOrCreateRep, heartbeatLeaseInLedger, reclaimExpiredLeasesFromLedger,
  releaseLeaseInLedger, requireOwnedLease, transitionLeaseOut,
  type CoordinatorLedger,
} from './coordinator-leases.js';
import { finalizeExpiredPendingRounds, readLeaseReceipt, recordLeaseReceipt } from './coordinator-receipts.js';
import {
  buildJobProgress, createInternalJob,
  type InternalJob, type InternalLease, type InternalRep,
} from './coordinator-state.js';
import { executeSubmitArtifact, type SubmitArtifactHost } from './coordinator-submit.js';
import { verifyForgeManifest, type ForgeJobManifest } from './manifest.js';
import { STAGE_ACTIVE, STAGE_DRAINING, STAGE_PAUSED, type ForgeStageState } from './preemption.js';
import type { ForgeTeeQuoteVerifier } from './privacy-tier.js';
import { ForgeError } from './types.js';

export {
  ForgeCoordinatorError, ForgeSybilGuard, InMemoryForgeReceiptStore,
  type ForgeClaimRequest, type ForgeCoordinatorErrorCode, type ForgeJobProgress,
  type ForgeLeaseReceiptRecord, type ForgeLeaseReceiptStatus, type ForgePowProof,
  type ForgeReceiptStore, type ForgeReceiptStoreCapacity, type ForgeRoundCheckpoint,
  type ForgeRoundParticipantOutcome, type ForgeSlotLease, type ForgeSubmissionContext,
  type ForgeSubmissionOutcome, type ForgeSubmitArtifactRequest, type ForgeSybilConfig,
  type ForgeWorkerReputation, type InMemoryForgeReceiptStoreOptions,
} from './coordinator-auth.js';

export interface ForgeCoordinatorOptions extends ForgeSybilConfig {
  readonly defaultLeaseMs?: number;
  readonly verifyGraceMs?: number;
  readonly maxConcurrentLeasesPerWorker?: number;
  readonly maxWorkerFailures?: number;
  readonly verifyTeeQuote?: ForgeTeeQuoteVerifier;
  readonly requireTeeChallengeNonce?: boolean;
  readonly teeChallengeTtlMs?: number;
  readonly allowSchedulingOnlyMode?: boolean;
  readonly receiptStore?: ForgeReceiptStore;
  readonly onEvaluateSubmission?: (ctx: ForgeSubmissionContext) => Promise<ForgeSubmissionOutcome> | ForgeSubmissionOutcome;
  readonly logger?: ZeroLogLogger;
  readonly now?: () => number;
}

export interface RegisteredForgeJob {
  readonly jobHash: string;
  readonly slotCount: number;
  readonly roundIndex: number;
}

const DEFAULT_LEASE_MS = 60_000;
const DEFAULT_VERIFY_GRACE_MS = 60_000;
const DEFAULT_MAX_CONCURRENT_LEASES = 2;
const DEFAULT_MAX_WORKER_FAILURES = 3;
const DEFAULT_TEE_CHALLENGE_TTL_MS = 120_000;
const MAX_TEE_CHALLENGE_TTL_MS = 24 * 60 * 60 * 1000;
const MAX_TEE_CHALLENGES = 16_384;

export class ForgeCoordinator {
  private readonly maxWorkerFailures: number;
  private readonly teeChallengeTtlMs: number;
  private readonly onEvaluateSubmission?: ForgeCoordinatorOptions['onEvaluateSubmission'];
  private readonly ownsReceiptStore: boolean;
  private readonly now: () => number;
  private readonly hasCustomNow: boolean;
  private readonly ledger: CoordinatorLedger;
  private stageState: ForgeStageState = STAGE_ACTIVE;

  constructor(options: ForgeCoordinatorOptions = {}) {
    const leaseMs = options.defaultLeaseMs ?? DEFAULT_LEASE_MS;
    const verifyGraceMs = options.verifyGraceMs ?? DEFAULT_VERIFY_GRACE_MS;
    const maxConc = options.maxConcurrentLeasesPerWorker ?? DEFAULT_MAX_CONCURRENT_LEASES;
    const maxFail = options.maxWorkerFailures ?? DEFAULT_MAX_WORKER_FAILURES;
    const teeChallengeTtlMs = options.teeChallengeTtlMs ?? DEFAULT_TEE_CHALLENGE_TTL_MS;
    if (!Number.isSafeInteger(leaseMs) || leaseMs < 1) throw new ForgeError('InvalidInput', 'Invalid defaultLeaseMs');
    if (!Number.isSafeInteger(verifyGraceMs) || verifyGraceMs < 1) throw new ForgeError('InvalidInput', 'Invalid verifyGraceMs');
    if (!Number.isSafeInteger(maxConc) || maxConc < 1) throw new ForgeError('InvalidInput', 'Invalid maxConcurrentLeasesPerWorker');
    if (!Number.isSafeInteger(maxFail) || maxFail < 1) throw new ForgeError('InvalidInput', 'Invalid maxWorkerFailures');
    if (!Number.isSafeInteger(teeChallengeTtlMs) || teeChallengeTtlMs < 1 || teeChallengeTtlMs > MAX_TEE_CHALLENGE_TTL_MS) {
      throw new ForgeError('InvalidInput', 'Invalid teeChallengeTtlMs');
    }
    this.maxWorkerFailures = maxFail;
    this.teeChallengeTtlMs = teeChallengeTtlMs;
    this.onEvaluateSubmission = options.onEvaluateSubmission;
    this.ownsReceiptStore = options.receiptStore === undefined;
    this.hasCustomNow = options.now !== undefined;
    this.now = options.now ?? (() => Date.now());
    const jobs = new Map<string, InternalJob>();
    const activeLeases = new Map<string, InternalLease>();
    const receiptStore = options.receiptStore ?? new InMemoryForgeReceiptStore();
    this.ledger = {
      defaultLeaseMs: leaseMs,
      verifyGraceMs,
      maxConcurrentLeasesPerWorker: maxConc,
      verifyTeeQuote: options.verifyTeeQuote,
      requireTeeChallengeNonce: options.requireTeeChallengeNonce ?? false,
      allowSchedulingOnlyMode: options.allowSchedulingOnlyMode === true,
      hasSubmissionEvaluator: options.onEvaluateSubmission !== undefined,
      sybil: new ForgeSybilGuard(options),
      logger: options.logger ?? new ZeroLogLogger({ service: 'forge-coordinator', minLevel: 'error', onForbiddenKey: 'throw', sink: () => {} }),
      jobs,
      activeLeases,
      closedLeases: new Map<string, InternalLease>(),
      receiptStore,
      workerActiveLeases: new Map<string, Set<string>>(),
      idempotency: new Map<string, string>(),
      teeChallenges: new Map<string, { readonly workerAnonId: string; readonly expiresAtMs: number }>(),
      reputation: new Map<string, InternalRep>(),
      chokedWorkers: new Set<string>(),
      getStageState: () => this.stageState,
      finalizeExpiredPendingRounds: (t) => this.finalizeExpiredPendingRounds(t),
    };
  }

  get hasPowEnabled(): boolean { return this.ledger.sybil.powEnabled; }
  get hasVoucherEnabled(): boolean { return this.ledger.sybil.voucherEnabled; }
  getStageState(): ForgeStageState { return this.stageState; }

  setStageState(state: ForgeStageState): void {
    if (state !== STAGE_ACTIVE && state !== STAGE_DRAINING && state !== STAGE_PAUSED) {
      throw new ForgeCoordinatorError('InvalidRequest', `Invalid stageState: ${String(state)}`);
    }
    this.stageState = state;
  }

  destroy(): void {
    this.ledger.sybil.destroy();
    for (const job of this.ledger.jobs.values()) {
      for (const ckpt of job.checkpoints.values()) zeroizeStoredCheckpoint(ckpt);
      job.checkpoints.clear();
      job.pendingRoundLeaseIds.clear();
    }
    this.ledger.activeLeases.clear();
    this.ledger.closedLeases.clear();
    if (this.ownsReceiptStore) this.ledger.receiptStore.clear?.();
    this.ledger.workerActiveLeases.clear();
    this.ledger.idempotency.clear();
    this.ledger.teeChallenges.clear();
  }

  setRoundCheckpoint(jobHash: string, roundIndex: number, weights: Float32Array, checkpointSha256?: string): ForgeRoundCheckpoint {
    const { job, computedSha, encodedFrame } = validateCheckpointInput(this.ledger.jobs, jobHash, roundIndex, weights, checkpointSha256);
    return storeValidatedCheckpoint(job, roundIndex, weights, computedSha, encodedFrame);
  }

  getRoundCheckpoint(jobHash: string, roundIndex?: number): ForgeRoundCheckpoint {
    return getRoundCheckpointFromJobs(this.ledger.jobs, jobHash, roundIndex);
  }

  getRoundCheckpointForLease(leaseId: string, workerAnonId: string, jobHash: string, roundIndex?: number): ForgeRoundCheckpoint {
    return clonePublicCheckpoint(resolveStoredCheckpointForLease(this.checkpointHost(), leaseId, workerAnonId, jobHash, roundIndex));
  }

  getRoundCheckpointFrameForLease(leaseId: string, workerAnonId: string, jobHash: string, roundIndex?: number): Uint8Array {
    return resolveStoredCheckpointForLease(this.checkpointHost(), leaseId, workerAnonId, jobHash, roundIndex).encodedFrame.slice();
  }

  getLeaseReceipt(leaseId: string, workerAnonId: string, nowMs: number = this.now()): ForgeLeaseReceiptRecord {
    return readLeaseReceipt(
      {
        jobs: this.ledger.jobs,
        receiptStore: this.ledger.receiptStore,
        reclaimExpiredLeases: (t) => this.reclaimExpiredLeases(t),
        hasActiveOrVerifyingLease: (h) => this.hasActiveOrVerifyingLease(h),
      },
      leaseId,
      workerAnonId,
      nowMs,
    );
  }

  isWorkerChoked(workerAnonId: string): boolean { return this.ledger.chokedWorkers.has(workerAnonId); }
  getManifest(jobHash: string): ForgeJobManifest | undefined { return this.ledger.jobs.get(jobHash)?.manifest; }

  listManifests(includeInactive = false, nowMs: number = this.now()): ForgeJobManifest[] {
    if (includeInactive) return Array.from(this.ledger.jobs.values(), (j) => j.manifest);
    const validNowMs = assertValidTimestamp(nowMs, 'nowMs');
    const nowUnix = Math.floor(validNowMs / 1000);
    const active: ForgeJobManifest[] = [];
    for (const j of this.ledger.jobs.values()) {
      if (!j.completed && nowUnix < j.manifest.expiresAtUnix) active.push(j.manifest);
    }
    return active;
  }

  issuePowChallenge(nowMs: number = this.now()): HashcashChallenge {
    return this.ledger.sybil.issuePowChallenge(assertValidTimestamp(nowMs, 'nowMs'));
  }

  issueTeeChallengeNonce(workerAnonId: string, nowMs: number = this.now()): string {
    assertSafeId(workerAnonId, 'workerAnonId');
    const validNow = assertValidTimestamp(nowMs, 'nowMs');
    for (const [nonce, entry] of this.ledger.teeChallenges) {
      if (validNow >= entry.expiresAtMs) this.ledger.teeChallenges.delete(nonce);
    }
    if (this.ledger.teeChallenges.size >= MAX_TEE_CHALLENGES) {
      const oldest = this.ledger.teeChallenges.keys().next().value;
      if (oldest !== undefined) this.ledger.teeChallenges.delete(oldest);
    }
    const nonceHex = randomBytes(32).toString('hex');
    this.ledger.teeChallenges.set(nonceHex, { workerAnonId, expiresAtMs: validNow + this.teeChallengeTtlMs });
    return nonceHex;
  }

  getWorkerReputation(workerAnonId: string): ForgeWorkerReputation {
    const r = this.ledger.reputation.get(workerAnonId);
    return {
      workerAnonId,
      acceptedCount: r?.acceptedCount ?? 0,
      rejectedCount: r?.rejectedCount ?? 0,
      consecutiveFailures: r?.consecutiveFailures ?? 0,
      choked: this.ledger.chokedWorkers.has(workerAnonId),
    };
  }

  registerJob(manifest: ForgeJobManifest, nowUnix: number = Math.floor(this.now() / 1000)): RegisteredForgeJob {
    assertValidTimestamp(nowUnix, 'nowUnix');
    const verified = verifyForgeManifest(manifest, nowUnix);
    if (!verified.ok) throw new ForgeError(verified.code, verified.reason);
    if (manifest.workloadKind === 'disagg_train' && !this.onEvaluateSubmission && !this.ledger.allowSchedulingOnlyMode) {
      throw new ForgeCoordinatorError(
        'EvaluatorRequired',
        'disagg_train jobs require an onEvaluateSubmission evaluator (pass allowSchedulingOnlyMode: true only for scheduling-only tests)',
      );
    }
    const { manifestHash: jobHash } = verified;
    if (this.ledger.jobs.has(jobHash)) throw new ForgeCoordinatorError('JobAlreadyExists', `Job ${jobHash} already exists`);
    const job = createInternalJob(jobHash, manifest);
    this.ledger.jobs.set(jobHash, job);
    this.ledger.logger.info('job_registered', { jobHash, workloadKind: manifest.workloadKind, slotsPerRound: job.slotsPerRound });
    return { jobHash, slotCount: job.slotsPerRound, roundIndex: 0 };
  }

  reclaimExpiredLeases(nowMs: number = this.now()): number {
    return reclaimExpiredLeasesFromLedger(this.ledger, nowMs);
  }

  claimSlot(request: ForgeClaimRequest): ForgeSlotLease | null {
    return claimSlotFromLedger(this.ledger, request, this.now);
  }

  heartbeatLease(leaseId: string, workerAnonId: string, nowMs: number = this.now(), extendMs?: number): ForgeSlotLease {
    return heartbeatLeaseInLedger(this.ledger, leaseId, workerAnonId, nowMs, extendMs);
  }

  releaseLease(leaseId: string, workerAnonId: string): boolean {
    return releaseLeaseInLedger(this.ledger, leaseId, workerAnonId);
  }

  async submitArtifact(request: ForgeSubmitArtifactRequest): Promise<ForgeSubmissionOutcome> {
    return executeSubmitArtifact(this.submitHost(), request);
  }

  getJobProgress(jobHash: string, nowMs: number = this.now()): ForgeJobProgress {
    if (typeof jobHash !== 'string' || !isLowerHex(jobHash, 64)) throw new ForgeCoordinatorError('InvalidRequest', 'Invalid jobHash');
    this.reclaimExpiredLeases(assertValidTimestamp(nowMs, 'nowMs'));
    const job = this.ledger.jobs.get(jobHash);
    if (!job) throw new ForgeCoordinatorError('JobNotFound', 'Unknown forge jobHash');
    return buildJobProgress(job, this.ledger.chokedWorkers.size);
  }

  private checkpointHost(): LeaseCheckpointHost {
    return {
      jobs: this.ledger.jobs,
      activeLeases: this.ledger.activeLeases,
      closedLeases: this.ledger.closedLeases,
      chokedWorkers: this.ledger.chokedWorkers,
      verifyGraceMs: this.ledger.verifyGraceMs,
      now: this.now,
      transitionLeaseOut: (l, s, r) => transitionLeaseOut(this.ledger, l, s, r),
      recordLeaseReceipt: (rec, t) => recordLeaseReceipt(this.ledger.receiptStore, this.ledger.jobs, rec, t),
      finalizeExpiredPendingRounds: (t) => this.finalizeExpiredPendingRounds(t),
    };
  }

  private submitHost(): SubmitArtifactHost {
    return {
      jobs: this.ledger.jobs,
      receiptStore: this.ledger.receiptStore,
      chokedWorkers: this.ledger.chokedWorkers,
      verifyGraceMs: this.ledger.verifyGraceMs,
      maxWorkerFailures: this.maxWorkerFailures,
      hasCustomNow: this.hasCustomNow,
      now: this.now,
      onEvaluateSubmission: this.onEvaluateSubmission,
      requireOwnedLease: (id, w) => requireOwnedLease(this.ledger, id, w),
      transitionLeaseOut: (l, s, r) => transitionLeaseOut(this.ledger, l, s, r),
      closeLease: (l, s) => closeLease(this.ledger, l, s),
      cancelRoundStragglers: (j) => cancelRoundStragglers(this.ledger, j),
      getOrCreateRep: (w) => getOrCreateRep(this.ledger, w),
      chokeWorker: (w) => chokeWorker(this.ledger, w),
      finalizeExpiredPendingRounds: (t) => this.finalizeExpiredPendingRounds(t),
    };
  }

  private hasActiveOrVerifyingLease(jobHash: string): boolean {
    for (const lease of this.ledger.activeLeases.values()) {
      if (lease.jobHash === jobHash) return true;
    }
    return false;
  }

  private finalizeExpiredPendingRounds(nowMs: number): void {
    finalizeExpiredPendingRounds(this.ledger.receiptStore, this.ledger.jobs, (h) => this.hasActiveOrVerifyingLease(h), nowMs);
  }
}
