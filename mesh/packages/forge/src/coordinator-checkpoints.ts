import { createHash, timingSafeEqual } from 'node:crypto';
import { isLowerHex } from '@tensorfold/core';
import { FORGE_CHECKPOINT_DOMAIN } from './aggregator.js';
import {
  ForgeCoordinatorError,
  assertSafeId,
  assertValidTimestamp,
  type ForgeLeaseReceiptRecord,
  type ForgeRoundCheckpoint,
} from './coordinator-types.js';
import type { InternalJob, InternalLease, LeaseState, StoredRoundCheckpoint } from './coordinator-state.js';
import type { DisaggTrainSlotSpec } from './manifest.js';
import {
  FORGE_CHECKPOINT_HEADER_BYTES,
  FORGE_MAX_CHECKPOINT_PARAMS,
  ForgeError,
  secureZero,
} from './types.js';

const MAX_CHECKPOINTS_PER_JOB = 2;
const CHECKPOINT_FRAME_MAGIC = [0x54, 0x46, 0x43, 0x50] as const; // "TFCP"

export interface ValidatedCheckpointData {
  readonly job: InternalJob;
  readonly computedSha: string;
  readonly encodedFrame: Uint8Array;
}

export interface LeaseCheckpointHost {
  readonly jobs: ReadonlyMap<string, InternalJob>;
  readonly activeLeases: ReadonlyMap<string, InternalLease>;
  readonly closedLeases: ReadonlyMap<string, InternalLease>;
  readonly chokedWorkers: ReadonlySet<string>;
  readonly verifyGraceMs: number;
  readonly now: () => number;
  readonly transitionLeaseOut: (
    lease: InternalLease,
    nextState: Exclude<LeaseState, 'active' | 'verifying'>,
    reopenSlot: boolean,
  ) => void;
  readonly recordLeaseReceipt: (record: ForgeLeaseReceiptRecord, nowMs: number) => void;
  readonly finalizeExpiredPendingRounds: (nowMs: number) => void;
}

export function zeroizeStoredCheckpoint(ckpt: StoredRoundCheckpoint): void {
  secureZero(ckpt.weights);
  secureZero(ckpt.encodedFrame);
}

export function clonePublicCheckpoint(ckpt: StoredRoundCheckpoint): ForgeRoundCheckpoint {
  return {
    jobHash: ckpt.jobHash,
    roundIndex: ckpt.roundIndex,
    checkpointSha256: ckpt.checkpointSha256,
    totalParams: ckpt.totalParams,
    weights: new Float32Array(ckpt.weights),
  };
}

export function getRoundCheckpointFromJobs(
  jobs: ReadonlyMap<string, InternalJob>,
  jobHash: string,
  roundIndex?: number,
): ForgeRoundCheckpoint {
  if (typeof jobHash !== 'string' || !isLowerHex(jobHash, 64)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'Invalid jobHash');
  }
  const job = jobs.get(jobHash);
  if (!job) throw new ForgeCoordinatorError('JobNotFound', 'Unknown forge jobHash');
  const targetRound = roundIndex ?? job.currentRound;
  if (typeof targetRound !== 'number' || !Number.isSafeInteger(targetRound) || targetRound < 0 || targetRound > 0xffffffff) {
    throw new ForgeCoordinatorError('InvalidRequest', 'roundIndex must be a non-negative uint32 integer');
  }
  const ckpt = job.checkpoints.get(targetRound);
  if (!ckpt) throw new ForgeCoordinatorError('CheckpointNotFound', `Checkpoint not found for round ${targetRound}`);
  return clonePublicCheckpoint(ckpt);
}

export function resolveStoredCheckpointForLease(
  host: LeaseCheckpointHost,
  leaseId: string,
  workerAnonId: string,
  jobHash: string,
  roundIndex?: number,
): StoredRoundCheckpoint {
  assertSafeId(workerAnonId, 'workerAnonId');
  if (typeof leaseId !== 'string' || !isLowerHex(leaseId, 32)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'Invalid leaseId');
  }
  if (typeof jobHash !== 'string' || !isLowerHex(jobHash, 64)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'Invalid jobHash');
  }
  if (
    roundIndex !== undefined &&
    (typeof roundIndex !== 'number' || !Number.isSafeInteger(roundIndex) || roundIndex < 0 || roundIndex > 0xffffffff)
  ) {
    throw new ForgeCoordinatorError('InvalidRequest', 'roundIndex must be a non-negative uint32 integer');
  }
  if (host.chokedWorkers.has(workerAnonId)) {
    throw new ForgeCoordinatorError('WorkerChoked', 'Worker is choked');
  }
  const lease = host.activeLeases.get(leaseId);
  if (!lease) {
    const closed = host.closedLeases.get(leaseId);
    if (closed && closed.workerAnonId === workerAnonId) {
      throw new ForgeCoordinatorError('LeaseClosed', `Lease is ${closed.state}`);
    }
    throw new ForgeCoordinatorError('UnauthorizedWorker', 'Active lease required to download checkpoint');
  }
  if (lease.workerAnonId !== workerAnonId) {
    throw new ForgeCoordinatorError('UnauthorizedWorker', 'Lease belongs to another worker');
  }
  if (lease.state !== 'active' && lease.state !== 'verifying') {
    throw new ForgeCoordinatorError('LeaseClosed', `Lease is ${lease.state}`);
  }
  const nowMs = assertValidTimestamp(host.now(), 'nowMs');
  if (
    (lease.state === 'active' && (nowMs >= lease.expiresAtMs || nowMs >= lease.maxDeadlineMs)) ||
    (lease.state === 'verifying' && nowMs >= lease.maxDeadlineMs + host.verifyGraceMs)
  ) {
    const wasVerifying = lease.state === 'verifying';
    const expiredJob = host.jobs.get(lease.jobHash);
    const reopen = expiredJob !== undefined && nowMs < expiredJob.manifest.expiresAtUnix * 1000;
    host.transitionLeaseOut(lease, 'expired', reopen);
    if (wasVerifying) {
      try {
        host.recordLeaseReceipt(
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
        // Best-effort expiry receipt write during checkpoint check.
      }
    }
    host.finalizeExpiredPendingRounds(nowMs);
    throw new ForgeCoordinatorError('LeaseExpired', 'Lease has expired');
  }
  if (lease.jobHash !== jobHash) {
    throw new ForgeCoordinatorError('UnauthorizedWorker', 'Lease does not authorize requested jobHash');
  }
  if (roundIndex !== undefined && roundIndex !== lease.roundIndex) {
    throw new ForgeCoordinatorError('UnauthorizedWorker', 'Lease does not authorize requested roundIndex');
  }
  const job = host.jobs.get(jobHash);
  if (!job) throw new ForgeCoordinatorError('JobNotFound', 'Unknown forge jobHash');
  const ckpt = job.checkpoints.get(lease.roundIndex);
  if (!ckpt) throw new ForgeCoordinatorError('CheckpointNotFound', `Checkpoint not found for round ${lease.roundIndex}`);
  return ckpt;
}

export function validateCheckpointInput(
  jobs: ReadonlyMap<string, InternalJob>,
  jobHash: string,
  roundIndex: number,
  weights: Float32Array,
  checkpointSha256?: string,
): ValidatedCheckpointData {
  if (typeof jobHash !== 'string' || !isLowerHex(jobHash, 64)) {
    throw new ForgeCoordinatorError('InvalidRequest', 'Invalid jobHash');
  }
  const job = jobs.get(jobHash);
  if (!job) throw new ForgeCoordinatorError('JobNotFound', 'Unknown forge jobHash');
  if (job.completed) {
    throw new ForgeCoordinatorError('JobCompleted', 'Job is already completed');
  }
  if (typeof roundIndex !== 'number' || !Number.isSafeInteger(roundIndex) || roundIndex < 0 || roundIndex > 0xffffffff) {
    throw new ForgeCoordinatorError('InvalidRequest', 'roundIndex must be a non-negative uint32 integer');
  }
  if (roundIndex >= job.maxRounds) {
    throw new ForgeCoordinatorError('InvalidRequest', `roundIndex ${roundIndex} must be < maxRounds (${job.maxRounds})`);
  }
  if (!(weights instanceof Float32Array) || weights.length === 0) {
    throw new ForgeError('InvalidInput', 'weights must be a non-empty Float32Array');
  }
  if (job.manifest.workloadKind === 'disagg_train') {
    const expectedParams = (job.manifest.slotSpec as DisaggTrainSlotSpec).totalParams;
    if (weights.length !== expectedParams) {
      throw new ForgeCoordinatorError(
        'InvalidRequest',
        `Checkpoint weights length (${weights.length}) does not match disagg_train totalParams (${expectedParams})`,
      );
    }
  }
  if (weights.length > FORGE_MAX_CHECKPOINT_PARAMS) {
    throw new ForgeError('FrameTooLarge', `Checkpoint weights exceed max parameter cap (${FORGE_MAX_CHECKPOINT_PARAMS})`);
  }
  if (checkpointSha256 !== undefined && (typeof checkpointSha256 !== 'string' || !isLowerHex(checkpointSha256, 64))) {
    throw new ForgeError('InvalidInput', 'Invalid checkpointSha256');
  }
  const encodedFrame = new Uint8Array(FORGE_CHECKPOINT_HEADER_BYTES + weights.length * 4);
  try {
    encodedFrame[0] = CHECKPOINT_FRAME_MAGIC[0];
    encodedFrame[1] = CHECKPOINT_FRAME_MAGIC[1];
    encodedFrame[2] = CHECKPOINT_FRAME_MAGIC[2];
    encodedFrame[3] = CHECKPOINT_FRAME_MAGIC[3];
    const view = new DataView(encodedFrame.buffer);
    view.setUint32(4, roundIndex, false);
    view.setUint32(8, weights.length, false);
    for (let i = 0; i < weights.length; i++) {
      const v = weights[i]!;
      if (!Number.isFinite(v)) {
        throw new ForgeError('NonFiniteNumber', 'Checkpoint weights must contain finite f32 values');
      }
      view.setFloat32(FORGE_CHECKPOINT_HEADER_BYTES + i * 4, v, true);
    }
    const computedDigest = createHash('sha256')
      .update(FORGE_CHECKPOINT_DOMAIN, 'utf8')
      .update(encodedFrame.subarray(4, 8))
      .update(encodedFrame.subarray(FORGE_CHECKPOINT_HEADER_BYTES))
      .digest();
    if (checkpointSha256 !== undefined) {
      if (!timingSafeEqual(computedDigest, Buffer.from(checkpointSha256, 'hex'))) {
        throw new ForgeError('ChecksumMismatch', 'checkpointSha256 does not match weights');
      }
    }
    encodedFrame.set(computedDigest, 12);
    return { job, computedSha: computedDigest.toString('hex'), encodedFrame };
  } catch (err) {
    secureZero(encodedFrame);
    throw err;
  }
}

export function storeValidatedCheckpoint(
  job: InternalJob,
  roundIndex: number,
  weights: Float32Array,
  computedSha: string,
  encodedFrame: Uint8Array,
): ForgeRoundCheckpoint {
  const existing = job.checkpoints.get(roundIndex);
  if (existing) {
    zeroizeStoredCheckpoint(existing);
    job.checkpoints.delete(roundIndex);
  }
  const copy = new Float32Array(weights);
  const stored: StoredRoundCheckpoint = {
    jobHash: job.jobHash,
    roundIndex,
    checkpointSha256: computedSha,
    totalParams: copy.length,
    weights: copy,
    encodedFrame,
  };
  job.checkpoints.set(roundIndex, stored);
  while (job.checkpoints.size > MAX_CHECKPOINTS_PER_JOB) {
    let oldestRound: number | undefined;
    for (const r of job.checkpoints.keys()) {
      if (oldestRound === undefined || r < oldestRound) oldestRound = r;
    }
    if (oldestRound === undefined) break;
    const evicted = job.checkpoints.get(oldestRound);
    if (evicted) zeroizeStoredCheckpoint(evicted);
    job.checkpoints.delete(oldestRound);
  }
  return clonePublicCheckpoint(stored);
}
