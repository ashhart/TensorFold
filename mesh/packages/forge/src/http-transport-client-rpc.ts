import { isLowerHex } from '@tensorfold/core';
import type {
  ForgeLeaseReceiptRecord,
  ForgeSlotLease,
  ForgeSubmissionOutcome,
} from './coordinator.js';
import { ForgeTransportError, parseJsonObjectStrict } from './http-transport-io.js';
import type { ForgeStageState } from './preemption.js';
import { isForgePrivacyTier } from './privacy-tier.js';
import { isForgeWorkloadKind } from './types.js';

export interface ForgeHealthResponse {
  readonly status: 'ok' | 'draining' | 'paused';
  readonly stageState: ForgeStageState;
  readonly jobs: number;
  readonly powEnabled: boolean;
  readonly voucherEnabled: boolean;
  readonly relayEnabled: boolean;
}

const CANONICAL_UINT_RE = /^(?:0|[1-9]\d*)$/;

export function assertValidWorkerAnonId(workerAnonId: string): void {
  if (
    typeof workerAnonId !== 'string' ||
    workerAnonId.length === 0 ||
    workerAnonId.length > 128 ||
    /[\x00-\x1f\x7f]/.test(workerAnonId)
  ) {
    throw new ForgeTransportError('InvalidConfig', 'Invalid workerAnonId');
  }
}

export function parseResponseObject(body: Uint8Array): Record<string, unknown> {
  try {
    return parseJsonObjectStrict(body);
  } catch {
    throw new ForgeTransportError('InvalidResponse', 'Expected valid UTF-8 JSON object response');
  }
}

export function validateSlotLeaseResponse(raw: unknown): ForgeSlotLease {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ForgeTransportError('InvalidResponse', 'Expected lease object');
  }
  const r = raw as Record<string, unknown>;
  if (typeof r.leaseId !== 'string' || !isLowerHex(r.leaseId, 32)) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.leaseId');
  }
  if (typeof r.jobHash !== 'string' || !isLowerHex(r.jobHash, 64)) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.jobHash');
  }
  if (
    typeof r.workerAnonId !== 'string' ||
    r.workerAnonId.length === 0 ||
    r.workerAnonId.length > 128 ||
    /[\x00-\x1f\x7f]/.test(r.workerAnonId)
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.workerAnonId');
  }
  if (!isForgeWorkloadKind(r.workloadKind)) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.workloadKind');
  }
  if (typeof r.slotIndex !== 'number' || !Number.isSafeInteger(r.slotIndex) || r.slotIndex < 0) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.slotIndex');
  }
  if (typeof r.roundIndex !== 'number' || !Number.isSafeInteger(r.roundIndex) || r.roundIndex < 0) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.roundIndex');
  }
  if (typeof r.leasedAtMs !== 'number' || !Number.isSafeInteger(r.leasedAtMs) || r.leasedAtMs < 1) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.leasedAtMs');
  }
  if (typeof r.expiresAtMs !== 'number' || !Number.isSafeInteger(r.expiresAtMs) || r.expiresAtMs <= r.leasedAtMs) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.expiresAtMs');
  }
  if (typeof r.maxDeadlineMs !== 'number' || !Number.isSafeInteger(r.maxDeadlineMs) || r.maxDeadlineMs < r.expiresAtMs) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.maxDeadlineMs');
  }
  if (r.verifiedPrivacyTier !== undefined && !isForgePrivacyTier(r.verifiedPrivacyTier)) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.verifiedPrivacyTier');
  }
  if (
    r.verifiedTeeMeasurement !== undefined &&
    (typeof r.verifiedTeeMeasurement !== 'string' || !isLowerHex(r.verifiedTeeMeasurement, 64))
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.verifiedTeeMeasurement');
  }
  if (
    r.verifiedEnclavePubKeyHex !== undefined &&
    (typeof r.verifiedEnclavePubKeyHex !== 'string' || !isLowerHex(r.verifiedEnclavePubKeyHex, 64))
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.verifiedEnclavePubKeyHex');
  }
  if (
    r.checkpointSha256 !== undefined &&
    (typeof r.checkpointSha256 !== 'string' || !isLowerHex(r.checkpointSha256, 64))
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid lease.checkpointSha256');
  }
  return {
    leaseId: r.leaseId,
    jobHash: r.jobHash,
    slotIndex: r.slotIndex,
    roundIndex: r.roundIndex,
    workloadKind: r.workloadKind,
    workerAnonId: r.workerAnonId,
    leasedAtMs: r.leasedAtMs,
    expiresAtMs: r.expiresAtMs,
    maxDeadlineMs: r.maxDeadlineMs,
    ...(r.verifiedPrivacyTier !== undefined ? { verifiedPrivacyTier: r.verifiedPrivacyTier } : {}),
    ...(r.verifiedTeeMeasurement !== undefined ? { verifiedTeeMeasurement: r.verifiedTeeMeasurement } : {}),
    ...(r.verifiedEnclavePubKeyHex !== undefined ? { verifiedEnclavePubKeyHex: r.verifiedEnclavePubKeyHex } : {}),
    ...(r.checkpointSha256 !== undefined ? { checkpointSha256: r.checkpointSha256 } : {}),
  };
}

export function rehydrateAttestationAmountUsdc(parsed: Record<string, unknown>): void {
  if (parsed.attestation && typeof parsed.attestation === 'object' && !Array.isArray(parsed.attestation)) {
    const att = parsed.attestation as Record<string, unknown>;
    if (att.amountUsdc !== undefined) {
      if (typeof att.amountUsdc !== 'string' || att.amountUsdc.length > 20 || !CANONICAL_UINT_RE.test(att.amountUsdc)) {
        throw new ForgeTransportError('InvalidResponse', 'Invalid attestation amountUsdc');
      }
      att.amountUsdc = BigInt(att.amountUsdc);
    }
  }
}

export function validateLeaseReceiptResponse(r: Record<string, unknown>): ForgeLeaseReceiptRecord {
  if (typeof r.leaseId !== 'string' || !isLowerHex(r.leaseId, 32)) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.leaseId');
  }
  if (typeof r.jobHash !== 'string' || !isLowerHex(r.jobHash, 64)) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.jobHash');
  }
  if (typeof r.slotIndex !== 'number' || !Number.isSafeInteger(r.slotIndex) || r.slotIndex < 0) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.slotIndex');
  }
  if (typeof r.roundIndex !== 'number' || !Number.isSafeInteger(r.roundIndex) || r.roundIndex < 0) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.roundIndex');
  }
  if (
    typeof r.workerAnonId !== 'string' ||
    r.workerAnonId.length === 0 ||
    r.workerAnonId.length > 128 ||
    /[\x00-\x1f\x7f]/.test(r.workerAnonId)
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.workerAnonId');
  }
  if (
    r.status !== 'pending' &&
    r.status !== 'accepted_unattested' &&
    r.status !== 'attested' &&
    r.status !== 'rejected' &&
    r.status !== 'expired'
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.status');
  }
  if (typeof r.payoutReady !== 'boolean') {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.payoutReady');
  }
  if (r.reason !== undefined && typeof r.reason !== 'string') {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.reason');
  }
  if (
    r.expiresAtUnix !== undefined &&
    (typeof r.expiresAtUnix !== 'number' || !Number.isSafeInteger(r.expiresAtUnix) || r.expiresAtUnix < 1)
  ) {
    throw new ForgeTransportError('InvalidResponse', 'Invalid receipt.expiresAtUnix');
  }
  return {
    leaseId: r.leaseId,
    jobHash: r.jobHash,
    slotIndex: r.slotIndex,
    roundIndex: r.roundIndex,
    workerAnonId: r.workerAnonId,
    status: r.status,
    payoutReady: r.payoutReady,
    ...(r.attestation !== undefined ? { attestation: r.attestation } : {}),
    ...(r.reason !== undefined ? { reason: r.reason } : {}),
    ...(r.expiresAtUnix !== undefined ? { expiresAtUnix: r.expiresAtUnix } : {}),
  };
}

export function validateSubmitOutcomeResponse(parsed: Record<string, unknown>): ForgeSubmissionOutcome {
  if (typeof parsed.accepted !== 'boolean') {
    throw new ForgeTransportError('InvalidResponse', 'Invalid submission accepted');
  }
  if (parsed.infraFailure !== undefined && typeof parsed.infraFailure !== 'boolean') {
    throw new ForgeTransportError('InvalidResponse', 'Invalid submission infraFailure');
  }
  if (parsed.nonPenalizing !== undefined && typeof parsed.nonPenalizing !== 'boolean') {
    throw new ForgeTransportError('InvalidResponse', 'Invalid submission nonPenalizing');
  }
  rehydrateAttestationAmountUsdc(parsed);
  return {
    ...(parsed as unknown as ForgeSubmissionOutcome),
    ...(typeof parsed.infraFailure === 'boolean' ? { infraFailure: parsed.infraFailure } : {}),
    ...(typeof parsed.nonPenalizing === 'boolean' ? { nonPenalizing: parsed.nonPenalizing } : {}),
  };
}
