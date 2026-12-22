import { createHash } from 'node:crypto';
import { isLowerHex } from '@tensorfold/core';
import {
  HASHCASH_POW_DOMAIN,
  countLeadingZeroBits,
  type HashcashChallenge,
} from '@tensorfold/privacy';
import { ForgeCoordinatorError, type ForgeCoordinator } from './coordinator.js';
import { ForgeTransportError } from './http-transport-io.js';
import {
  computeForgeManifestHash,
  effectiveRequiredPrivacyTier,
  type ForgeJobManifest,
} from './manifest.js';
import type { ForgePreemptionGate, ForgePreemptionReason } from './preemption.js';
import {
  canWorkerSatisfyPrivacyTier,
  type ForgePrivacyTier,
  type ForgeTeeAttestationQuote,
} from './privacy-tier.js';
import { ForgeError, type ForgeBackendKind } from './types.js';
import type { ForgeWorkerClient } from './worker.js';

const POW_CHUNK_ITERATIONS = 16_384;
const POW_RESOURCE_FORBIDDEN_RE = /[\x00-\x1f\x7f|]/;
const TERMINAL_LEASE_ERROR_CODES = new Set<string>([
  'LeaseClosed',
  'LeaseExpired',
  'LeaseNotFound',
  'UnauthorizedWorker',
  'WorkerChoked',
  'JobCompleted',
  'JobExpired',
]);

export function createLocalForgeClient(coordinator: ForgeCoordinator): ForgeWorkerClient {
  return {
    async listManifests() { return coordinator.listManifests(); },
    async getPowChallenge() { return coordinator.hasPowEnabled ? coordinator.issuePowChallenge() : null; },
    async claimSlot(request) { return coordinator.claimSlot(request); },
    async heartbeatLease(leaseId, workerAnonId) { return coordinator.heartbeatLease(leaseId, workerAnonId); },
    async releaseLease(leaseId, workerAnonId) { return coordinator.releaseLease(leaseId, workerAnonId); },
    async submitArtifact(leaseId, workerAnonId, artifactBytes) {
      return coordinator.submitArtifact({ leaseId, workerAnonId, artifactBytes });
    },
    async getRoundCheckpoint(jobHash, roundIndex, _signal, leaseAuth) {
      try {
        if (leaseAuth) {
          return coordinator.getRoundCheckpointForLease(leaseAuth.leaseId, leaseAuth.workerAnonId, jobHash, roundIndex);
        }
        return coordinator.getRoundCheckpoint(jobHash, roundIndex);
      } catch (err) {
        if (err instanceof ForgeCoordinatorError && (err.code === 'CheckpointNotFound' || err.code === 'JobNotFound')) {
          return null;
        }
        throw err;
      }
    },
    async getLeaseReceipt(leaseId, workerAnonId) { return coordinator.getLeaseReceipt(leaseId, workerAnonId); },
  };
}

export function isSkippableClaimError(err: unknown): boolean {
  if (err instanceof ForgeCoordinatorError) {
    return err.code === 'JobCompleted' || err.code === 'JobExpired' || err.code === 'ReceiptStoreFull';
  }
  const status = (err as { readonly statusCode?: unknown })?.statusCode;
  return status === 409 || status === 503;
}

export function isTerminalLeaseError(err: unknown): boolean {
  if (err instanceof ForgeCoordinatorError) return TERMINAL_LEASE_ERROR_CODES.has(err.code);
  if (err && typeof err === 'object') {
    const code = (err as { readonly code?: unknown }).code;
    if (typeof code === 'string' && TERMINAL_LEASE_ERROR_CODES.has(code)) return true;
  }
  if (err instanceof ForgeTransportError) {
    return err.statusCode === 403 || err.statusCode === 404 || err.statusCode === 409;
  }
  return false;
}

export function selectCompatibleManifests(params: {
  readonly manifests: readonly ForgeJobManifest[];
  readonly targetJobHash: string | undefined;
  readonly backend: ForgeBackendKind;
  readonly effectiveMem: number;
  readonly privacyTier: ForgePrivacyTier;
  readonly teeAttestation: ForgeTeeAttestationQuote | undefined;
  readonly nowUnix: number;
}): Array<{ readonly manifest: ForgeJobManifest; readonly jobHash: string }> {
  const { manifests, targetJobHash, backend, effectiveMem, privacyTier, teeAttestation, nowUnix } = params;
  const out: Array<{ readonly manifest: ForgeJobManifest; readonly jobHash: string }> = [];
  for (const manifest of manifests) {
    if (nowUnix >= manifest.expiresAtUnix) continue;
    if (!manifest.allowedBackends.includes(backend)) continue;
    if (effectiveMem < manifest.minFreeMemMib) continue;
    if (
      !canWorkerSatisfyPrivacyTier(
        effectiveRequiredPrivacyTier(manifest),
        manifest.requiredTeeMeasurements,
        privacyTier,
        teeAttestation,
        nowUnix,
      )
    ) {
      continue;
    }
    const jobHash = computeForgeManifestHash(manifest);
    if (targetJobHash !== undefined && jobHash !== targetJobHash) continue;
    out.push({ manifest, jobHash });
  }
  return out;
}

export async function solvePowChallengeAsync(params: {
  readonly challenge: HashcashChallenge;
  readonly maxPowDifficultyBits: number;
  readonly maxPowIterations: number;
  readonly preemptionGate: ForgePreemptionGate;
  readonly cycleSignal: AbortSignal;
  readonly stopSignal: AbortSignal | undefined;
}): Promise<
  | { readonly ok: true; readonly counter: number }
  | { readonly ok: false; readonly reason: ForgePreemptionReason }
> {
  const { challenge, maxPowDifficultyBits, maxPowIterations, preemptionGate, cycleSignal, stopSignal } = params;
  if (
    !challenge ||
    typeof challenge !== 'object' ||
    !isLowerHex(challenge.nonce, 32) ||
    typeof challenge.resource !== 'string' ||
    challenge.resource.length === 0 ||
    challenge.resource.length > 128 ||
    POW_RESOURCE_FORBIDDEN_RE.test(challenge.resource) ||
    !Number.isSafeInteger(challenge.difficultyBits) ||
    challenge.difficultyBits < 1 ||
    !Number.isSafeInteger(challenge.expiresAt) ||
    challenge.expiresAt <= 0 ||
    !isLowerHex(challenge.mac, 64)
  ) {
    throw new ForgeError('InvalidInput', 'Invalid Hashcash PoW challenge');
  }
  if (challenge.difficultyBits > maxPowDifficultyBits) {
    throw new ForgeError(
      'InvalidInput',
      `PoW difficultyBits ${challenge.difficultyBits} exceeds maxPowDifficultyBits ${maxPowDifficultyBits}`,
    );
  }
  const prefix = `${HASHCASH_POW_DOMAIN}|${challenge.nonce}|${challenge.resource}|`;
  for (let base = 0; base < maxPowIterations; base += POW_CHUNK_ITERATIONS) {
    if (stopSignal?.aborted || cycleSignal.aborted) return { ok: false, reason: 'aborted' };
    const dec = preemptionGate.evaluate();
    if (!dec.allowClaim || dec.shouldAbortActive) return { ok: false, reason: dec.reason };
    const end = Math.min(base + POW_CHUNK_ITERATIONS, maxPowIterations);
    for (let counter = base; counter < end; counter++) {
      const digest = createHash('sha256').update(`${prefix}${counter}`, 'utf8').digest();
      if (countLeadingZeroBits(digest) >= challenge.difficultyBits) return { ok: true, counter };
    }
    if (end < maxPowIterations) await new Promise<void>((resolve) => setImmediate(resolve));
  }
  throw new ForgeError('ProbeError', `PoW challenge unsolved within maxPowIterations (${maxPowIterations})`);
}
