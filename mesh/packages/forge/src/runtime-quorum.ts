import { sanitizeErrorMessage } from '@tensorfold/core';
import type { ForgeSubmissionOutcome } from './coordinator-auth.js';
import { mergeQuorumAttestations, type ForgePayoutAttestation } from './eip712.js';
import { secureZero } from './types.js';
import type { ForgeVerificationResult, ForgeVerifier, ForgeVerifyContext } from './verifier.js';
import { zeroizeDecodedGradient, type GateFailure } from './verifier-workloads.js';

export const DEFAULT_VERIFIER_TIMEOUT_MS = 10_000;
export const MAX_VERIFIER_TIMEOUT_MS = 300_000;

export type OkVerificationResult = Extract<ForgeVerificationResult, { readonly ok: true }>;

export interface MergedQuorum {
  readonly attestation: ForgePayoutAttestation;
  readonly payoutReady: boolean;
}

export interface CompatibleQuorumSearch {
  readonly satisfied: boolean;
  readonly group?: readonly OkVerificationResult[];
  readonly merged?: MergedQuorum;
  readonly bestMerged?: MergedQuorum;
  readonly mergeError?: string;
}

export type QuorumCollectorOutcome =
  | {
      readonly ok: true;
      readonly group: readonly OkVerificationResult[];
      readonly merged: MergedQuorum;
    }
  | {
      readonly ok: false;
      readonly quorum: CompatibleQuorumSearch;
    };

const BYZANTINE_REJECTION_CODES = new Set<string>([
  'InvalidWitness',
  'InvalidSignature',
  'ChecksumMismatch',
  'TensorChecksumMismatch',
  'ReplayDetected',
  'HeldoutChallengeFailed',
  'HeldoutLossFailed',
  'HeldoutErrExceeded',
]);

const INFRA_FAILURE_CODES = new Set<string>([
  'AttestationFailed',
  'HeldoutChallengeMissing',
  'ReplayCacheFull',
]);

const NON_PENALIZING_FAILURE_CODES = new Set<string>([
  'AttestationFailed',
  'HeldoutChallengeMissing',
  'ReplayCacheFull',
  'ExpiredManifest',
]);

export function zeroizeVerifyResult(r: ForgeVerificationResult): void {
  if (!r.ok) return;
  for (const t of r.unpacked.tensors) secureZero(t.data);
  if (r.decodedGradient) zeroizeDecodedGradient(r.decodedGradient);
}

function attestationCompatibilityKey(att: ForgePayoutAttestation): string {
  return [
    att.jobId,
    att.slotHash,
    att.artifactHash,
    att.payoutRecipient.toLowerCase(),
    att.amountUsdc.toString(),
    att.expiry,
    att.chainId,
    att.verifyingContract.toLowerCase(),
    att.eip712DigestHex,
  ].join('|');
}

export function findCompatibleQuorum(
  okResults: readonly OkVerificationResult[],
  minQuorum: number,
  requireOnChainQuorum: boolean,
): CompatibleQuorumSearch {
  const groups = new Map<string, OkVerificationResult[]>();
  for (const r of okResults) {
    const key = attestationCompatibilityKey(r.attestation);
    let bucket = groups.get(key);
    if (!bucket) {
      bucket = [];
      groups.set(key, bucket);
    }
    bucket.push(r);
  }

  let bestMerged: MergedQuorum | undefined;
  let mergeError: string | undefined;

  for (const group of groups.values()) {
    if (group.length < minQuorum) continue;
    try {
      const merged = mergeQuorumAttestations(
        group.map((r) => r.attestation),
        minQuorum,
      );
      if (!requireOnChainQuorum || merged.payoutReady) {
        return { satisfied: true, group, merged };
      }
      if (!bestMerged) {
        bestMerged = merged;
      }
    } catch (err) {
      if (!mergeError) {
        mergeError = sanitizeErrorMessage(err);
      }
    }
  }

  return {
    satisfied: false,
    ...(bestMerged ? { bestMerged } : {}),
    ...(mergeError ? { mergeError } : {}),
  };
}

export interface CollectQuorumParams {
  readonly verifiers: readonly ForgeVerifier[];
  readonly artifactCopy: Uint8Array;
  readonly verifyCtx: ForgeVerifyContext;
  readonly minQuorumVerifiers: number;
  readonly requireOnChainQuorum: boolean;
  readonly verifierTimeoutMs: number;
  readonly okResults: OkVerificationResult[];
  readonly failures: GateFailure[];
  readonly activeCollectorAborts: Set<() => void>;
  readonly onLaunched: () => void;
  readonly onAllVerifiersSettled: () => void;
}

export function collectQuorumVerifications(params: CollectQuorumParams): Promise<QuorumCollectorOutcome> {
  const {
    verifiers,
    artifactCopy,
    verifyCtx,
    minQuorumVerifiers,
    requireOnChainQuorum,
    verifierTimeoutMs,
    okResults,
    failures,
    activeCollectorAborts,
    onLaunched,
    onAllVerifiersSettled,
  } = params;

  return new Promise<QuorumCollectorOutcome>((resolve) => {
    let remainingPending = verifiers.length;
    let remainingVerifiers = verifiers.length;
    let done = false;
    const timers: Array<ReturnType<typeof setTimeout> | undefined> = new Array(verifiers.length);

    const releaseSharedBuffers = (): void => {
      remainingVerifiers--;
      if (remainingVerifiers <= 0) onAllVerifiersSettled();
    };

    const clearTimer = (idx: number): void => {
      const t = timers[idx];
      if (t !== undefined) {
        clearTimeout(t);
        timers[idx] = undefined;
      }
    };

    const clearAllTimers = (): void => {
      for (let i = 0; i < timers.length; i++) clearTimer(i);
    };

    const abortOnDestroy = (): void => {
      if (done) return;
      done = true;
      activeCollectorAborts.delete(abortOnDestroy);
      clearAllTimers();
      resolve({ ok: false, quorum: { satisfied: false } });
    };
    activeCollectorAborts.add(abortOnDestroy);

    const finishFailure = (quorum: CompatibleQuorumSearch): void => {
      if (done) return;
      done = true;
      activeCollectorAborts.delete(abortOnDestroy);
      clearAllTimers();
      resolve({ ok: false, quorum });
    };

    const handleFailure = (failure: GateFailure): void => {
      failures.push(failure);
      if (okResults.length + remainingPending < minQuorumVerifiers || remainingPending === 0) {
        finishFailure(findCompatibleQuorum(okResults, minQuorumVerifiers, requireOnChainQuorum));
      }
    };

    onLaunched();
    for (let i = 0; i < verifiers.length; i++) {
      const verifier = verifiers[i]!;
      let settled = false;

      timers[i] = setTimeout(() => {
        timers[i] = undefined;
        if (done || settled) return;
        settled = true;
        remainingPending--;
        handleFailure({
          ok: false,
          stage: 'gate3',
          code: 'AttestationFailed',
          reason: `Verifier timed out after ${verifierTimeoutMs} ms`,
        });
      }, verifierTimeoutMs);

      let p: Promise<ForgeVerificationResult>;
      try {
        p = Promise.resolve(verifier.verifyArtifact(artifactCopy, verifyCtx));
      } catch (err) {
        p = Promise.reject(err);
      }

      p.then(
        (res) => {
          try {
            if (done || settled) {
              zeroizeVerifyResult(res);
              return;
            }
            settled = true;
            clearTimer(i);
            remainingPending--;
            if (res.ok) {
              okResults.push(res);
              const quorum = findCompatibleQuorum(okResults, minQuorumVerifiers, requireOnChainQuorum);
              if (quorum.satisfied && quorum.group && quorum.merged) {
                done = true;
                activeCollectorAborts.delete(abortOnDestroy);
                clearAllTimers();
                resolve({ ok: true, group: quorum.group, merged: quorum.merged });
                return;
              }
              if (remainingPending === 0) finishFailure(quorum);
            } else {
              handleFailure(res);
            }
          } finally {
            releaseSharedBuffers();
          }
        },
        (err: unknown) => {
          try {
            if (done || settled) return;
            settled = true;
            clearTimer(i);
            remainingPending--;
            handleFailure({
              ok: false,
              stage: 'gate3',
              code: 'AttestationFailed',
              reason: sanitizeErrorMessage(err),
            });
          } finally {
            releaseSharedBuffers();
          }
        },
      );
    }
  });
}

export function buildQuorumFailureOutcome(
  quorum: CompatibleQuorumSearch,
  okResults: readonly OkVerificationResult[],
  failures: readonly GateFailure[],
  verifiersCount: number,
  minQuorumVerifiers: number,
): ForgeSubmissionOutcome {
  if (quorum.bestMerged) {
    return {
      accepted: false,
      byzantine: false,
      infraFailure: true,
      nonPenalizing: true,
      payoutReady: false,
      reason: 'Insufficient on-chain EVM quorum signatures',
    };
  }
  if (okResults.length < minQuorumVerifiers) {
    const primaryFailure = failures.find((f) => BYZANTINE_REJECTION_CODES.has(f.code)) ?? failures[0];
    const byzantine = failures.some((f) => BYZANTINE_REJECTION_CODES.has(f.code));
    const hasWorkerFault = failures.some((f) => !NON_PENALIZING_FAILURE_CODES.has(f.code));
    const allNonPenalizing = failures.length > 0 && !hasWorkerFault;
    const infraFailure = !byzantine && allNonPenalizing && failures.some((f) => INFRA_FAILURE_CODES.has(f.code));
    const nonPenalizing = !byzantine && allNonPenalizing;
    const baseReason = primaryFailure
      ? `${primaryFailure.stage}:${primaryFailure.code}: ${primaryFailure.reason}`
      : 'Verifier quorum not reached';
    const reason = verifiersCount > 1 ? `${baseReason} (verified ${okResults.length}/${minQuorumVerifiers})` : baseReason;
    return {
      accepted: false,
      byzantine,
      ...(infraFailure ? { infraFailure: true } : {}),
      ...(nonPenalizing ? { nonPenalizing: true } : {}),
      payoutReady: false,
      reason,
    };
  }
  return {
    accepted: false,
    byzantine: false,
    infraFailure: true,
    nonPenalizing: true,
    payoutReady: false,
    reason: quorum.mergeError ?? 'Quorum attestations do not match identical receipt fields and EIP-712 digest',
  };
}
