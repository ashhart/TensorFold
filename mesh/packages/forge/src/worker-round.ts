import {
  sanitizeErrorMessage,
  type WitnessKeyPair,
  type ZeroLogLogger,
} from '@tensorfold/core';
import type { ForgeRoundCheckpoint, ForgeSlotLease } from './coordinator.js';
import type { ForgeJobManifest } from './manifest.js';
import type { ForgePreemptionGate, ForgePreemptionReason } from './preemption.js';
import type { ForgeTeeAttestationQuote } from './privacy-tier.js';
import { ForgeError, secureZero, type ForgeBackendKind } from './types.js';
import type { ForgeBackendExecutor } from './worker-executors.js';
import { isTerminalLeaseError } from './worker-pow.js';
import type { ForgeWorkerClient, ForgeWorkerCycleResult } from './worker.js';

export const WORKER_RELEASE_TIMEOUT_MS = 5_000;
const MAX_SET_TIMEOUT_MS = 2_147_483_647;

export interface ForgeRoundExecHost {
  readonly backend: ForgeBackendKind;
  readonly workerAnonId: string;
  readonly payoutAddress: string;
  readonly witnessKeyPair: WitnessKeyPair;
  readonly witnessInstanceHex: string;
  readonly witnessEpoch: number;
  readonly teeAttestation?: ForgeTeeAttestationQuote;
  readonly client: ForgeWorkerClient;
  readonly preemptionGate: ForgePreemptionGate;
  readonly executor: ForgeBackendExecutor;
  readonly pollIntervalMs: number;
  readonly heartbeatIntervalMs?: number;
  readonly logger: ZeroLogLogger;
  readonly getStopSignal: () => AbortSignal | undefined;
  readonly setActiveExecAbort: (ac: AbortController | null, prev?: AbortController) => void;
}

export async function executeLeasedSlot(
  host: ForgeRoundExecHost,
  manifest: ForgeJobManifest,
  lease: ForgeSlotLease,
  effectiveMemBudgetMib: number,
  cycleSignal: AbortSignal,
): Promise<ForgeWorkerCycleResult> {
  const execAbort = new AbortController();
  const hbAbort = new AbortController();
  host.setActiveExecAbort(execAbort);
  const stopSignal = host.getStopSignal();
  const onStop = (): void => {
    if (!hbAbort.signal.aborted) hbAbort.abort();
    if (!execAbort.signal.aborted) execAbort.abort(new ForgeError('ProbeError', 'Worker stopped'));
  };
  if (stopSignal) {
    if (stopSignal.aborted) onStop();
    else stopSignal.addEventListener('abort', onStop, { once: true });
  }
  if (cycleSignal.aborted) onStop();
  else cycleSignal.addEventListener('abort', onStop, { once: true });

  let preemptedReason: ForgePreemptionReason | null = null;
  let cancelledReason: string | null = null;
  let submitting = false;
  let releasePromise: Promise<boolean> | null = null;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let hbTimer: ReturnType<typeof setInterval> | null = null;
  let hardDeadlineTimer: ReturnType<typeof setTimeout> | null = null;

  const clearTimers = (): void => {
    if (pollTimer !== null) { clearInterval(pollTimer); pollTimer = null; }
    if (hbTimer !== null) { clearInterval(hbTimer); hbTimer = null; }
    if (hardDeadlineTimer !== null) { clearTimeout(hardDeadlineTimer); hardDeadlineTimer = null; }
    if (!hbAbort.signal.aborted) hbAbort.abort();
  };

  const releaseOnce = (): Promise<boolean> => {
    if (!releasePromise) {
      releasePromise = host.client
        .releaseLease(lease.leaseId, host.workerAnonId, AbortSignal.timeout(WORKER_RELEASE_TIMEOUT_MS))
        .catch(() => false);
    }
    return releasePromise;
  };

  const triggerPreempt = (reason: ForgePreemptionReason): void => {
    if (preemptedReason !== null || cancelledReason !== null) return;
    preemptedReason = reason;
    clearTimers();
    execAbort.abort(new ForgeError('ProbeError', `Preempted: ${reason}`));
    void releaseOnce();
  };

  const triggerTerminalCancel = (reason: string): void => {
    if (cancelledReason !== null || preemptedReason !== null) return;
    cancelledReason = reason;
    clearTimers();
    execAbort.abort(new ForgeError('ProbeError', `Lease cancelled: ${reason}`));
  };

  pollTimer = setInterval(() => {
    const dec = host.preemptionGate.evaluate();
    if (dec.shouldAbortActive) triggerPreempt(dec.reason);
  }, host.pollIntervalMs);

  const rawHb =
    host.heartbeatIntervalMs !== undefined
      ? host.heartbeatIntervalMs
      : (lease.expiresAtMs - lease.leasedAtMs) / 2;
  const hbMs =
    host.heartbeatIntervalMs !== undefined
      ? host.heartbeatIntervalMs
      : Number.isFinite(rawHb)
        ? Math.min(3_600_000, Math.max(500, Math.floor(rawHb)))
        : 5_000;
  hbTimer = setInterval(() => {
    if (submitting || preemptedReason !== null || cancelledReason !== null || execAbort.signal.aborted || hbAbort.signal.aborted) {
      return;
    }
    void host.client.heartbeatLease(lease.leaseId, host.workerAnonId, hbAbort.signal).catch((err) => {
      if (submitting || hbAbort.signal.aborted) return;
      if (isTerminalLeaseError(err)) triggerTerminalCancel(sanitizeErrorMessage(err));
    });
  }, hbMs);

  const rawRemainingMs = lease.maxDeadlineMs - lease.leasedAtMs;
  if (Number.isFinite(rawRemainingMs)) {
    const remainingMs = Math.min(MAX_SET_TIMEOUT_MS, Math.max(1, Math.floor(rawRemainingMs)));
    hardDeadlineTimer = setTimeout(() => {
      triggerTerminalCancel('Lease hard deadline reached locally');
    }, remainingMs);
  }

  const boundGetRoundCheckpoint = host.client.getRoundCheckpoint
    ? async (roundIndex?: number): Promise<ForgeRoundCheckpoint | null> => {
        const targetRound = roundIndex ?? lease.roundIndex;
        const ckpt = await host.client.getRoundCheckpoint!(
          lease.jobHash,
          targetRound,
          execAbort.signal,
          { leaseId: lease.leaseId, workerAnonId: host.workerAnonId },
        );
        if (
          ckpt &&
          targetRound === lease.roundIndex &&
          lease.checkpointSha256 !== undefined &&
          ckpt.checkpointSha256 !== lease.checkpointSha256
        ) {
          secureZero(ckpt.weights);
          throw new ForgeError('ChecksumMismatch', 'Fetched checkpoint SHA-256 does not match leased checkpointSha256');
        }
        return ckpt;
      }
    : undefined;

  let artifactBytes: Uint8Array | null = null;
  try {
    if (cancelledReason !== null) {
      return { status: 'cancelled', reason: cancelledReason, leaseId: lease.leaseId };
    }
    if (host.getStopSignal()?.aborted || cycleSignal.aborted || execAbort.signal.aborted) {
      const released = await releaseOnce();
      return { status: 'preempted', reason: 'aborted', leaseId: lease.leaseId, released };
    }
    const out = await host.executor.executeSlot({
      manifest,
      lease,
      backend: host.backend,
      workerAnonId: host.workerAnonId,
      payoutAddress: host.payoutAddress,
      witnessKeyPair: host.witnessKeyPair,
      witnessInstanceHex: host.witnessInstanceHex,
      witnessEpoch: host.witnessEpoch,
      ...(host.teeAttestation ? { teeMeasurementSha256: host.teeAttestation.measurementSha256 } : {}),
      ...(boundGetRoundCheckpoint ? { getRoundCheckpoint: boundGetRoundCheckpoint } : {}),
      signal: execAbort.signal,
      effectiveMemBudgetMib,
    });
    artifactBytes = out.artifactBytes;
    if (cancelledReason !== null) {
      return { status: 'cancelled', reason: cancelledReason, leaseId: lease.leaseId };
    }
    const finalCheck = host.preemptionGate.evaluate();
    if (preemptedReason !== null || execAbort.signal.aborted || finalCheck.shouldAbortActive) {
      const reason = preemptedReason ?? (execAbort.signal.aborted ? 'aborted' : finalCheck.reason);
      const released = await releaseOnce();
      return { status: 'preempted', reason, leaseId: lease.leaseId, released };
    }
    submitting = true;
    clearTimers();
    const outcome = await host.client.submitArtifact(
      lease.leaseId,
      host.workerAnonId,
      artifactBytes,
      cycleSignal,
    );
    host.logger.info('slot_submitted', { jobHash: lease.jobHash, slotIndex: lease.slotIndex, accepted: outcome.accepted });
    return {
      status: 'submitted',
      leaseId: lease.leaseId,
      jobHash: lease.jobHash,
      slotIndex: lease.slotIndex,
      roundIndex: lease.roundIndex,
      outcome,
    };
  } catch (err) {
    if (cancelledReason !== null) return { status: 'cancelled', reason: cancelledReason, leaseId: lease.leaseId };
    if (preemptedReason !== null || execAbort.signal.aborted) {
      const released = await releaseOnce();
      return { status: 'preempted', reason: preemptedReason ?? 'aborted', leaseId: lease.leaseId, released };
    }
    if (submitting && isTerminalLeaseError(err)) {
      return { status: 'cancelled', reason: sanitizeErrorMessage(err), leaseId: lease.leaseId };
    }
    await releaseOnce();
    return { status: 'error', leaseId: lease.leaseId, reason: sanitizeErrorMessage(err) };
  } finally {
    clearTimers();
    if (stopSignal) stopSignal.removeEventListener('abort', onStop);
    cycleSignal.removeEventListener('abort', onStop);
    host.setActiveExecAbort(null, execAbort);
    if (artifactBytes) secureZero(artifactBytes);
  }
}
