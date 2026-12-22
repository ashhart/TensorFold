import { randomBytes } from 'node:crypto';
import {
  ZeroLogLogger,
  generateWitnessKeyPair,
  isLowerHex,
  sanitizeErrorMessage,
  type WitnessKeyPair,
} from '@tensorfold/core';
import type { HashcashChallenge, UnblindedVoucher } from '@tensorfold/privacy';
import type {
  ForgeClaimRequest,
  ForgeLeaseReceiptRecord,
  ForgeRoundCheckpoint,
  ForgeSlotLease,
  ForgeSubmissionOutcome,
} from './coordinator.js';
import type { ForgeJobManifest } from './manifest.js';
import { ForgePreemptionGate, type ForgePreemptionReason } from './preemption.js';
import {
  isForgePrivacyTier,
  validateTeeAttestationQuote,
  type ForgePrivacyTier,
  type ForgeTeeAttestationQuote,
} from './privacy-tier.js';
import {
  ForgeError,
  isForgeBackendKind,
  isNonZeroEvmAddress,
  secureZero,
  type ForgeBackendKind,
} from './types.js';
import { deriveWorkerAnonId } from './verifier-workloads.js';
import { createReferenceForgeExecutor, type ForgeBackendExecutor } from './worker-executors.js';
import {
  createLocalForgeClient,
  isSkippableClaimError,
  selectCompatibleManifests,
  solvePowChallengeAsync,
} from './worker-pow.js';
import { WORKER_RELEASE_TIMEOUT_MS, executeLeasedSlot } from './worker-round.js';

export { createLocalForgeClient, deriveWorkerAnonId };
export {
  WORKER_WITNESS_BINDING_DOMAIN,
  buildCanonicalForgeWitnessPath,
  computeForgeWitnessBindingHex,
  createReferenceForgeExecutor,
  type ForgeBackendExecutor,
  type ForgeExecuteContext,
  type ForgeExecutionOutput,
  type ReferenceForgeExecutorOptions,
} from './worker-executors.js';

export interface ForgeWorkerClient {
  listManifests(signal?: AbortSignal): Promise<readonly ForgeJobManifest[]>;
  getPowChallenge?(signal?: AbortSignal): Promise<HashcashChallenge | null>;
  claimSlot(request: ForgeClaimRequest, signal?: AbortSignal): Promise<ForgeSlotLease | null>;
  heartbeatLease(leaseId: string, workerAnonId: string, signal?: AbortSignal): Promise<ForgeSlotLease>;
  releaseLease(leaseId: string, workerAnonId: string, signal?: AbortSignal): Promise<boolean>;
  submitArtifact(leaseId: string, workerAnonId: string, artifactBytes: Uint8Array, signal?: AbortSignal): Promise<ForgeSubmissionOutcome>;
  getRoundCheckpoint?(
    jobHash: string,
    roundIndex?: number,
    signal?: AbortSignal,
    leaseAuth?: { readonly leaseId: string; readonly workerAnonId: string },
  ): Promise<ForgeRoundCheckpoint | null>;
  getLeaseReceipt?(leaseId: string, workerAnonId: string, signal?: AbortSignal): Promise<ForgeLeaseReceiptRecord>;
}

export interface ForgeWorkerDaemonOptions {
  readonly backend: ForgeBackendKind;
  readonly payoutAddress: string;
  readonly client: ForgeWorkerClient;
  readonly preemptionGate?: ForgePreemptionGate;
  readonly executor?: ForgeBackendExecutor;
  readonly allowSimulatedExecutor?: boolean;
  readonly witnessKeyPair?: WitnessKeyPair;
  readonly witnessInstanceHex?: string;
  readonly witnessEpoch?: number;
  readonly freeMemMib?: number;
  readonly privacyTier?: ForgePrivacyTier;
  readonly teeAttestation?: ForgeTeeAttestationQuote;
  readonly pollIntervalMs?: number;
  readonly heartbeatIntervalMs?: number;
  readonly idleBackoffMs?: number;
  readonly autoSolvePow?: boolean;
  readonly maxPowDifficultyBits?: number;
  readonly maxPowIterations?: number;
  readonly getVoucher?: () => Promise<UnblindedVoucher | undefined> | UnblindedVoucher | undefined;
  readonly logger?: ZeroLogLogger;
}

export type ForgeWorkerCycleResult =
  | { readonly status: 'idle' }
  | { readonly status: 'preempted'; readonly reason: ForgePreemptionReason; readonly leaseId?: string; readonly released?: boolean }
  | { readonly status: 'cancelled'; readonly reason: string; readonly leaseId: string }
  | {
      readonly status: 'submitted';
      readonly leaseId: string;
      readonly jobHash: string;
      readonly slotIndex: number;
      readonly roundIndex: number;
      readonly outcome: ForgeSubmissionOutcome;
    }
  | { readonly status: 'error'; readonly leaseId?: string; readonly reason: string };

const DEFAULT_POLL_INTERVAL_MS = 100;
const DEFAULT_FREE_MEM_MIB = 16_384;
const DEFAULT_IDLE_BACKOFF_MS = 500;
const DEFAULT_MAX_POW_DIFFICULTY_BITS = 20;
const DEFAULT_MAX_POW_ITERATIONS = 2_000_000;

function assertIntRange(v: number, min: number, max: number, label: string): number {
  if (!Number.isSafeInteger(v) || v < min || v > max) {
    throw new ForgeError('InvalidInput', `${label} must be an integer in ${min}..${max}`);
  }
  return v;
}

export class ForgeWorkerDaemon {
  readonly backend: ForgeBackendKind;
  readonly witnessKeyPair: WitnessKeyPair;
  readonly workerAnonId: string;
  readonly payoutAddress: string;
  readonly witnessInstanceHex: string;
  readonly witnessEpoch: number;
  readonly privacyTier: ForgePrivacyTier;

  private readonly client: ForgeWorkerClient;
  private readonly preemptionGate: ForgePreemptionGate;
  private readonly executor: ForgeBackendExecutor;
  private readonly freeMemMib: number;
  private readonly teeAttestation?: ForgeTeeAttestationQuote;
  private readonly pollIntervalMs: number;
  private readonly heartbeatIntervalMs?: number;
  private readonly idleBackoffMs: number;
  private readonly autoSolvePow: boolean;
  private readonly maxPowDifficultyBits: number;
  private readonly maxPowIterations: number;
  private readonly getVoucher?: ForgeWorkerDaemonOptions['getVoucher'];
  private readonly logger: ZeroLogLogger;
  private running = false;
  private cycleInFlight = false;
  private stopController: AbortController | null = null;
  private activeCycleAbort: AbortController | null = null;
  private activeExecAbort: AbortController | null = null;

  constructor(options: ForgeWorkerDaemonOptions) {
    if (!isForgeBackendKind(options.backend)) throw new ForgeError('InvalidInput', `Unsupported backend: ${String(options.backend)}`);
    if (!isNonZeroEvmAddress(options.payoutAddress)) throw new ForgeError('InvalidInput', 'payoutAddress must be a non-zero EVM address');
    this.pollIntervalMs = assertIntRange(options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS, 10, 10_000, 'pollIntervalMs');
    this.freeMemMib = assertIntRange(options.freeMemMib ?? DEFAULT_FREE_MEM_MIB, 1, Number.MAX_SAFE_INTEGER, 'freeMemMib');
    this.witnessEpoch = assertIntRange(options.witnessEpoch ?? 1, 0, Number.MAX_SAFE_INTEGER, 'witnessEpoch');
    this.idleBackoffMs = assertIntRange(options.idleBackoffMs ?? DEFAULT_IDLE_BACKOFF_MS, 1, 600_000, 'idleBackoffMs');
    this.maxPowDifficultyBits = assertIntRange(options.maxPowDifficultyBits ?? DEFAULT_MAX_POW_DIFFICULTY_BITS, 1, 32, 'maxPowDifficultyBits');
    this.maxPowIterations = assertIntRange(options.maxPowIterations ?? DEFAULT_MAX_POW_ITERATIONS, 1, Number.MAX_SAFE_INTEGER, 'maxPowIterations');
    if (options.heartbeatIntervalMs !== undefined) {
      this.heartbeatIntervalMs = assertIntRange(options.heartbeatIntervalMs, 10, 3_600_000, 'heartbeatIntervalMs');
    }
    this.backend = options.backend;
    this.witnessKeyPair = options.witnessKeyPair ?? generateWitnessKeyPair();
    this.workerAnonId = deriveWorkerAnonId(this.witnessKeyPair.publicKeyBytes);
    this.payoutAddress = options.payoutAddress;
    this.witnessInstanceHex = options.witnessInstanceHex ?? randomBytes(16).toString('hex');
    if (!isLowerHex(this.witnessInstanceHex, 32)) throw new ForgeError('InvalidInput', 'witnessInstanceHex must be 32 lowercase hex');
    this.client = options.client;
    this.preemptionGate = options.preemptionGate ?? new ForgePreemptionGate();
    if (options.executor) {
      if (options.executor.backend !== options.backend) throw new ForgeError('InvalidInput', 'Executor backend does not match worker backend');
      if (options.executor.isSimulated === true && options.allowSimulatedExecutor !== true) {
        throw new ForgeError('InvalidInput', 'Simulated executor requires allowSimulatedExecutor: true');
      }
      this.executor = options.executor;
    } else {
      if (options.allowSimulatedExecutor !== true) {
        throw new ForgeError('InvalidInput', 'ForgeWorkerDaemon requires an explicit executor; pass allowSimulatedExecutor: true only for local simulation');
      }
      this.executor = createReferenceForgeExecutor(options.backend);
    }
    const privacyTier = options.privacyTier ?? 'zero_log_ephemeral';
    if (!isForgePrivacyTier(privacyTier)) throw new ForgeError('InvalidInput', `Unsupported privacyTier: ${String(privacyTier)}`);
    if (privacyTier === 'hardware_tee') {
      if (!options.teeAttestation) throw new ForgeError('InvalidInput', 'hardware_tee worker requires a valid teeAttestation quote');
      this.teeAttestation = validateTeeAttestationQuote(options.teeAttestation);
    } else if (options.teeAttestation !== undefined) {
      this.teeAttestation = validateTeeAttestationQuote(options.teeAttestation);
    }
    this.privacyTier = privacyTier;
    this.autoSolvePow = options.autoSolvePow ?? true;
    this.getVoucher = options.getVoucher;
    this.logger = options.logger ?? new ZeroLogLogger({ service: 'forge-worker', minLevel: 'error', onForbiddenKey: 'throw', sink: () => {} });
  }

  get isRunning(): boolean { return this.running; }

  async runOnce(targetJobHash?: string): Promise<ForgeWorkerCycleResult> {
    if (this.cycleInFlight) return { status: 'error', reason: 'A worker cycle is already in progress' };
    this.cycleInFlight = true;
    const cycleAbort = new AbortController();
    const stopSig = this.stopController?.signal;
    const onStopAbort = (): void => cycleAbort.abort();
    if (stopSig) {
      if (stopSig.aborted) cycleAbort.abort();
      else stopSig.addEventListener('abort', onStopAbort, { once: true });
    }
    this.activeCycleAbort = cycleAbort;
    try {
      return await this.runOnceInternal(targetJobHash, cycleAbort.signal);
    } finally {
      stopSig?.removeEventListener('abort', onStopAbort);
      if (this.activeCycleAbort === cycleAbort) this.activeCycleAbort = null;
      this.cycleInFlight = false;
    }
  }

  private async runOnceInternal(targetJobHash: string | undefined, cycleSignal: AbortSignal): Promise<ForgeWorkerCycleResult> {
    const isStopped = (): boolean => Boolean(this.stopController?.signal.aborted || cycleSignal.aborted);
    if (isStopped()) return { status: 'preempted', reason: 'aborted' };
    const preDecision = this.preemptionGate.evaluate();
    if (!preDecision.allowClaim) return { status: 'preempted', reason: preDecision.reason };
    const effectiveMem = Math.min(this.freeMemMib, preDecision.effectiveMemBudgetMib);
    let manifests: readonly ForgeJobManifest[];
    try { manifests = await this.client.listManifests(cycleSignal); }
    catch (err) { if (isStopped()) return { status: 'preempted', reason: 'aborted' }; throw err; }
    if (isStopped()) return { status: 'preempted', reason: 'aborted' };
    const candidates = selectCompatibleManifests({
      manifests, targetJobHash, backend: this.backend, effectiveMem,
      privacyTier: this.privacyTier, teeAttestation: this.teeAttestation, nowUnix: Math.floor(Date.now() / 1000),
    });
    if (candidates.length === 0) return { status: 'idle' };

    const voucher = this.getVoucher ? await this.getVoucher() : undefined;
    let lease: ForgeSlotLease | null = null;
    let picked: { readonly manifest: ForgeJobManifest; readonly jobHash: string } | null = null;
    try {
      if (isStopped()) return { status: 'preempted', reason: 'aborted' };
      let pow: ForgeClaimRequest['pow'];
      if (!voucher && this.autoSolvePow && this.client.getPowChallenge) {
        let challenge: HashcashChallenge | null;
        try { challenge = await this.client.getPowChallenge(cycleSignal); }
        catch (err) { if (isStopped()) return { status: 'preempted', reason: 'aborted' }; throw err; }
        if (challenge) {
          const solved = await solvePowChallengeAsync({
            challenge, maxPowDifficultyBits: this.maxPowDifficultyBits, maxPowIterations: this.maxPowIterations,
            preemptionGate: this.preemptionGate, cycleSignal, stopSignal: this.stopController?.signal,
          });
          if (!solved.ok) return { status: 'preempted', reason: solved.reason };
          pow = { challenge, counter: solved.counter };
        }
      }
      for (const candidate of candidates) {
        if (isStopped()) return { status: 'preempted', reason: 'aborted' };
        try {
          const claimed = await this.client.claimSlot({
            jobHash: candidate.jobHash, workerAnonId: this.workerAnonId, backend: this.backend,
            freeMemMib: effectiveMem, claimRequestId: randomBytes(16).toString('hex'), privacyTier: this.privacyTier,
            ...(this.teeAttestation ? { teeAttestation: this.teeAttestation } : {}),
            ...(pow ? { pow } : {}), ...(voucher ? { voucher } : {}),
          }, cycleSignal);
          if (claimed) { lease = claimed; picked = candidate; break; }
        } catch (err) {
          if (isStopped()) return { status: 'preempted', reason: 'aborted' };
          if (isSkippableClaimError(err)) continue;
          throw err;
        }
      }
    } finally {
      if (voucher) secureZero(voucher.token);
    }
    if (!lease || !picked) return { status: 'idle' };
    if (isStopped()) {
      const released = await this.client
        .releaseLease(lease.leaseId, this.workerAnonId, AbortSignal.timeout(WORKER_RELEASE_TIMEOUT_MS))
        .catch(() => false);
      return { status: 'preempted', reason: 'aborted', leaseId: lease.leaseId, released };
    }
    return executeLeasedSlot({
      backend: this.backend, workerAnonId: this.workerAnonId, payoutAddress: this.payoutAddress,
      witnessKeyPair: this.witnessKeyPair, witnessInstanceHex: this.witnessInstanceHex, witnessEpoch: this.witnessEpoch,
      teeAttestation: this.teeAttestation, client: this.client, preemptionGate: this.preemptionGate,
      executor: this.executor, pollIntervalMs: this.pollIntervalMs, heartbeatIntervalMs: this.heartbeatIntervalMs,
      logger: this.logger, getStopSignal: () => this.stopController?.signal,
      setActiveExecAbort: (ac, prev) => { if (ac !== null) this.activeExecAbort = ac; else if (this.activeExecAbort === prev) this.activeExecAbort = null; },
    }, picked.manifest, lease, effectiveMem, cycleSignal);
  }

  async start(
    targetJobHash?: string,
    onCycle?: (result: ForgeWorkerCycleResult) => void,
  ): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.stopController = new AbortController();
    try {
      while (this.running && !this.stopController.signal.aborted) {
        const res = await this.runOnce(targetJobHash).catch((err): ForgeWorkerCycleResult => ({
          status: 'error', reason: sanitizeErrorMessage(err),
        }));
        onCycle?.(res);
        if (!this.running || this.stopController.signal.aborted) break;
        if (res.status === 'idle' || res.status === 'preempted' || res.status === 'error') {
          await new Promise<void>((resolve) => {
            const sig = this.stopController?.signal;
            if (!sig || sig.aborted) { resolve(); return; }
            const onAbort = (): void => { clearTimeout(t); resolve(); };
            const t = setTimeout(() => { sig.removeEventListener('abort', onAbort); resolve(); }, this.idleBackoffMs);
            sig.addEventListener('abort', onAbort, { once: true });
          });
        }
      }
    } finally {
      this.running = false;
      this.stopController = null;
    }
  }

  stop(): void {
    this.running = false;
    this.stopController?.abort();
    this.activeCycleAbort?.abort();
    this.activeExecAbort?.abort();
  }
}
