import {
  TensorFoldEngineClient,
  sanitizeErrorMessage,
  verifyEngineE2eKeyAnnouncement,
  verifyWitnessDocument,
  type EngineE2eKeyAnnouncement,
  type LookupFn,
  type TensorFoldBackend,
  type VerifiedWitnessDocument,
} from '@tensorfold/core';
import {
  computeManifestHash,
  evaluateComputeWindows,
  type ComputeWindowEvaluation,
  type ComputeWindowMode,
  type ComputeWindowRule,
  type SwarmStageState,
} from '@tensorfold/swarm';
import type { ServeBackendTarget } from './config.js';
import type { BackendRuntimeState, BackendSnapshot, HeaderStageState } from './pool-types.js';

export interface ProbeOptions {
  readonly now: () => number;
  readonly signal?: AbortSignal;
}

const STAGE_PRIORITY: Record<SwarmStageState, number> = { active: 0, draining: 1, paused: 2 };
const MODE_PRIORITY: Record<ComputeWindowMode, number> = { full: 0, eco: 1, paused: 2 };
const MAX_BACKOFF_MS = 60_000;

export function toHeaderStageState(state: SwarmStageState): HeaderStageState {
  if (state === 'draining') return 'STAGE_DRAINING';
  if (state === 'paused') return 'STAGE_PAUSED';
  return 'STAGE_ACTIVE';
}

export function combineStageStates(a: SwarmStageState, b: SwarmStageState): SwarmStageState {
  return STAGE_PRIORITY[a] >= STAGE_PRIORITY[b] ? a : b;
}

export function evaluateEffectiveWindow(
  globalWindows: readonly ComputeWindowRule[] | undefined,
  backendWindows: readonly ComputeWindowRule[] | undefined,
  defaultMode: ComputeWindowMode | undefined,
  nowDate: Date,
): ComputeWindowEvaluation {
  const hasGlobal = globalWindows !== undefined && globalWindows.length > 0;
  const hasLocal = backendWindows !== undefined && backendWindows.length > 0;
  if (!hasGlobal && !hasLocal) {
    return { mode: 'full', stageState: 'active', secondsUntilTransition: null, reason: 'always_active' };
  }
  const opts = { defaultMode: defaultMode ?? 'paused' } as const;
  if (hasGlobal && !hasLocal) return evaluateComputeWindows(globalWindows, nowDate, opts);
  if (!hasGlobal && hasLocal) return evaluateComputeWindows(backendWindows, nowDate, opts);
  const g = evaluateComputeWindows(globalWindows!, nowDate, opts);
  const l = evaluateComputeWindows(backendWindows!, nowDate, opts);
  const stageState = combineStageStates(g.stageState, l.stageState);
  const mode = MODE_PRIORITY[g.mode] >= MODE_PRIORITY[l.mode] ? g.mode : l.mode;
  const seconds =
    g.secondsUntilTransition === null
      ? l.secondsUntilTransition
      : l.secondsUntilTransition === null
        ? g.secondsUntilTransition
        : Math.min(g.secondsUntilTransition, l.secondsUntilTransition);
  const reason = STAGE_PRIORITY[g.stageState] >= STAGE_PRIORITY[l.stageState] ? g.reason : l.reason;
  return { mode, stageState, secondsUntilTransition: seconds, reason };
}

export function createRuntimeState(
  target: ServeBackendTarget,
  timeoutMs: number,
  maxResponseBytes: number,
  lookup?: LookupFn,
): BackendRuntimeState {
  const client =
    target.kind === 'swarm'
      ? null
      : new TensorFoldEngineClient({
          socketPath: target.socketPath,
          baseUrl: target.baseUrl,
          allowPrivateAddresses: target.allowPrivateAddresses,
          apiKey: target.apiKey,
          timeoutMs,
          maxResponseBytes,
          lookup,
        });
  return {
    target,
    client,
    swarmManifestHash: target.swarmManifest ? computeManifestHash(target.swarmManifest) : undefined,
    healthy: target.kind === 'swarm',
    capabilities: null,
    witness: null,
    e2eKey: null,
    inflight: 0,
    latencyMs: target.kind === 'swarm' ? 0 : null,
    lastProbedAtMs: 0,
    consecutiveFailures: 0,
    nextProbeAtMs: 0,
  };
}

export function effectiveMaxInflight(state: BackendRuntimeState): number {
  const configured = state.target.maxInflight;
  const reported = state.capabilities?.max_parallel;
  if (configured !== undefined && reported !== undefined) return Math.min(configured, reported);
  if (reported !== undefined) return reported;
  if (configured !== undefined) return configured;
  return 1;
}

export function effectiveBackendType(state: BackendRuntimeState): TensorFoldBackend {
  return state.capabilities?.backend ?? state.target.backendHint ?? 'cpu';
}

export const E2E_KEY_REFRESH_LEAD_MS = 5_000;

export function isCachedE2eKeyFresh(state: BackendRuntimeState, nowMs: number): boolean {
  const key = state.e2eKey;
  if (!key || key.expires_at * 1000 <= nowMs + E2E_KEY_REFRESH_LEAD_MS) return false;
  if (state.witness !== null) {
    if (key.witness !== state.witness.witness || key.signing_pubkey !== state.witness.signing_pubkey) {
      return false;
    }
  }
  return true;
}

export function sortBackendCandidates(list: BackendRuntimeState[]): BackendRuntimeState[] {
  return list.sort((a, b) => {
    const loadA = a.inflight / effectiveMaxInflight(a);
    const loadB = b.inflight / effectiveMaxInflight(b);
    if (loadA !== loadB) return loadA - loadB;
    if (a.inflight !== b.inflight) return a.inflight - b.inflight;
    const latA = a.latencyMs ?? Number.MAX_SAFE_INTEGER;
    const latB = b.latencyMs ?? Number.MAX_SAFE_INTEGER;
    if (latA !== latB) return latA - latB;
    return a.target.id.localeCompare(b.target.id);
  });
}

function markUnhealthy(state: BackendRuntimeState, nowMs: number, reason: string): void {
  state.healthy = false;
  state.witness = null;
  state.e2eKey = null;
  state.consecutiveFailures += 1;
  const backoffMs = Math.min(MAX_BACKOFF_MS, 1000 * 2 ** Math.min(6, state.consecutiveFailures - 1));
  state.nextProbeAtMs = nowMs + backoffMs;
  state.lastProbedAtMs = nowMs;
  state.lastError = reason;
}

export function snapshotBackendState(
  s: BackendRuntimeState,
  win: ComputeWindowEvaluation,
): BackendSnapshot {
  const models = s.target.swarmManifest && !s.target.models.includes(s.target.swarmManifest.modelId)
    ? Object.freeze([...s.target.models, s.target.swarmManifest.modelId])
    : s.target.models;
  return Object.freeze({
    id: s.target.id,
    kind: s.target.kind,
    backend: effectiveBackendType(s),
    models,
    healthy: s.healthy,
    stageState: win.stageState,
    mode: win.mode,
    inflight: s.inflight,
    maxInflight: effectiveMaxInflight(s),
    latencyMs: s.latencyMs,
    witnessDigest: s.witness?.witness ?? null,
    confidential: s.capabilities?.confidential ?? false,
    executionWitness: s.witness !== null,
    e2eV4: s.capabilities?.e2e_v4 ?? false,
    e2eV4KeyExchange: s.capabilities?.e2e_v4_key_exchange ?? false,
    tfActV1: s.capabilities?.tf_act_v1 ?? false,
    swarmManifestHash: s.swarmManifestHash,
    lastError: s.lastError,
  });
}

export async function probeBackendTarget(state: BackendRuntimeState, options: ProbeOptions): Promise<void> {
  const nowMs = options.now();
  if (state.target.kind === 'swarm' || !state.client) {
    state.healthy = true;
    state.lastProbedAtMs = nowMs;
    state.consecutiveFailures = 0;
    state.nextProbeAtMs = 0;
    state.lastError = undefined;
    return;
  }
  const t0 = performance.now();
  try {
    const caps = await state.client.getCapabilities(options.signal);
    if (state.target.backendHint && caps.backend !== state.target.backendHint) {
      markUnhealthy(state, nowMs, `backend_mismatch:${caps.backend}`);
      return;
    }
    const requireConf = state.target.requireConfidential ?? true;
    const requireWit = state.target.requireWitness ?? true;
    if (requireConf && !caps.confidential) {
      markUnhealthy(state, nowMs, 'confidential_required');
      return;
    }
    if (requireWit && !caps.execution_witness) {
      markUnhealthy(state, nowMs, 'witness_required');
      return;
    }
    let verifiedWitness: VerifiedWitnessDocument | null = null;
    if (requireWit || caps.execution_witness) {
      const rawWitness = await state.client.getExecutionWitness(options.signal);
      const res = verifyWitnessDocument(rawWitness, { requireConfidential: requireConf });
      if (!res.ok) {
        markUnhealthy(state, nowMs, res.reason);
        return;
      }
      verifiedWitness = res.witness;
    }
    let verifiedKey: EngineE2eKeyAnnouncement | null = null;
    if (caps.e2e_v4 && caps.e2e_v4_key_exchange) {
      const rawKey = await state.client.getE2eKey(options.signal);
      const keyRes = verifyEngineE2eKeyAnnouncement(rawKey, {
        expectedWitness: verifiedWitness?.witness,
        expectedSigningPubkey: verifiedWitness?.signing_pubkey,
        nowSeconds: Math.floor(nowMs / 1000),
      });
      if (!keyRes.ok) {
        markUnhealthy(state, nowMs, `e2e_key_invalid:${keyRes.reason}`);
        return;
      }
      verifiedKey = keyRes.announcement;
    }
    const rtt = Math.max(0, performance.now() - t0);
    state.capabilities = caps;
    state.witness = verifiedWitness;
    state.e2eKey = verifiedKey;
    state.lastWitnessDigest = verifiedWitness?.witness ?? verifiedKey?.witness ?? null;
    state.lastInstanceId = verifiedKey?.instance ?? verifiedWitness?.instance ?? null;
    state.healthy = true;
    state.latencyMs = state.latencyMs === null ? rtt : state.latencyMs * 0.7 + rtt * 0.3;
    state.lastProbedAtMs = nowMs;
    state.consecutiveFailures = 0;
    state.nextProbeAtMs = 0;
    state.lastError = undefined;
  } catch (err) {
    markUnhealthy(state, nowMs, sanitizeErrorMessage(err));
  }
}
