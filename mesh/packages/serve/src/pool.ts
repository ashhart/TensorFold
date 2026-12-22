import {
  verifyEngineE2eKeyAnnouncement,
  type EngineE2eKeyAnnouncement,
  type ZeroLogLogger,
} from '@tensorfold/core';
import type { ComputeWindowEvaluation, SwarmStageState } from '@tensorfold/swarm';
import type { ServeConfig } from './config.js';
import {
  combineStageStates,
  createRuntimeState,
  effectiveBackendType,
  evaluateEffectiveWindow,
  isCachedE2eKeyFresh,
  probeBackendTarget,
  snapshotBackendState,
  toHeaderStageState,
} from './pool-probe.js';
import { acquireBackendCandidate, raceWithSignal, selectDiscoveryCandidate } from './pool-select.js';
import type {
  AcquireBackendOptions,
  AcquireBackendResult,
  BackendPoolOptions,
  BackendRuntimeState,
  BackendSnapshot,
  PoolSnapshot,
  SelectedE2eKeyResult,
  SelectedWitnessResult,
} from './pool-types.js';

export * from './pool-types.js';
export { combineStageStates, toHeaderStageState } from './pool-probe.js';

export class BackendPool {
  private readonly config: ServeConfig;
  private readonly states: readonly BackendRuntimeState[];
  private readonly byId: ReadonlyMap<string, BackendRuntimeState>;
  private readonly now: () => number;
  private readonly logger?: ZeroLogLogger;
  private readonly inFlightProbes = new Map<string, Promise<void>>();
  private readonly inFlightKeyFetches = new Map<string, Promise<EngineE2eKeyAnnouncement | null>>();

  constructor(config: ServeConfig, options: BackendPoolOptions = {}) {
    this.config = config;
    this.now = options.now ?? Date.now;
    this.logger = options.logger;
    const states = config.backends.map((target) =>
      createRuntimeState(target, config.requestTimeoutMs, config.maxResponseBytes, options.lookup),
    );
    this.states = states;
    this.byId = new Map(states.map((s) => [s.target.id, s]));
  }

  evaluateBackendWindow(id: string): ComputeWindowEvaluation {
    const state = this.byId.get(id);
    return evaluateEffectiveWindow(
      this.config.computeWindows,
      state?.target.computeWindows,
      this.config.defaultComputeMode,
      new Date(this.now()),
    );
  }

  private runCoalescedProbe(state: BackendRuntimeState, signal?: AbortSignal): Promise<void> {
    const id = state.target.id;
    let pending = this.inFlightProbes.get(id);
    if (!pending) {
      pending = probeBackendTarget(state, { now: this.now, signal })
        .then(() => {
          if (!state.healthy) {
            this.logger?.warn('backend_probe_failed', { backendId: id, reason: state.lastError ?? 'unhealthy' });
          }
        })
        .finally(() => { this.inFlightProbes.delete(id); });
      this.inFlightProbes.set(id, pending);
    }
    return raceWithSignal(pending, signal);
  }

  async probeBackend(id: string, signal?: AbortSignal): Promise<BackendSnapshot> {
    const state = this.byId.get(id);
    if (!state) throw new Error(`Unknown backend id: ${id}`);
    await this.runCoalescedProbe(state, signal);
    return snapshotBackendState(state, this.evaluateBackendWindow(id));
  }

  async probeAll(options: { readonly force?: boolean; readonly signal?: AbortSignal } = {}): Promise<PoolSnapshot> {
    const nowMs = this.now();
    await Promise.all(
      this.states.map(async (state) => {
        if (!options.force && state.nextProbeAtMs > nowMs) return;
        if (options.signal?.aborted) return;
        await this.runCoalescedProbe(state, options.signal).catch(() => {});
      }),
    );
    return this.getSnapshot();
  }

  acquireBackend(model: string, options: AcquireBackendOptions = {}): AcquireBackendResult {
    return acquireBackendCandidate(
      this.states,
      model,
      options,
      (id) => this.evaluateBackendWindow(id).stageState,
      () => this.getOverallStageState(),
      this.now(),
    );
  }

  recordRequestLatency(id: string, latencyMs: number): void {
    const state = this.byId.get(id);
    if (!state || !Number.isFinite(latencyMs) || latencyMs < 0) return;
    state.latencyMs = state.latencyMs === null ? latencyMs : state.latencyMs * 0.7 + latencyMs * 0.3;
  }

  getWitnessForModel(model?: string): SelectedWitnessResult | null {
    const chosen = selectDiscoveryCandidate(
      this.states, model, (id) => this.evaluateBackendWindow(id).stageState, { requireWitness: true },
    );
    if (!chosen || !chosen.witness) return null;
    return {
      id: chosen.target.id,
      backend: effectiveBackendType(chosen),
      witness: chosen.witness,
      stageState: this.evaluateBackendWindow(chosen.target.id).stageState,
    };
  }

  private fetchCoalescedE2eKey(state: BackendRuntimeState, signal?: AbortSignal): Promise<EngineE2eKeyAnnouncement | null> {
    const id = state.target.id;
    let pending = this.inFlightKeyFetches.get(id);
    if (!pending) {
      pending = (async () => {
        const rawKey = await state.client!.getE2eKey();
        const verified = verifyEngineE2eKeyAnnouncement(rawKey, {
          expectedWitness: state.witness?.witness,
          expectedSigningPubkey: state.witness?.signing_pubkey,
          nowSeconds: Math.floor(this.now() / 1000),
        });
        if (!verified.ok) return null;
        state.e2eKey = verified.announcement;
        state.lastWitnessDigest = state.witness?.witness ?? verified.announcement.witness;
        state.lastInstanceId = verified.announcement.instance;
        return verified.announcement;
      })().finally(() => { this.inFlightKeyFetches.delete(id); });
      this.inFlightKeyFetches.set(id, pending);
    }
    return raceWithSignal(pending, signal);
  }

  async getE2eKeyForModel(model?: string, signal?: AbortSignal, backendId?: string): Promise<SelectedE2eKeyResult | null> {
    const chosen = selectDiscoveryCandidate(
      this.states, model, (id) => this.evaluateBackendWindow(id).stageState, { requireE2e: true, backendId },
    );
    if (!chosen || !chosen.client) return null;
    let announcement = isCachedE2eKeyFresh(chosen, this.now()) ? chosen.e2eKey : null;
    if (!announcement) {
      announcement = await this.fetchCoalescedE2eKey(chosen, signal);
      if (!announcement) return null;
    }
    return {
      id: chosen.target.id,
      backend: effectiveBackendType(chosen),
      announcement,
      witnessDigest: chosen.witness?.witness ?? announcement.witness,
      stageState: this.evaluateBackendWindow(chosen.target.id).stageState,
    };
  }

  getOverallStageState(): SwarmStageState {
    const globalEval = evaluateEffectiveWindow(
      this.config.computeWindows, undefined, this.config.defaultComputeMode, new Date(this.now()),
    );
    if (globalEval.stageState === 'paused') return 'paused';
    let bestHealthy: SwarmStageState | null = null;
    for (const s of this.states) {
      if (!s.healthy) continue;
      const st = this.evaluateBackendWindow(s.target.id).stageState;
      if (bestHealthy === null) bestHealthy = st;
      else if (st === 'active' || (st === 'draining' && bestHealthy === 'paused')) bestHealthy = st;
    }
    return bestHealthy === null ? 'paused' : combineStageStates(globalEval.stageState, bestHealthy);
  }

  getSnapshot(): PoolSnapshot {
    const backends = Object.freeze(this.states.map((s) => snapshotBackendState(s, this.evaluateBackendWindow(s.target.id))));
    const activeBackends = backends.filter((b) => b.healthy && b.stageState === 'active').length;
    const totalInflight = backends.reduce((sum, b) => sum + b.inflight, 0);
    const stageState = this.getOverallStageState();
    return Object.freeze({
      stageState,
      headerStageState: toHeaderStageState(stageState),
      activeBackends,
      totalBackends: backends.length,
      totalInflight,
      backends,
    });
  }
}
