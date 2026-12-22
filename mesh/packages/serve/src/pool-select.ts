import type { SwarmStageState } from '@tensorfold/swarm';
import type { ServeBackendTarget } from './config.js';
import {
  effectiveBackendType,
  effectiveMaxInflight,
  isCachedE2eKeyFresh,
  sortBackendCandidates,
} from './pool-probe.js';
import type { AcquireBackendOptions, AcquireBackendResult, BackendRuntimeState } from './pool-types.js';

export function targetServesModel(target: ServeBackendTarget, model: string): boolean {
  return target.models.includes(model) || target.swarmManifest?.modelId === model;
}

export function raceWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(new Error('Aborted'));
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(new Error('Aborted'));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (val) => { signal.removeEventListener('abort', onAbort); resolve(val); },
      (err) => { signal.removeEventListener('abort', onAbort); reject(err); },
    );
  });
}

export function selectDiscoveryCandidate(
  states: readonly BackendRuntimeState[],
  model: string | undefined,
  getStage: (id: string) => SwarmStageState,
  opts: { readonly requireWitness?: boolean; readonly requireE2e?: boolean; readonly backendId?: string },
): BackendRuntimeState | null {
  const candidates = states.filter((s) => {
    if (!s.healthy) return false;
    if (opts.backendId && s.target.id !== opts.backendId) return false;
    if (model && !targetServesModel(s.target, model)) return false;
    if (getStage(s.target.id) !== 'active') return false;
    if (opts.requireWitness && s.witness === null) return false;
    if (opts.requireE2e && (!s.client || !s.capabilities?.e2e_v4 || (!s.capabilities.e2e_v4_key_exchange && s.e2eKey === null))) {
      return false;
    }
    return true;
  });
  return candidates.length === 0 ? null : sortBackendCandidates(candidates)[0]!;
}

function matchesScopedWitness(s: BackendRuntimeState, witnessDigest: string): boolean {
  if (s.witness !== null || s.e2eKey !== null) {
    return s.witness?.witness === witnessDigest || s.e2eKey?.witness === witnessDigest;
  }
  return s.lastWitnessDigest === witnessDigest;
}

function matchesScopedInstance(s: BackendRuntimeState, instanceId: string): boolean {
  if (s.e2eKey !== null || s.witness !== null) {
    return s.e2eKey?.instance === instanceId || s.witness?.instance === instanceId;
  }
  return s.lastInstanceId === instanceId;
}

export function acquireBackendCandidate(
  states: readonly BackendRuntimeState[],
  model: string,
  options: AcquireBackendOptions,
  getStage: (id: string) => SwarmStageState,
  getOverallStage: () => SwarmStageState,
  nowMs = Date.now(),
): AcquireBackendResult {
  const matching = states.filter((s) => targetServesModel(s.target, model));
  if (matching.length === 0) {
    return { ok: false, reason: 'model_not_found', stageState: getOverallStage() };
  }
  const scoped = options.backendId ? matching.filter((s) => s.target.id === options.backendId) : matching;
  if (scoped.length === 0) {
    return { ok: false, reason: 'backend_not_found', stageState: getOverallStage() };
  }
  const scopedE2e = options.requireE2e
    ? scoped.filter((s) => s.capabilities?.e2e_v4 === true || s.e2eKey !== null)
    : [];
  if (options.requireE2e && !options.backendId) {
    let matchingScopedE2e = scopedE2e;
    if (options.witnessDigest) {
      matchingScopedE2e = matchingScopedE2e.filter((s) => matchesScopedWitness(s, options.witnessDigest!));
    }
    if (options.instanceId) {
      matchingScopedE2e = matchingScopedE2e.filter((s) => matchesScopedInstance(s, options.instanceId!));
    }
    if (matchingScopedE2e.length > 1) {
      return { ok: false, reason: 'e2e_affinity_required', stageState: getOverallStage() };
    }
  }
  const healthy = scoped.filter((s) => {
    if (!s.healthy) return false;
    if (s.target.kind !== 'swarm' && (s.target.requireWitness ?? true) && s.witness === null) return false;
    return true;
  });
  if (healthy.length === 0) {
    return { ok: false, reason: 'unhealthy', stageState: getOverallStage() };
  }
  let eligible = healthy;
  if (options.requireE2e) {
    const e2eCapable = eligible.filter((s) => s.capabilities?.e2e_v4 === true);
    if (e2eCapable.length > 0) {
      eligible = e2eCapable;
    } else if (scopedE2e.length === 0 && options.witnessDigest === undefined && options.instanceId === undefined) {
      eligible = eligible.filter((s) => s.target.kind === 'swarm');
    } else {
      eligible = [];
    }
    if (eligible.length === 0) return { ok: false, reason: 'e2e_unavailable', stageState: getOverallStage() };
  }
  if (options.witnessDigest) {
    eligible = eligible.filter(
      (s) =>
        s.witness?.witness === options.witnessDigest ||
        (isCachedE2eKeyFresh(s, nowMs) && s.e2eKey?.witness === options.witnessDigest),
    );
    if (eligible.length === 0) return { ok: false, reason: 'e2e_unavailable', stageState: getOverallStage() };
  }
  if (options.instanceId) {
    eligible = eligible.filter((s) => {
      const freshKey = isCachedE2eKeyFresh(s, nowMs) ? s.e2eKey : null;
      return freshKey ? freshKey.instance === options.instanceId : s.witness?.instance === options.instanceId;
    });
    if (eligible.length === 0) return { ok: false, reason: 'e2e_unavailable', stageState: getOverallStage() };
  }
  const active: BackendRuntimeState[] = [];
  let sawDraining = false;
  for (const s of eligible) {
    const st = getStage(s.target.id);
    if (st === 'active') active.push(s);
    else if (st === 'draining') sawDraining = true;
  }
  if (active.length === 0) {
    return { ok: false, reason: sawDraining ? 'draining' : 'paused', stageState: sawDraining ? 'draining' : 'paused' };
  }
  const available = active.filter((s) => s.inflight < effectiveMaxInflight(s));
  if (available.length === 0) {
    return { ok: false, reason: 'overloaded', stageState: 'active' };
  }
  const chosen = sortBackendCandidates(available)[0]!;
  chosen.inflight += 1;
  let released = false;
  return {
    ok: true,
    lease: {
      id: chosen.target.id,
      target: chosen.target,
      backend: effectiveBackendType(chosen),
      capabilities: chosen.capabilities,
      witness: chosen.witness,
      stageState: 'active',
      headerStageState: 'STAGE_ACTIVE',
      release: () => {
        if (released) return;
        released = true;
        chosen.inflight = Math.max(0, chosen.inflight - 1);
      },
    },
  };
}
