import type * as http from 'node:http';
import { MODEL_QUERY_RE, isSafeModelId } from './http-io.js';
import { toHeaderStageState, type HeaderStageState } from './pool.js';
import { writeJson, writeJsonError } from './proxy-stream.js';
import type { RouteRuntime } from './server-routes.js';

export { MODEL_QUERY_RE, isSafeModelId };

const BACKEND_ID_PARAM_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

export function parseModelParam(url: URL): string | undefined {
  const m = url.searchParams.get('model');
  if (m === null || m.length === 0) return undefined;
  return isSafeModelId(m) ? m : '';
}

function parseBackendIdParam(url: URL, headers?: http.IncomingHttpHeaders): string | undefined {
  const q = url.searchParams.get('backend_id');
  const raw = q !== null && q.length > 0 ? q : headers?.['x-tensorfold-backend-id'];
  if (raw === undefined) return undefined;
  if (Array.isArray(raw) || typeof raw !== 'string' || !BACKEND_ID_PARAM_RE.test(raw.trim())) return '';
  return raw.trim();
}

function getEffectiveHeaderStage(rt: RouteRuntime): HeaderStageState {
  return rt.isShuttingDown() ? 'STAGE_DRAINING' : toHeaderStageState(rt.pool.getOverallStageState());
}

export function handleHealthz(rt: RouteRuntime, res: http.ServerResponse): void {
  const snap = rt.getPoolSnapshot();
  const stageState = getEffectiveHeaderStage(rt);
  if (stageState === 'STAGE_DRAINING') {
    writeJson(res, 503, { status: 'draining', activeBackends: snap.activeBackends, stageState }, { 'x-tensorfold-stage-state': stageState });
    return;
  }
  if (stageState === 'STAGE_PAUSED' || snap.activeBackends === 0) {
    writeJson(res, 503, { status: 'paused', activeBackends: snap.activeBackends, stageState: 'STAGE_PAUSED' }, { 'x-tensorfold-stage-state': 'STAGE_PAUSED' });
    return;
  }
  writeJson(res, 200, { status: 'ok', activeBackends: snap.activeBackends, stageState }, { 'x-tensorfold-stage-state': stageState });
}

export function handleModels(rt: RouteRuntime, res: http.ServerResponse): void {
  const snap = rt.getPoolSnapshot();
  const stageState = getEffectiveHeaderStage(rt);
  const byModel = new Map<string, { backends: Set<string>; swarm: boolean; manifestHash?: string }>();
  for (const b of snap.backends) {
    if (!b.healthy || b.stageState !== 'active') continue;
    for (const modelId of b.models) {
      let entry = byModel.get(modelId);
      if (!entry) {
        entry = { backends: new Set<string>(), swarm: false };
        byModel.set(modelId, entry);
      }
      entry.backends.add(b.backend);
      if (b.kind === 'swarm') {
        entry.swarm = true;
        if (b.swarmManifestHash) entry.manifestHash = b.swarmManifestHash;
      }
    }
  }
  const data = Array.from(byModel.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([id, info]) => ({
      id,
      object: 'model',
      created: 0,
      owned_by: 'tensorfold',
      backends: Array.from(info.backends).sort(),
      swarm: info.swarm,
      ...(info.manifestHash ? { manifest_hash: info.manifestHash } : {}),
    }));
  writeJson(res, 200, { object: 'list', data }, { 'x-tensorfold-stage-state': stageState });
}

export function handleCapabilities(rt: RouteRuntime, res: http.ServerResponse): void {
  const snap = rt.getPoolSnapshot();
  const stageState = getEffectiveHeaderStage(rt);
  const active = snap.backends.filter((b) => b.healthy && b.stageState === 'active');
  const backends = Array.from(new Set(active.map((b) => b.backend))).sort();
  const maxParallel = active.reduce((sum, b) => sum + b.maxInflight, 0);
  writeJson(
    res,
    200,
    {
      backends,
      max_parallel: maxParallel,
      confidential: active.length > 0 && active.every((b) => b.confidential),
      execution_witness: active.length > 0 && active.every((b) => b.executionWitness),
      e2e_v4: rt.config.e2ePassThrough && active.some((b) => b.e2eV4),
      e2e_v4_key_exchange: rt.config.e2ePassThrough && active.some((b) => b.e2eV4KeyExchange),
      tf_act_v1: active.some((b) => b.tfActV1 || b.kind === 'swarm'),
      stage_state: stageState,
      active_backends: active.length,
      total_backends: snap.totalBackends,
      zero_log: rt.config.zeroLog,
    },
    { 'x-tensorfold-stage-state': stageState },
  );
}

export function handleWitness(rt: RouteRuntime, url: URL, res: http.ServerResponse): void {
  const model = parseModelParam(url);
  if (model === '') {
    writeJsonError(res, 400, 'invalid_model', 'Invalid model query parameter');
    return;
  }
  const stageState = getEffectiveHeaderStage(rt);
  if (stageState === 'STAGE_DRAINING' || stageState === 'STAGE_PAUSED') {
    writeJsonError(res, 503, 'witness_unavailable', 'No verified execution witness available', { 'x-tensorfold-stage-state': stageState });
    return;
  }
  const selected = rt.pool.getWitnessForModel(model);
  if (!selected) {
    writeJsonError(res, 503, 'witness_unavailable', 'No verified execution witness available', { 'x-tensorfold-stage-state': stageState });
    return;
  }
  writeJson(res, 200, { ...selected.witness, state: 'known' }, {
    'x-tensorfold-stage-state': stageState,
    'x-tensorfold-backend': selected.backend,
    'x-tensorfold-backend-id': selected.id,
    'x-tensorfold-witness': selected.witness.witness,
    'x-tensorfold-witness-digest': selected.witness.witness,
    ...(selected.witness.instance ? { 'x-tensorfold-instance': selected.witness.instance } : {}),
  });
}

export async function handleE2eKey(
  rt: RouteRuntime,
  url: URL,
  res: http.ServerResponse,
  signal: AbortSignal,
  headers?: http.IncomingHttpHeaders,
): Promise<void> {
  if (!rt.config.e2ePassThrough) {
    writeJsonError(res, 404, 'e2e_disabled', 'E2EE v4 pass-through is disabled');
    return;
  }
  const model = parseModelParam(url);
  if (model === '') {
    writeJsonError(res, 400, 'invalid_model', 'Invalid model query parameter');
    return;
  }
  const backendId = parseBackendIdParam(url, headers);
  if (backendId === '') {
    writeJsonError(res, 400, 'invalid_backend_id', 'Invalid backend identifier');
    return;
  }
  const stageState = getEffectiveHeaderStage(rt);
  if (stageState === 'STAGE_DRAINING' || stageState === 'STAGE_PAUSED') {
    writeJsonError(res, 503, 'e2e_key_unavailable', 'Server is not accepting new E2EE sessions', {
      'x-tensorfold-stage-state': stageState,
    });
    return;
  }
  try {
    const selected = await rt.pool.getE2eKeyForModel(model, signal, backendId);
    if (!selected) {
      writeJsonError(res, 503, 'e2e_key_unavailable', 'No verified E2EE v4 key available', { 'x-tensorfold-stage-state': stageState });
      return;
    }
    const witness = selected.witnessDigest ?? selected.announcement.witness;
    const outHeaders: Record<string, string> = {
      'x-tensorfold-stage-state': stageState,
      'x-tensorfold-backend': selected.backend,
      'x-tensorfold-backend-id': selected.id,
    };
    if (witness) {
      outHeaders['x-tensorfold-witness'] = witness;
      outHeaders['x-tensorfold-witness-digest'] = witness;
    }
    if (selected.announcement.instance) {
      outHeaders['x-tensorfold-instance'] = selected.announcement.instance;
    }
    writeJson(res, 200, selected.announcement, outHeaders);
  } catch {
    if (!res.headersSent && !res.destroyed) {
      writeJsonError(res, 502, 'e2e_key_fetch_failed', 'Failed to retrieve verified E2EE v4 key', { 'x-tensorfold-stage-state': stageState });
    }
  }
}

export function handlePowChallenge(rt: RouteRuntime, res: http.ServerResponse): void {
  const challenge = rt.authenticator.issuePowChallenge();
  if (!challenge) {
    writeJsonError(res, 404, 'pow_not_enabled', 'Hashcash PoW authentication is not enabled');
    return;
  }
  writeJson(res, 200, challenge);
}
