import type * as http from 'node:http';
import { BlockedAddressError, zeroize, type LookupFn, type ZeroLogLogger } from '@tensorfold/core';
import type { ServeAuthenticator } from './auth.js';
import type { ServeConfig } from './config.js';
import { isSafeModelId } from './http-io.js';
import { readInferencePayload } from './inference-body.js';
import { toHeaderStageState, type BackendPool, type PoolSnapshot } from './pool.js';
import {
  ProxyStreamError,
  extractAffinityHeaders,
  extractE2eRequestHeaders,
  forwardInferenceStream,
  writeJsonError,
} from './proxy-stream.js';
import type { InferenceEndpoint, SwarmInferenceHandler } from './types.js';

import {
  handleCapabilities,
  handleE2eKey,
  handleHealthz,
  handleModels,
  handlePowChallenge,
  handleWitness,
} from './server-discovery.js';

export {
  handleCapabilities,
  handleE2eKey,
  handleHealthz,
  handleModels,
  handlePowChallenge,
  handleWitness,
} from './server-discovery.js';

export type { InferenceEndpoint, SwarmInferenceHandler, SwarmRouteContext } from './types.js';

const BUILTIN_GET_ENDPOINTS = new Set<string>([
  '/healthz', '/v1/models', '/v1/capabilities', '/v1/execution/witness', '/v1/e2e/key', '/v1/pow/challenge',
]);
const INFERENCE_ENDPOINTS = new Set<string>(['/v1/chat/completions', '/v1/completions', '/v1/responses']);

export async function dispatchBuiltinRoute(
  rt: RouteRuntime,
  method: string,
  path: string,
  url: URL,
  req: http.IncomingMessage,
  res: http.ServerResponse,
): Promise<boolean> {
  if (BUILTIN_GET_ENDPOINTS.has(path)) {
    if (method !== 'GET') { writeJsonError(res, 405, 'method_not_allowed', 'HTTP method not allowed'); return true; }
    if (path === '/healthz') { handleHealthz(rt, res); return true; }
    if (path === '/v1/models') { handleModels(rt, res); return true; }
    if (path === '/v1/capabilities') { handleCapabilities(rt, res); return true; }
    if (path === '/v1/execution/witness') { handleWitness(rt, url, res); return true; }
    if (path === '/v1/e2e/key') {
      const ac = new AbortController();
      res.once('close', () => { if (!res.writableEnded) ac.abort(); });
      await handleE2eKey(rt, url, res, ac.signal, req.headers);
      return true;
    }
    handlePowChallenge(rt, res);
    return true;
  }
  if (INFERENCE_ENDPOINTS.has(path)) {
    if (method !== 'POST') { writeJsonError(res, 405, 'method_not_allowed', 'HTTP method not allowed'); return true; }
    await handleInference(rt, path as InferenceEndpoint, url, req, res);
    return true;
  }
  return false;
}

export interface RouteRuntime {
  readonly config: ServeConfig;
  readonly pool: BackendPool;
  readonly authenticator: ServeAuthenticator;
  readonly logger: ZeroLogLogger;
  readonly lookup?: LookupFn;
  readonly swarmHandler?: SwarmInferenceHandler;
  readonly isShuttingDown: () => boolean;
  readonly getPoolSnapshot: () => PoolSnapshot;
  readonly hardAbortSignal: AbortSignal;
}

export async function handleInference(
  rt: RouteRuntime,
  endpoint: InferenceEndpoint,
  url: URL,
  req: http.IncomingMessage,
  res: http.ServerResponse,
): Promise<void> {
  const startMs = performance.now();
  if (rt.isShuttingDown()) {
    writeJsonError(res, 503, 'stage_draining', 'Server is draining', { 'x-tensorfold-stage-state': 'STAGE_DRAINING' });
    return;
  }
  const overallStage = rt.pool.getOverallStageState();
  if (overallStage === 'draining' || overallStage === 'paused') {
    const stageHdr = toHeaderStageState(overallStage);
    writeJsonError(res, 503, overallStage, `Inference routing rejected: ${overallStage}`, { 'x-tensorfold-stage-state': stageHdr });
    rt.logger.info('inference_rejected', { endpoint, status: 503, reason: overallStage, stageState: stageHdr });
    return;
  }
  const auth = rt.authenticator.authenticate(req.headers, { commit: false });
  if (!auth.ok) {
    rt.logger.warn('auth_rejected', { endpoint, code: auth.code, status: auth.statusCode });
    writeJsonError(res, auth.statusCode, auth.code, auth.message);
    return;
  }
  const ac = new AbortController();
  const onAbort = (): void => ac.abort();
  const onResClose = (): void => { if (!res.writableEnded) ac.abort(); };
  req.once('aborted', onAbort);
  res.once('close', onResClose);
  rt.hardAbortSignal.addEventListener('abort', onAbort, { once: true });
  const timer = setTimeout(() => ac.abort(), rt.config.requestTimeoutMs);
  timer.unref();
  let rawBody: Buffer | undefined;
  try {
    const e2eHeaders = extractE2eRequestHeaders(req.headers);
    const affinity = extractAffinityHeaders(req.headers);
    const hasE2eHeaders =
      'x-tensorfold-e2e-v4' in e2eHeaders ||
      'x-tensorfold-buyer-epk' in e2eHeaders ||
      'x-tensorfold-response-salt' in e2eHeaders;
    if (hasE2eHeaders && !rt.config.e2ePassThrough) {
      writeJsonError(res, 403, 'e2e_passthrough_disabled', 'E2EE v4 pass-through is disabled');
      return;
    }
    const payload = await readInferencePayload(
      req, url, e2eHeaders, hasE2eHeaders, rt.config.maxRequestBytes, rt.config.requestTimeoutMs, ac.signal,
    );
    rawBody = payload.rawBody;
    if (payload.isE2e && !rt.config.e2ePassThrough) {
      writeJsonError(res, 403, 'e2e_passthrough_disabled', 'E2EE v4 pass-through is disabled');
      return;
    }
    if (affinity.witnessDigest !== undefined && payload.envelopeWitness !== undefined && affinity.witnessDigest !== payload.envelopeWitness) {
      writeJsonError(res, 400, 'invalid_witness_affinity', 'Conflicting witness affinity between header and request body');
      return;
    }
    if (affinity.instanceId !== undefined && payload.envelopeInstance !== undefined && affinity.instanceId !== payload.envelopeInstance) {
      writeJsonError(res, 400, 'invalid_witness_affinity', 'Conflicting instance affinity between header and request body');
      return;
    }
    if (!payload.model || !isSafeModelId(payload.model)) {
      writeJsonError(res, 400, 'invalid_model', 'Request must specify a valid model identifier');
      return;
    }
    if (rt.isShuttingDown()) {
      writeJsonError(res, 503, 'stage_draining', 'Server is draining', { 'x-tensorfold-stage-state': 'STAGE_DRAINING' });
      return;
    }
    const acq = rt.pool.acquireBackend(payload.model, {
      backendId: affinity.backendId,
      witnessDigest: affinity.witnessDigest ?? payload.envelopeWitness,
      instanceId: affinity.instanceId ?? payload.envelopeInstance,
      requireE2e: payload.isE2e,
    });
    if (!acq.ok) {
      const stageHdr = toHeaderStageState(acq.stageState);
      const status =
        acq.reason === 'e2e_affinity_required' ? 400 :
        acq.reason === 'model_not_found' || acq.reason === 'backend_not_found' ? 404 :
        acq.reason === 'overloaded' ? 429 : 503;
      const extra: Record<string, string> = { 'x-tensorfold-stage-state': stageHdr };
      if (status === 429) extra['retry-after'] = '1';
      writeJsonError(res, status, acq.reason, `Inference routing rejected: ${acq.reason}`, extra);
      rt.logger.info('inference_rejected', { endpoint, status, reason: acq.reason, stageState: stageHdr });
      return;
    }
    const { lease } = acq;
    try {
      if (lease.target.kind === 'swarm' && !rt.swarmHandler) {
        writeJsonError(res, 503, 'swarm_handler_unavailable', 'No swarm pipeline handler configured', { 'x-tensorfold-stage-state': lease.headerStageState });
        return;
      }
      if (auth.commitSpend && !auth.commitSpend()) {
        const code = auth.method === 'blind_voucher' ? 'voucher_already_spent' : 'pow_replay_detected';
        rt.logger.warn('auth_rejected', { endpoint, code, status: 401 });
        writeJsonError(res, 401, code, auth.method === 'blind_voucher' ? 'Blind voucher already spent' : 'Hashcash PoW solution already used');
        return;
      }
      if (lease.target.kind === 'swarm') {
        await rt.swarmHandler!({
          endpoint, model: payload.model, body: payload.bodyObj, rawBody, target: lease.target,
          e2eHeaders, res, signal: ac.signal, stageState: lease.headerStageState,
        });
        rt.logger.info('inference_completed', {
          endpoint, backend: lease.backend, status: res.statusCode, stageState: lease.headerStageState,
          durationMs: Math.round(performance.now() - startMs),
        });
        return;
      }
      const result = await forwardInferenceStream({
        target: lease.target,
        endpoint,
        rawBody,
        contentType: payload.forwardContentType,
        accept: typeof req.headers.accept === 'string' ? req.headers.accept : undefined,
        e2eHeaders,
        backend: lease.backend,
        backendId: lease.id,
        witnessDigest: lease.witness?.witness ?? null,
        stageState: lease.headerStageState,
        timeoutMs: rt.config.requestTimeoutMs,
        maxResponseBytes: rt.config.maxResponseBytes,
        clientRes: res,
        signal: ac.signal,
        lookup: rt.lookup,
      });
      const elapsed = performance.now() - startMs;
      if (result.statusCode >= 200 && result.statusCode < 300 && !result.aborted) {
        rt.pool.recordRequestLatency(lease.id, elapsed);
      }
      rt.logger.info('inference_completed', {
        endpoint, backend: lease.backend, status: result.statusCode,
        stageState: lease.headerStageState, durationMs: Math.round(elapsed), aborted: result.aborted,
      });
    } finally {
      lease.release();
    }
  } catch (err) {
    if (err instanceof ProxyStreamError) {
      if (!res.headersSent) {
        const extra = err.statusCode === 413 ? { connection: 'close' } : undefined;
        writeJsonError(res, err.statusCode, err.code, err.message, extra);
      }
      rt.logger.warn('inference_error', { endpoint, code: err.code, status: err.statusCode });
      return;
    }
    if (err instanceof BlockedAddressError) {
      if (!res.headersSent) writeJsonError(res, 502, 'blocked_upstream', 'Upstream backend address is blocked');
      rt.logger.warn('inference_error', { endpoint, code: 'blocked_upstream', status: 502 });
      return;
    }
    if (!res.headersSent) writeJsonError(res, 500, 'internal_error', 'Internal routing error');
    rt.logger.error('inference_error', { endpoint, status: 500 });
  } finally {
    if (rawBody) zeroize(rawBody);
    clearTimeout(timer);
    req.removeListener('aborted', onAbort);
    res.removeListener('close', onResClose);
    rt.hardAbortSignal.removeEventListener('abort', onAbort);
  }
}
