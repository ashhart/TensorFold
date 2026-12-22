import type { IncomingMessage, ServerResponse } from 'node:http';
import { isForbiddenKey, isLowerHex, parseP256PublicKey, type TensorFoldBackend } from '@tensorfold/core';
import { PRIVACY_BOUNDARY_STATEMENT, type HeaderStageState, type PoolSnapshot } from '@tensorfold/serve';
import { formatSwarmMagnet, type SwarmManifest } from '@tensorfold/swarm';
import type { AdapterHealthPayload, MarketplaceNetworkKind, ServiceDescriptor } from './adapter.js';

const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/;
const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,191}$/;
const STAGE_STATES = new Set<HeaderStageState>(['STAGE_ACTIVE', 'STAGE_DRAINING', 'STAGE_PAUSED']);

export class AdapterValidationError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.name = 'AdapterValidationError';
    this.code = code;
  }
}

export interface SnapshotSummary {
  readonly healthyBackends: number;
  readonly totalBackends: number;
  readonly backends: TensorFoldBackend[];
  readonly models: string[];
  readonly e2eSupported: boolean;
  readonly witnessSupported: boolean;
  readonly confidential: boolean;
}

export function createHeaderMap(initial?: Readonly<Record<string, string>>): Record<string, string> {
  const out = Object.create(null) as Record<string, string>;
  if (initial) {
    for (const key of Object.keys(initial)) {
      if (!isForbiddenKey(key) && !isForbiddenKey(key.toLowerCase())) {
        out[key] = initial[key]!;
      }
    }
  }
  return out;
}

export function isSafeModelId(model: string): boolean {
  if (typeof model !== 'string' || !MODEL_ID_RE.test(model) || model.includes('..')) return false;
  for (const seg of model.split('/')) {
    if (seg.length === 0 || seg === '.' || seg === '..') return false;
  }
  return true;
}

export function sanitizeHeaderValue(value: string, fieldName: string, maxLen = 512): string {
  if (typeof value !== 'string') {
    throw new AdapterValidationError('InvalidHeaderValue', `${fieldName} must be a string`);
  }
  if (CONTROL_CHAR_RE.test(value)) {
    throw new AdapterValidationError('ControlCharInHeader', `${fieldName} contains forbidden control characters`);
  }
  const trimmed = value.trim();
  if (trimmed.length === 0 || trimmed.length > maxLen) {
    throw new AdapterValidationError('InvalidHeaderLength', `${fieldName} must be 1..${maxLen} characters`);
  }
  return trimmed;
}

export function assertLowerHex(value: string, length: number, fieldName: string): string {
  if (typeof value !== 'string' || !isLowerHex(value, length)) {
    throw new AdapterValidationError('InvalidHex', `${fieldName} must be ${length}-char lowercase hex`);
  }
  return value;
}

export function assertP256PubkeyHex(value: string, fieldName: string): string {
  assertLowerHex(value, 130, fieldName);
  try {
    parseP256PublicKey(value);
  } catch {
    throw new AdapterValidationError('InvalidPublicKey', `${fieldName} must be a valid uncompressed P-256 public key`);
  }
  return value;
}

export function assertHeaderStageState(value: string): HeaderStageState {
  if (!STAGE_STATES.has(value as HeaderStageState)) {
    throw new AdapterValidationError('InvalidStageState', `Unsupported stage state: ${value}`);
  }
  return value as HeaderStageState;
}

export function assertNonNegativeSafeInt(value: unknown, fieldName: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new AdapterValidationError('InvalidInteger', `${fieldName} must be a non-negative safe integer`);
  }
  return value;
}

export function stageStateToHttpStatus(stageState: HeaderStageState): number {
  return assertHeaderStageState(stageState) === 'STAGE_ACTIVE' ? 200 : 503;
}

export function summarizePoolSnapshot(snapshot: PoolSnapshot): SnapshotSummary {
  const active = snapshot.backends.filter((b) => b.healthy && b.stageState === 'active');
  const backendSet = new Set<TensorFoldBackend>();
  const modelSet = new Set<string>();
  for (const b of active) {
    backendSet.add(b.backend);
    for (const m of b.models) modelSet.add(m);
  }
  return {
    healthyBackends: active.length,
    totalBackends: snapshot.totalBackends,
    backends: Array.from(backendSet).sort(),
    models: Array.from(modelSet).sort(),
    e2eSupported: active.length > 0 && active.some((b) => b.e2eV4),
    witnessSupported: active.length > 0 && active.some((b) => b.executionWitness),
    confidential: active.length > 0 && active.every((b) => b.confidential),
  };
}

export function buildBaseServiceDescriptor(params: {
  readonly id: string;
  readonly network: MarketplaceNetworkKind;
  readonly protocolVersion: string;
  readonly snapshot: PoolSnapshot;
  readonly manifests?: readonly SwarmManifest[] | undefined;
  readonly metadata: Record<string, unknown>;
}): ServiceDescriptor {
  const summary = summarizePoolSnapshot(params.snapshot);
  const swarmManifestUris = params.manifests ? params.manifests.map((m) => formatSwarmMagnet(m)) : [];
  return {
    id: params.id,
    network: params.network,
    protocolVersion: params.protocolVersion,
    engine: 'tensorfold',
    backends: summary.backends,
    models: summary.models,
    stageState: params.snapshot.headerStageState,
    healthyBackends: summary.healthyBackends,
    e2eSupported: summary.e2eSupported,
    witnessSupported: summary.witnessSupported,
    privacyBoundary: PRIVACY_BOUNDARY_STATEMENT,
    swarmManifestUris,
    metadata: params.metadata,
  };
}

export function buildBaseHealthPayload(
  network: MarketplaceNetworkKind,
  snapshot: PoolSnapshot,
  extra?: Record<string, unknown>,
): AdapterHealthPayload {
  const summary = summarizePoolSnapshot(snapshot);
  let status: AdapterHealthPayload['status'] = 'ok';
  if (snapshot.headerStageState === 'STAGE_DRAINING') {
    status = 'draining';
  } else if (snapshot.headerStageState === 'STAGE_PAUSED' || summary.healthyBackends === 0) {
    status = 'degraded';
  }
  return {
    status,
    network,
    stageState: snapshot.headerStageState,
    healthyBackends: summary.healthyBackends,
    totalBackends: summary.totalBackends,
    models: summary.models,
    backends: summary.backends,
    ...(extra !== undefined ? { extra } : {}),
  };
}

export function parseAdapterRequest(req: IncomingMessage): { readonly method: string; readonly url: URL } | null {
  try {
    const url = new URL(req.url ?? '/', 'http://tensorfold.local');
    return { method: (req.method ?? 'GET').toUpperCase(), url };
  } catch {
    return null;
  }
}

function mergeResponseHeaders(defaults: Record<string, string>, extra?: Record<string, string>): Record<string, string> {
  const out = Object.create(null) as Record<string, string>;
  for (const [k, v] of Object.entries(defaults)) {
    const lower = k.toLowerCase();
    if (!isForbiddenKey(lower)) out[lower] = v;
  }
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      const lower = k.toLowerCase();
      if (!isForbiddenKey(lower)) out[lower] = v;
    }
  }
  return out;
}

export function writeAdapterJson(
  res: ServerResponse,
  statusCode: number,
  payload: unknown,
  extraHeaders?: Record<string, string>,
): void {
  if (res.writableEnded || res.destroyed) return;
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  const headers = mergeResponseHeaders(
    {
      'content-type': 'application/json; charset=utf-8',
      'content-length': String(body.byteLength),
      'cache-control': 'no-store',
      'x-content-type-options': 'nosniff',
    },
    extraHeaders,
  );
  res.writeHead(statusCode, headers);
  res.end(body);
}

export function writeAdapterText(
  res: ServerResponse,
  statusCode: number,
  text: string,
  contentType: string,
  extraHeaders?: Record<string, string>,
): void {
  if (res.writableEnded || res.destroyed) return;
  const body = Buffer.from(text, 'utf8');
  const headers = mergeResponseHeaders(
    {
      'content-type': contentType,
      'content-length': String(body.byteLength),
      'cache-control': 'no-store',
      'x-content-type-options': 'nosniff',
    },
    extraHeaders,
  );
  res.writeHead(statusCode, headers);
  res.end(body);
}
