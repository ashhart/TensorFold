import { isTensorFoldBackend, normalizeHost } from '@tensorfold/core';
import {
  evaluateComputeWindows,
  validateSwarmManifest,
  type ComputeWindowMode,
  type ComputeWindowRule,
  type SwarmManifest,
} from '@tensorfold/swarm';
import {
  asConfigObject,
  intInRange,
  ownProp,
  parseBoolField,
  parseServeAuthConfig,
} from './config-auth.js';
import {
  DEFAULT_DRAIN_TIMEOUT_MS,
  DEFAULT_MAX_REQUEST_BYTES,
  DEFAULT_MAX_RESPONSE_BYTES,
  DEFAULT_PROBE_INTERVAL_MS,
  DEFAULT_REQUEST_TIMEOUT_MS,
  DEFAULT_SERVE_HOST,
  DEFAULT_SERVE_PORT,
  MAX_ALLOWED_REQUEST_BYTES,
  MAX_ALLOWED_RESPONSE_BYTES,
  ServeConfigError,
  assertNoPrototypePollution,
  hasConfiguredAuth,
  isLoopbackHost,
  isPlaceholderSecret,
  isUnixSocketOnly,
  parseJsonStrict,
  type ServeBackendTarget,
  type ServeConfig,
} from './config-schema.js';

export * from './config-schema.js';

const BACKEND_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,191}$/;
const CTRL_RE = /[\x00-\x1f\x7f]/;

function parseWindows(raw: unknown, field: string): readonly ComputeWindowRule[] | undefined {
  if (raw === undefined) return undefined;
  if (!Array.isArray(raw)) throw new ServeConfigError('InvalidComputeWindow', `${field} must be an array`, field);
  try {
    evaluateComputeWindows(raw as ComputeWindowRule[], new Date(0));
  } catch (err) {
    throw new ServeConfigError('InvalidComputeWindow', err instanceof Error ? err.message : 'Invalid compute window', field);
  }
  return Object.freeze(raw.map((r) => Object.freeze({ ...(r as ComputeWindowRule), days: Object.freeze([...(r as ComputeWindowRule).days]) })));
}

function parseBackend(raw: unknown, index: number, seenIds: Set<string>): ServeBackendTarget {
  const f = `backends[${index}]`;
  const obj = asConfigObject(raw, f);
  const id = ownProp(obj, 'id');
  if (typeof id !== 'string' || !BACKEND_ID_RE.test(id) || seenIds.has(id)) {
    throw new ServeConfigError('InvalidBackend', `${f}.id must be a unique valid identifier`, `${f}.id`);
  }
  seenIds.add(id);
  const kind = ownProp(obj, 'kind');
  if (kind !== 'unix' && kind !== 'http' && kind !== 'swarm') {
    throw new ServeConfigError('InvalidBackend', `${f}.kind must be unix, http, or swarm`, `${f}.kind`);
  }
  const socketPath = ownProp(obj, 'socketPath');
  const baseUrl = ownProp(obj, 'baseUrl');
  if (kind === 'unix') {
    if (typeof socketPath !== 'string' || socketPath.length === 0 || socketPath.includes('\0') || socketPath.includes('..') || CTRL_RE.test(socketPath)) {
      throw new ServeConfigError('InvalidBackend', `${f}.socketPath must be a valid path`, `${f}.socketPath`);
    }
    if (baseUrl !== undefined) throw new ServeConfigError('InvalidBackend', `${f} unix target must not set baseUrl`, `${f}.baseUrl`);
  } else if (kind === 'http') {
    if (typeof baseUrl !== 'string' || baseUrl.length === 0) throw new ServeConfigError('InvalidBackend', `${f}.baseUrl is required`, `${f}.baseUrl`);
    let parsed: URL;
    try { parsed = new URL(baseUrl); } catch { throw new ServeConfigError('InvalidBackend', `${f}.baseUrl is malformed`, `${f}.baseUrl`); }
    if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.username || parsed.password) {
      throw new ServeConfigError('InvalidBackend', `${f}.baseUrl must be http(s) without credentials`, `${f}.baseUrl`);
    }
    if (socketPath !== undefined) throw new ServeConfigError('InvalidBackend', `${f} http target must not set socketPath`, `${f}.socketPath`);
  } else if (socketPath !== undefined || baseUrl !== undefined) {
    throw new ServeConfigError('InvalidBackend', `${f} swarm target must not set socketPath or baseUrl`, f);
  }
  const rawModels = ownProp(obj, 'models');
  if (!Array.isArray(rawModels) || rawModels.length === 0) {
    throw new ServeConfigError('InvalidBackend', `${f}.models must be a non-empty array`, `${f}.models`);
  }
  const models = Array.from(new Set(rawModels.map((m, mi) => {
    if (typeof m !== 'string' || !MODEL_ID_RE.test(m) || m.includes('..')) {
      throw new ServeConfigError('InvalidBackend', `${f}.models[${mi}] is invalid`, `${f}.models[${mi}]`);
    }
    return m;
  })));
  const hint = ownProp(obj, 'backendHint');
  if (hint !== undefined && !isTensorFoldBackend(hint)) {
    throw new ServeConfigError('InvalidBackend', `${f}.backendHint is invalid`, `${f}.backendHint`);
  }
  const maxInflight = ownProp(obj, 'maxInflight') !== undefined ? intInRange(ownProp(obj, 'maxInflight'), 1, 10_000, `${f}.maxInflight`) : undefined;
  const rawManifest = ownProp(obj, 'swarmManifest');
  let swarmManifest: SwarmManifest | undefined;
  if (rawManifest !== undefined) {
    try { validateSwarmManifest(rawManifest as SwarmManifest); } catch (err) {
      throw new ServeConfigError('InvalidBackend', err instanceof Error ? err.message : 'Invalid swarmManifest', `${f}.swarmManifest`);
    }
    swarmManifest = rawManifest as SwarmManifest;
  }
  const rawApiKey = ownProp(obj, 'apiKey');
  if (
    rawApiKey !== undefined &&
    (typeof rawApiKey !== 'string' || rawApiKey.trim().length === 0 || CTRL_RE.test(rawApiKey) || isPlaceholderSecret(rawApiKey))
  ) {
    throw new ServeConfigError('InvalidBackend', `${f}.apiKey must be a non-empty safe non-placeholder string`, `${f}.apiKey`);
  }
  return Object.freeze({
    id,
    kind,
    socketPath: kind === 'unix' ? (socketPath as string) : undefined,
    baseUrl: kind === 'http' ? (baseUrl as string) : undefined,
    allowPrivateAddresses: parseBoolField(ownProp(obj, 'allowPrivateAddresses'), `${f}.allowPrivateAddresses`, false),
    apiKey: rawApiKey as string | undefined,
    models: Object.freeze(models),
    backendHint: hint,
    maxInflight,
    computeWindows: parseWindows(ownProp(obj, 'computeWindows'), `${f}.computeWindows`),
    requireConfidential: parseBoolField(ownProp(obj, 'requireConfidential'), `${f}.requireConfidential`, kind !== 'swarm'),
    requireWitness: parseBoolField(ownProp(obj, 'requireWitness'), `${f}.requireWitness`, kind !== 'swarm'),
    swarmManifest,
  });
}

export function parseServeConfig(raw: unknown): ServeConfig {
  const input = typeof raw === 'string' ? parseJsonStrict(raw, 'serve config') : raw;
  assertNoPrototypePollution(input);
  const obj = asConfigObject(input, 'config');
  const unixRaw = ownProp(obj, 'unixSocketPath');
  let unixSocketPath: string | undefined;
  if (unixRaw !== undefined) {
    if (typeof unixRaw !== 'string' || unixRaw.length === 0 || unixRaw.includes('\0') || unixRaw.includes('..') || CTRL_RE.test(unixRaw)) {
      throw new ServeConfigError('InvalidBind', 'unixSocketPath must be a valid socket path', 'unixSocketPath');
    }
    unixSocketPath = unixRaw;
  }
  const hostRaw = ownProp(obj, 'host');
  if (hostRaw !== undefined && typeof hostRaw !== 'string') {
    throw new ServeConfigError('InvalidBind', 'host must be a string', 'host');
  }
  const host = hostRaw === undefined ? (unixSocketPath && ownProp(obj, 'port') === undefined ? '' : DEFAULT_SERVE_HOST) : hostRaw.trim();
  if (host.length > 0 && (/[\s\x00-\x1f\x7f/]/.test(host) || host.length > 253)) {
    throw new ServeConfigError('InvalidBind', 'Invalid bind host', 'host');
  }
  if (host.length === 0 && !unixSocketPath) throw new ServeConfigError('InvalidBind', 'Specify host/port or unixSocketPath', 'host');
  const port = host.length === 0 ? 0 : intInRange(ownProp(obj, 'port'), 0, 65535, 'port', DEFAULT_SERVE_PORT);
  const auth = parseServeAuthConfig(ownProp(obj, 'auth'));
  const rawBackends = ownProp(obj, 'backends');
  if (!Array.isArray(rawBackends) || rawBackends.length === 0) {
    throw new ServeConfigError('InvalidBackend', 'backends must be a non-empty array', 'backends');
  }
  const seenIds = new Set<string>();
  const backends = Object.freeze(rawBackends.map((b, i) => parseBackend(b, i, seenIds)));
  const defaultComputeMode = ownProp(obj, 'defaultComputeMode') as ComputeWindowMode | undefined;
  if (defaultComputeMode !== undefined && defaultComputeMode !== 'full' && defaultComputeMode !== 'eco' && defaultComputeMode !== 'paused') {
    throw new ServeConfigError('InvalidComputeWindow', 'Invalid defaultComputeMode', 'defaultComputeMode');
  }
  const rawAllowedHosts = ownProp(obj, 'allowedHosts');
  let allowedHosts: readonly string[] | undefined;
  if (rawAllowedHosts !== undefined) {
    if (!Array.isArray(rawAllowedHosts)) {
      throw new ServeConfigError('InvalidBind', 'allowedHosts must be an array of hostnames', 'allowedHosts');
    }
    allowedHosts = Object.freeze(rawAllowedHosts.map((h, i) => {
      if (typeof h !== 'string') {
        throw new ServeConfigError('InvalidBind', `allowedHosts[${i}] must be a string`, `allowedHosts[${i}]`);
      }
      const norm = normalizeHost(h);
      if (norm.length === 0 || /[\s\x00-\x1f\x7f/@\\?#%]/.test(norm) || norm.length > 253) {
        throw new ServeConfigError('InvalidBind', `allowedHosts[${i}] is invalid`, `allowedHosts[${i}]`);
      }
      return norm;
    }));
  }
  const config: ServeConfig = Object.freeze({
    host,
    port,
    unixSocketPath,
    allowedHosts,
    maxRequestBytes: intInRange(ownProp(obj, 'maxRequestBytes'), 1024, MAX_ALLOWED_REQUEST_BYTES, 'maxRequestBytes', DEFAULT_MAX_REQUEST_BYTES),
    maxResponseBytes: intInRange(ownProp(obj, 'maxResponseBytes'), 1024, MAX_ALLOWED_RESPONSE_BYTES, 'maxResponseBytes', DEFAULT_MAX_RESPONSE_BYTES),
    requestTimeoutMs: intInRange(ownProp(obj, 'requestTimeoutMs'), 100, 3_600_000, 'requestTimeoutMs', DEFAULT_REQUEST_TIMEOUT_MS),
    drainTimeoutMs: intInRange(ownProp(obj, 'drainTimeoutMs'), 0, 300_000, 'drainTimeoutMs', DEFAULT_DRAIN_TIMEOUT_MS),
    probeIntervalMs: intInRange(ownProp(obj, 'probeIntervalMs'), 250, 600_000, 'probeIntervalMs', DEFAULT_PROBE_INTERVAL_MS),
    auth,
    backends,
    computeWindows: parseWindows(ownProp(obj, 'computeWindows'), 'computeWindows'),
    defaultComputeMode,
    e2ePassThrough: parseBoolField(ownProp(obj, 'e2ePassThrough'), 'e2ePassThrough', true),
    zeroLog: parseBoolField(ownProp(obj, 'zeroLog'), 'zeroLog', true),
    preflightAcknowledged: parseBoolField(ownProp(obj, 'preflightAcknowledged'), 'preflightAcknowledged', false),
  });
  const isLocalOnly = isUnixSocketOnly(config) || (config.host.length > 0 && isLoopbackHost(config.host));
  if (!hasConfiguredAuth(config.auth) && !config.auth.allowUnauthenticated && !isLocalOnly) {
    throw new ServeConfigError(
      'AuthRequiredForPublicBind',
      'Refusing non-loopback bind without bearerKeys, hashcash, or blindVouchers (fail-closed)',
      'auth',
    );
  }
  return config;
}
