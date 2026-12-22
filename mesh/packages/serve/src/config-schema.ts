import {
  JsonStrictError,
  isForbiddenKey,
  isLoopbackHost,
  parseJsonStrict as coreParseJsonStrict,
  type TensorFoldBackend,
} from '@tensorfold/core';
import type { ScopedVoucherKey, VoucherIssuerPublicKey } from '@tensorfold/privacy';
import type { ComputeWindowMode, ComputeWindowRule, SwarmManifest } from '@tensorfold/swarm';

export { isLoopbackHost };

export type ServeBackendKind = 'unix' | 'http' | 'swarm';

export interface ServeBackendTarget {
  readonly id: string;
  readonly kind: ServeBackendKind;
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowPrivateAddresses?: boolean;
  readonly apiKey?: string;
  readonly models: readonly string[];
  readonly backendHint?: TensorFoldBackend;
  readonly maxInflight?: number;
  readonly computeWindows?: readonly ComputeWindowRule[];
  readonly requireConfidential?: boolean;
  readonly requireWitness?: boolean;
  readonly swarmManifest?: SwarmManifest;
}

export interface ServeHashcashAuthConfig {
  readonly secret: string | Uint8Array;
  readonly difficultyBits: number;
  readonly ttlMs?: number;
  readonly resource?: string;
  readonly maxReplayEntries?: number;
}

export interface ServeBlindVoucherAuthConfig {
  readonly scopedKeys?: readonly ScopedVoucherKey[];
  readonly issuerPublicKey?: VoucherIssuerPublicKey;
  readonly tierId?: string;
  readonly epoch?: number;
  readonly acceptedTiers?: readonly string[];
  readonly acceptedEpochs?: readonly number[];
  readonly maxSpentEntries?: number;
}

export interface ServeAuthConfig {
  readonly bearerKeys?: readonly string[];
  readonly hashcash?: ServeHashcashAuthConfig;
  readonly blindVouchers?: ServeBlindVoucherAuthConfig;
  readonly allowUnauthenticated?: boolean;
}

export interface ServeConfig {
  readonly host: string;
  readonly port: number;
  readonly unixSocketPath?: string;
  readonly allowedHosts?: readonly string[];
  readonly maxRequestBytes: number;
  readonly maxResponseBytes: number;
  readonly requestTimeoutMs: number;
  readonly drainTimeoutMs: number;
  readonly probeIntervalMs: number;
  readonly auth: ServeAuthConfig;
  readonly backends: readonly ServeBackendTarget[];
  readonly computeWindows?: readonly ComputeWindowRule[];
  readonly defaultComputeMode?: ComputeWindowMode;
  readonly e2ePassThrough: boolean;
  readonly zeroLog: boolean;
  readonly preflightAcknowledged: boolean;
}

export type ServeConfigErrorCode =
  | 'InvalidConfig'
  | 'PrototypePollution'
  | 'InvalidBind'
  | 'AuthRequiredForPublicBind'
  | 'InvalidAuth'
  | 'InvalidBackend'
  | 'InvalidComputeWindow';

export class ServeConfigError extends Error {
  readonly code: ServeConfigErrorCode;
  readonly field?: string;
  constructor(code: ServeConfigErrorCode, message: string, field?: string) {
    super(message);
    this.name = 'ServeConfigError';
    this.code = code;
    this.field = field;
  }
}

export const DEFAULT_SERVE_HOST = '127.0.0.1';
export const DEFAULT_SERVE_PORT = 8080;
export const DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024;
export const MAX_ALLOWED_REQUEST_BYTES = 64 * 1024 * 1024;
export const DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024;
export const MAX_ALLOWED_RESPONSE_BYTES = 256 * 1024 * 1024;
export const DEFAULT_REQUEST_TIMEOUT_MS = 60_000;
export const DEFAULT_DRAIN_TIMEOUT_MS = 30_000;
export const DEFAULT_PROBE_INTERVAL_MS = 15_000;
export const DEFAULT_HASHCASH_TTL_MS = 60_000;
export const DEFAULT_HASHCASH_RESOURCE = 'tensorfold-serve';

const PLACEHOLDER_SECRET_RE =
  /^(?:change[-_]?me|replace[-_]?me|your[-_]?(?:api[-_]?key|secret|token)|placeholder)/i;
const SECRET_CTRL_RE = /[\x00-\x1f\x7f]/;

export function isPlaceholderSecret(value: string): boolean {
  const trimmed = value.trim();
  return trimmed.length === 0 || PLACEHOLDER_SECRET_RE.test(trimmed);
}

export function validateBearerKey(k: unknown, field: string): string {
  if (typeof k !== 'string' || k.trim().length === 0 || SECRET_CTRL_RE.test(k)) {
    throw new ServeConfigError('InvalidAuth', `${field} must be a non-empty safe string`, field);
  }
  if (isPlaceholderSecret(k)) {
    throw new ServeConfigError('InvalidAuth', `${field} must not be a placeholder secret`, field);
  }
  return k;
}

export function validateHashcashSecret(sec: unknown, field: string): string | Uint8Array {
  if (typeof sec === 'string') {
    if (sec.trim().length === 0 || SECRET_CTRL_RE.test(sec) || isPlaceholderSecret(sec)) {
      throw new ServeConfigError('InvalidAuth', `${field} must not be whitespace or a placeholder secret`, field);
    }
    if (Buffer.byteLength(sec, 'utf8') < 16) {
      throw new ServeConfigError('InvalidAuth', `${field} must be >= 16 bytes`, field);
    }
    return sec;
  }
  if (sec instanceof Uint8Array) {
    if (sec.byteLength < 16 || sec.every((b) => b === 0)) {
      throw new ServeConfigError('InvalidAuth', `${field} must be >= 16 non-zero bytes`, field);
    }
    if (isPlaceholderSecret(Buffer.from(sec.buffer, sec.byteOffset, sec.byteLength).toString('utf8'))) {
      throw new ServeConfigError('InvalidAuth', `${field} must not be whitespace or a placeholder secret`, field);
    }
    return sec;
  }
  throw new ServeConfigError('InvalidAuth', `${field} must be >= 16 bytes`, field);
}

export function isUnixSocketOnly(config: Pick<ServeConfig, 'host' | 'unixSocketPath'>): boolean {
  return typeof config.unixSocketPath === 'string' && config.unixSocketPath.length > 0 && config.host === '';
}

export function hasConfiguredAuth(auth: ServeAuthConfig): boolean {
  const hasBearer = Array.isArray(auth.bearerKeys) && auth.bearerKeys.length > 0;
  return hasBearer || auth.hashcash !== undefined || auth.blindVouchers !== undefined;
}

export function assertNoPrototypePollution(value: unknown, path = '$', depth = 0): void {
  if (depth > 32) {
    throw new ServeConfigError('InvalidConfig', 'Configuration nesting exceeds maximum depth', path);
  }
  if (value === null || typeof value !== 'object') return;
  if (value instanceof Uint8Array) return;
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      assertNoPrototypePollution(value[i], `${path}[${i}]`, depth + 1);
    }
    return;
  }
  for (const key of Object.getOwnPropertyNames(value)) {
    if (isForbiddenKey(key)) {
      throw new ServeConfigError('PrototypePollution', `Forbidden key "${key}" rejected`, `${path}.${key}`);
    }
    assertNoPrototypePollution((value as Record<string, unknown>)[key], `${path}.${key}`, depth + 1);
  }
}

export function parseJsonStrict(raw: string, label = 'JSON'): unknown {
  try {
    return coreParseJsonStrict(raw, 64);
  } catch (err) {
    if (err instanceof JsonStrictError && err.code === 'PrototypePollution') {
      throw new ServeConfigError('PrototypePollution', `Forbidden key in ${label}`);
    }
    throw new ServeConfigError('InvalidConfig', `Malformed ${label}`);
  }
}
