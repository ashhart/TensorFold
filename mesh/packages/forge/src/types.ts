import {
  FORBIDDEN_JSON_KEYS,
  JsonStrictError,
  isForbiddenKey,
  parseJsonStrict as coreParseJsonStrict,
  secureZero,
  zeroize,
} from '@tensorfold/core';

export { FORBIDDEN_JSON_KEYS, isForbiddenKey, secureZero, zeroize };

export type ForgeWorkloadKind =
  | 'quant_slice'
  | 'calib_stats'
  | 'disagg_train'
  | 'synthetic_batch';

export type ForgeBackendKind = 'mlx_tf' | 'cuda' | 'vulkan_tf';

export type ForgeDtype = 'f32' | 'bf16' | 'i8' | 'u8' | 'i32' | 'u32';

export const FORGE_WORKLOAD_KINDS: readonly ForgeWorkloadKind[] = [
  'quant_slice',
  'calib_stats',
  'disagg_train',
  'synthetic_batch',
] as const;

export const FORGE_BACKENDS: readonly ForgeBackendKind[] = [
  'mlx_tf',
  'cuda',
  'vulkan_tf',
] as const;

export const FORGE_DTYPES: readonly ForgeDtype[] = [
  'f32',
  'bf16',
  'i8',
  'u8',
  'i32',
  'u32',
] as const;

export const FORGE_MAX_FRAME_BYTES = 16 * 1024 * 1024;
export const FORGE_MAX_HEADER_BYTES = 256 * 1024;
export const FORGE_DEFAULT_SEGMENT_BYTES = 64 * 1024 * 1024;
export const FORGE_CHECKPOINT_HEADER_BYTES = 44;
export const FORGE_RELAY_RPC_OVERHEAD_BYTES = 128;
export const FORGE_MAX_VERIFIERS = 32;
export const FORGE_CLAIM_GRACE_PERIOD_SEC = 86_400;
// Max f32 params fitting inside 16 MiB TFCP checkpoint + 2-hop oblivious relay RPC framing.
export const FORGE_MAX_CHECKPOINT_PARAMS = Math.floor(
  (FORGE_MAX_FRAME_BYTES - FORGE_RELAY_RPC_OVERHEAD_BYTES - FORGE_CHECKPOINT_HEADER_BYTES) / 4,
);

export type ForgeErrorCode =
  | 'InvalidInput'
  | 'InvalidConfig'
  | 'PrototypePollution'
  | 'UnsupportedType'
  | 'NonFiniteNumber'
  | 'NestingTooDeep'
  | 'CircularReference'
  | 'InvalidManifest'
  | 'UnsupportedVersion'
  | 'ExpiredManifest'
  | 'InvalidSignature'
  | 'InvalidMagnetUri'
  | 'InvalidUsdcAmount'
  | 'InvalidMagic'
  | 'InvalidFrameSize'
  | 'FrameTooLarge'
  | 'InvalidMode'
  | 'InvalidHeader'
  | 'NonZeroReserved'
  | 'LengthMismatch'
  | 'ChecksumMismatch'
  | 'InvalidIndices'
  | 'TrailingGarbage'
  | 'HeaderTooLarge'
  | 'TooManyTensors'
  | 'InvalidTensorLayout'
  | 'TensorChecksumMismatch'
  | 'InvalidWitness'
  | 'InvalidMetrics'
  | 'InvalidMerkleTree'
  | 'InvalidRange'
  | 'SegmentVerificationFailed'
  | 'SegmentFetchFailed'
  | 'BlockedOrigin'
  | 'ResponseTooLarge'
  | 'InvalidOriginUrl'
  | 'Timeout'
  | 'InvalidPreemptionConfig'
  | 'ProbeError'
  | 'CapacityExceeded';

export class ForgeError extends Error {
  readonly code: ForgeErrorCode;

  constructor(code: ForgeErrorCode, message?: string, options?: ErrorOptions) {
    super(message ?? `Forge error: ${code}`, options);
    this.name = 'ForgeError';
    this.code = code;
  }
}

const WORKLOAD_SET = new Set<string>(FORGE_WORKLOAD_KINDS);
const BACKEND_SET = new Set<string>(FORGE_BACKENDS);
const DTYPE_SIZE: Record<ForgeDtype, number> = {
  f32: 4,
  bf16: 2,
  i8: 1,
  u8: 1,
  i32: 4,
  u32: 4,
};
const BIGINT_TAG_KEY = '$bigint';
const EVM_ADDR_RE = /^0x[0-9a-fA-F]{40}$/;
const ZERO_EVM_ADDR = `0x${'0'.repeat(40)}`;
const MAX_CANONICAL_DEPTH = 64;

export function isForgeWorkloadKind(value: unknown): value is ForgeWorkloadKind {
  return typeof value === 'string' && WORKLOAD_SET.has(value);
}

export function isForgeBackendKind(value: unknown): value is ForgeBackendKind {
  return typeof value === 'string' && BACKEND_SET.has(value);
}

export function isForgeDtype(value: unknown): value is ForgeDtype {
  return typeof value === 'string' && Object.hasOwn(DTYPE_SIZE, value);
}

export function forgeDtypeByteSize(dtype: ForgeDtype): number {
  if (!isForgeDtype(dtype)) throw new ForgeError('InvalidInput', `Unsupported dtype: ${String(dtype)}`);
  return DTYPE_SIZE[dtype];
}

export function isNonZeroEvmAddress(value: unknown): value is string {
  return typeof value === 'string' && EVM_ADDR_RE.test(value) && value.toLowerCase() !== ZERO_EVM_ADDR;
}

export function cancelBodyQuietly(
  target: { cancel?: () => Promise<unknown> } | null | undefined,
): void {
  if (!target || typeof target.cancel !== 'function') return;
  try {
    const pending = target.cancel();
    if (pending && typeof pending.catch === 'function') {
      pending.catch(() => {});
    }
  } catch {
    // Fire-and-forget cancellation must never throw or stall callers.
  }
}

function toNullProtoDeep(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      value[i] = toNullProtoDeep(value[i]);
    }
    return value;
  }
  const clean = Object.create(null) as Record<string, unknown>;
  const src = value as Record<string, unknown>;
  for (const k of Object.keys(src)) {
    clean[k] = toNullProtoDeep(src[k]);
  }
  return clean;
}

export function parseJsonStrict(raw: string): unknown {
  if (typeof raw !== 'string') throw new ForgeError('InvalidInput', 'Expected JSON string');
  try {
    return toNullProtoDeep(coreParseJsonStrict(raw));
  } catch (err) {
    if (err instanceof JsonStrictError) {
      if (err.code === 'PrototypePollution') throw new ForgeError('PrototypePollution', err.message, { cause: err });
      if (err.code === 'NestingTooDeep') throw new ForgeError('NestingTooDeep', err.message, { cause: err });
      throw new ForgeError('InvalidInput', err.message, { cause: err });
    }
    if (err instanceof ForgeError) throw err;
    throw new ForgeError('InvalidInput', 'Malformed JSON input');
  }
}

function serializeCanonical(value: unknown, seen: WeakSet<object>, depth: number): string {
  if (depth > MAX_CANONICAL_DEPTH) throw new ForgeError('NestingTooDeep', 'Canonical JSON depth exceeded');
  if (value === null) return 'null';
  const kind = typeof value;
  if (kind === 'boolean') return value ? 'true' : 'false';
  if (kind === 'string') return JSON.stringify(value);
  if (kind === 'number') {
    if (!Number.isFinite(value as number)) {
      throw new ForgeError('NonFiniteNumber', 'Canonical JSON rejects NaN and Infinity');
    }
    return JSON.stringify(Object.is(value, -0) ? 0 : value);
  }
  if (kind === 'bigint') {
    // Explicit tagged schema prevents type confusion between bigint and decimal string.
    return `{"${BIGINT_TAG_KEY}":${JSON.stringify((value as bigint).toString(10))}}`;
  }
  if (kind !== 'object') {
    throw new ForgeError('UnsupportedType', `Unsupported canonical JSON type: ${kind}`);
  }
  const obj = value as object;
  if (seen.has(obj)) throw new ForgeError('CircularReference', 'Circular reference in canonical JSON');
  seen.add(obj);
  try {
    if (Array.isArray(obj)) {
      const parts: string[] = [];
      for (let i = 0; i < obj.length; i++) {
        parts.push(serializeCanonical(obj[i], seen, depth + 1));
      }
      return `[${parts.join(',')}]`;
    }
    const proto = Object.getPrototypeOf(obj);
    if (proto !== Object.prototype && proto !== null) {
      throw new ForgeError('UnsupportedType', 'Canonical JSON accepts only plain objects');
    }
    const rec = obj as Record<string, unknown>;
    const keys = Object.keys(rec).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    const parts: string[] = [];
    for (const k of keys) {
      if (isForbiddenKey(k)) {
        throw new ForgeError('PrototypePollution', `Forbidden object key: ${k}`);
      }
      if (k === BIGINT_TAG_KEY) {
        throw new ForgeError('UnsupportedType', 'Reserved key $bigint is forbidden in plain objects');
      }
      const v = rec[k];
      if (v === undefined) continue;
      parts.push(`${JSON.stringify(k)}:${serializeCanonical(v, seen, depth + 1)}`);
    }
    return `{${parts.join(',')}}`;
  } finally {
    seen.delete(obj);
  }
}

export function canonicalJson(value: unknown): string {
  return serializeCanonical(value, new WeakSet<object>(), 0);
}
