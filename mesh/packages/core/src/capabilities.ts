export type TensorFoldBackend = 'mlx_tf' | 'cuda' | 'vulkan_tf' | 'cpu';

export const TENSORFOLD_BACKENDS: readonly TensorFoldBackend[] = ['mlx_tf', 'cuda', 'vulkan_tf', 'cpu'] as const;

const BACKEND_SET = new Set<string>(TENSORFOLD_BACKENDS);

export interface TensorFoldCapabilities {
  readonly backend: TensorFoldBackend;
  readonly max_parallel: number;
  readonly context_tokens: number;
  readonly thinking_supported: boolean;
  readonly session_kv_cache: boolean;
  readonly confidential: boolean;
  readonly execution_witness: boolean;
  readonly e2e_v4: boolean;
  readonly e2e_v4_key_exchange: boolean;
  readonly tf_act_v1: boolean;
  readonly tf_act_v1_codec: boolean;
  readonly free_mem_mib: number;
  readonly device: string;
  readonly version: string;
}

export class CapabilitiesError extends Error {
  readonly field?: string;
  constructor(message: string, field?: string) {
    super(message);
    this.name = 'CapabilitiesError';
    this.field = field;
  }
}

export function isTensorFoldBackend(value: unknown): value is TensorFoldBackend {
  return typeof value === 'string' && BACKEND_SET.has(value);
}

export function normalizeBackend(raw: string): TensorFoldBackend {
  const lower = raw.toLowerCase();
  if (lower.includes('metal') || lower.includes('mlx')) return 'mlx_tf';
  if (lower.includes('cuda')) return 'cuda';
  if (lower.includes('vulkan')) return 'vulkan_tf';
  if (lower === 'cpu' || lower.length === 0) return 'cpu';
  throw new CapabilitiesError(`Unsupported TensorFold backend: ${raw}`, 'backend');
}

function own(obj: Record<string, unknown>, key: string): unknown {
  if (!Object.hasOwn(obj, key)) {
    throw new CapabilitiesError(`Missing required capabilities field: ${key}`, key);
  }
  return obj[key];
}

function requireBool(obj: Record<string, unknown>, key: string): boolean {
  const val = own(obj, key);
  if (typeof val !== 'boolean') {
    throw new CapabilitiesError(`Expected boolean for ${key}`, key);
  }
  return val;
}

function requireU32(obj: Record<string, unknown>, key: string, min = 0): number {
  const val = own(obj, key);
  if (typeof val !== 'number' || !Number.isInteger(val) || val < min || val > 0xffffffff) {
    throw new CapabilitiesError(`Expected integer in [${min}, 4294967295] for ${key}`, key);
  }
  return val;
}

function requireSafeNonNegInt(obj: Record<string, unknown>, key: string): number {
  const val = own(obj, key);
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < 0) {
    throw new CapabilitiesError(`Expected non-negative safe integer for ${key}`, key);
  }
  return val;
}

function requireSafeString(obj: Record<string, unknown>, key: string, maxLen = 256): string {
  const val = own(obj, key);
  if (typeof val !== 'string' || val.length > maxLen || /[\x00-\x1f\x7f]/.test(val)) {
    throw new CapabilitiesError(`Expected safe string (<= ${maxLen} chars) for ${key}`, key);
  }
  return val;
}

function parseJsonPrototypeSafe(raw: string): unknown {
  return JSON.parse(raw, (key, value: unknown) => {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') return undefined;
    return value;
  });
}

export function parseCapabilities(raw: unknown): TensorFoldCapabilities {
  let candidate: unknown = raw;
  if (typeof candidate === 'string') {
    try {
      candidate = parseJsonPrototypeSafe(candidate);
    } catch {
      throw new CapabilitiesError('Invalid JSON in capabilities payload');
    }
  }
  if (candidate === null || typeof candidate !== 'object' || Array.isArray(candidate)) {
    throw new CapabilitiesError('Capabilities payload must be a JSON object');
  }
  const obj = candidate as Record<string, unknown>;
  const rawBackend = own(obj, 'backend');
  if (!isTensorFoldBackend(rawBackend)) {
    throw new CapabilitiesError('Invalid TensorFold backend', 'backend');
  }
  return Object.freeze({
    backend: rawBackend,
    max_parallel: requireU32(obj, 'max_parallel', 1),
    context_tokens: requireU32(obj, 'context_tokens', 0),
    thinking_supported: requireBool(obj, 'thinking_supported'),
    session_kv_cache: requireBool(obj, 'session_kv_cache'),
    confidential: requireBool(obj, 'confidential'),
    execution_witness: requireBool(obj, 'execution_witness'),
    e2e_v4: requireBool(obj, 'e2e_v4'),
    e2e_v4_key_exchange: requireBool(obj, 'e2e_v4_key_exchange'),
    tf_act_v1: requireBool(obj, 'tf_act_v1'),
    tf_act_v1_codec: requireBool(obj, 'tf_act_v1_codec'),
    free_mem_mib: requireSafeNonNegInt(obj, 'free_mem_mib'),
    device: requireSafeString(obj, 'device'),
    version: requireSafeString(obj, 'version'),
  });
}
