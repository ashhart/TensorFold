export type NonceCacheErrorCode = 'InvalidConfig' | 'InvalidKey' | 'InvalidInput' | 'CacheFull';

export class NonceCacheError extends Error {
  readonly code: NonceCacheErrorCode;
  constructor(code: NonceCacheErrorCode, message?: string) {
    super(message ?? `Nonce cache error: ${code}`);
    this.name = 'NonceCacheError';
    this.code = code;
  }
}

export interface BoundedNonceCacheOptions {
  readonly ttlMs?: number;
  readonly maxEntries?: number;
}

export const DEFAULT_NONCE_TTL_MS = 5 * 60 * 1000;
export const DEFAULT_NONCE_MAX_ENTRIES = 10_000;

function assertValidKey(key: string): void {
  if (typeof key !== 'string' || key.length === 0) {
    throw new NonceCacheError('InvalidKey', 'Cache key must be a non-empty string');
  }
}

function assertFiniteTimestamp(value: number, label: string): void {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new NonceCacheError('InvalidInput', `${label} must be a finite number`);
  }
}

export class BoundedNonceCache {
  readonly ttlMs: number;
  readonly maxEntries: number;
  private readonly entries = new Map<string, number>();

  constructor(options: BoundedNonceCacheOptions = {}) {
    const ttlMs = options.ttlMs ?? DEFAULT_NONCE_TTL_MS;
    const maxEntries = options.maxEntries ?? DEFAULT_NONCE_MAX_ENTRIES;
    if (!Number.isSafeInteger(ttlMs) || ttlMs <= 0) {
      throw new NonceCacheError('InvalidConfig', 'ttlMs must be a positive safe integer');
    }
    if (!Number.isSafeInteger(maxEntries) || maxEntries <= 0) {
      throw new NonceCacheError('InvalidConfig', 'maxEntries must be a positive safe integer');
    }
    this.ttlMs = ttlMs;
    this.maxEntries = maxEntries;
  }

  get size(): number {
    return this.entries.size;
  }

  has(key: string, now = Date.now()): boolean {
    assertValidKey(key);
    assertFiniteTimestamp(now, 'now');
    const expiresAt = this.entries.get(key);
    if (expiresAt === undefined) return false;
    if (expiresAt <= now) {
      this.entries.delete(key);
      return false;
    }
    return true;
  }

  recordIfAbsent(key: string, now = Date.now(), customExpiresAt?: number): boolean {
    assertValidKey(key);
    assertFiniteTimestamp(now, 'now');
    if (customExpiresAt !== undefined) {
      assertFiniteTimestamp(customExpiresAt, 'customExpiresAt');
    }
    const existing = this.entries.get(key);
    if (existing !== undefined) {
      if (existing > now) return false;
      this.entries.delete(key);
    }
    if (this.entries.size >= this.maxEntries) {
      this.prune(now);
    }
    if (this.entries.size >= this.maxEntries) {
      throw new NonceCacheError('CacheFull', 'Replay cache reached maxEntries capacity');
    }
    const defaultExp = now + this.ttlMs;
    const expiresAt = customExpiresAt !== undefined ? Math.min(customExpiresAt, defaultExp) : defaultExp;
    if (expiresAt > now) {
      this.entries.set(key, expiresAt);
    }
    return true;
  }

  delete(key: string): boolean {
    assertValidKey(key);
    return this.entries.delete(key);
  }

  prune(now = Date.now()): number {
    assertFiniteTimestamp(now, 'now');
    let removed = 0;
    for (const [k, exp] of this.entries) {
      if (exp <= now) {
        this.entries.delete(k);
        removed++;
      }
    }
    return removed;
  }

  clear(): void {
    this.entries.clear();
  }
}
