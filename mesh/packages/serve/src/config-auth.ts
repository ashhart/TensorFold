import {
  MAX_CHALLENGE_TTL_MS,
  MAX_DIFFICULTY_BITS,
  MIN_DIFFICULTY_BITS,
  MIN_VOUCHER_RSA_BITS,
  assertDistinctScopedKeys,
  type ScopedVoucherKey,
  type VoucherIssuerPublicKey,
} from '@tensorfold/privacy';
import {
  DEFAULT_HASHCASH_RESOURCE,
  DEFAULT_HASHCASH_TTL_MS,
  ServeConfigError,
  validateBearerKey,
  validateHashcashSecret,
  type ServeAuthConfig,
  type ServeBlindVoucherAuthConfig,
  type ServeHashcashAuthConfig,
} from './config-schema.js';

const TIER_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;

export function asConfigObject(val: unknown, field: string): Record<string, unknown> {
  if (val === null || typeof val !== 'object' || Array.isArray(val)) {
    throw new ServeConfigError('InvalidConfig', `${field} must be an object`, field);
  }
  return val as Record<string, unknown>;
}

export function ownProp(obj: Record<string, unknown>, key: string): unknown {
  return Object.hasOwn(obj, key) ? obj[key] : undefined;
}

export function intInRange(val: unknown, min: number, max: number, field: string, fallback?: number): number {
  if (val === undefined && fallback !== undefined) return fallback;
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < min || val > max) {
    throw new ServeConfigError('InvalidConfig', `${field} must be an integer in [${min}, ${max}]`, field);
  }
  return val;
}

function authIntInRange(val: unknown, min: number, max: number, field: string, fallback?: number): number {
  if (val === undefined && fallback !== undefined) return fallback;
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < min || val > max) {
    throw new ServeConfigError('InvalidAuth', `${field} must be an integer in [${min}, ${max}]`, field);
  }
  return val;
}

export function parseBoolField(val: unknown, field: string, fallback: boolean): boolean {
  if (val === undefined) return fallback;
  if (typeof val !== 'boolean') throw new ServeConfigError('InvalidConfig', `${field} must be a boolean`, field);
  return val;
}

function parseBigIntField(val: unknown, field: string): bigint {
  if (typeof val === 'bigint') return val;
  if (typeof val === 'string' && val.length > 0) {
    try {
      return BigInt(val);
    } catch {
      throw new ServeConfigError('InvalidAuth', `${field} must be a valid integer string`, field);
    }
  }
  throw new ServeConfigError('InvalidAuth', `${field} must be a bigint or integer string`, field);
}

function parseIssuerPublicKey(raw: unknown, fieldPrefix: string): VoucherIssuerPublicKey {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ServeConfigError('InvalidAuth', `${fieldPrefix} must be an object`, fieldPrefix);
  }
  const obj = raw as Record<string, unknown>;
  const n = parseBigIntField(ownProp(obj, 'n'), `${fieldPrefix}.n`);
  const e = parseBigIntField(ownProp(obj, 'e'), `${fieldPrefix}.e`);
  const bits = n > 0n ? n.toString(2).length : 0;
  if (bits < MIN_VOUCHER_RSA_BITS || (n & 1n) === 0n) {
    throw new ServeConfigError('InvalidAuth', `${fieldPrefix}.n must be odd and >= ${MIN_VOUCHER_RSA_BITS} bits`, `${fieldPrefix}.n`);
  }
  if (e < 3n || (e & 1n) === 0n || e >= n) {
    throw new ServeConfigError('InvalidAuth', `${fieldPrefix}.e must be odd and in [3, n)`, `${fieldPrefix}.e`);
  }
  const keyBits = authIntInRange(ownProp(obj, 'keyBits'), MIN_VOUCHER_RSA_BITS, 16384, `${fieldPrefix}.keyBits`, bits);
  return Object.freeze({ n, e, keyBits });
}

function parseTierId(val: unknown, field: string): string {
  if (typeof val !== 'string' || !TIER_ID_RE.test(val)) {
    throw new ServeConfigError('InvalidAuth', `Invalid tierId in ${field}`, field);
  }
  return val;
}

export function resolveScopedVoucherKeys(raw: unknown): readonly ScopedVoucherKey[] {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ServeConfigError('InvalidAuth', 'auth.blindVouchers must be an object', 'auth.blindVouchers');
  }
  const bv = raw as Record<string, unknown>;
  const rawScoped = ownProp(bv, 'scopedKeys');
  const rawPub = ownProp(bv, 'issuerPublicKey');
  const rawTier = ownProp(bv, 'tierId');
  const rawEpoch = ownProp(bv, 'epoch');
  const rawTiers = ownProp(bv, 'acceptedTiers');
  const rawEpochs = ownProp(bv, 'acceptedEpochs');
  const entries: ScopedVoucherKey[] = [];

  if (rawScoped !== undefined) {
    if (rawPub !== undefined || rawTier !== undefined || rawEpoch !== undefined || rawTiers !== undefined || rawEpochs !== undefined) {
      throw new ServeConfigError('InvalidAuth', 'Specify either scopedKeys or single-scope issuerPublicKey, not both', 'auth.blindVouchers');
    }
    if (!Array.isArray(rawScoped) || rawScoped.length === 0) {
      throw new ServeConfigError('InvalidAuth', 'auth.blindVouchers.scopedKeys must be a non-empty array', 'auth.blindVouchers.scopedKeys');
    }
    const seenScopes = new Set<string>();
    for (let i = 0; i < rawScoped.length; i++) {
      const f = `auth.blindVouchers.scopedKeys[${i}]`;
      const item = rawScoped[i];
      if (item === null || typeof item !== 'object' || Array.isArray(item)) {
        throw new ServeConfigError('InvalidAuth', `${f} must be an object`, f);
      }
      const rec = item as Record<string, unknown>;
      const tierId = parseTierId(ownProp(rec, 'tierId'), `${f}.tierId`);
      const epoch = authIntInRange(ownProp(rec, 'epoch'), 0, Number.MAX_SAFE_INTEGER, `${f}.epoch`);
      const publicKey = parseIssuerPublicKey(ownProp(rec, 'publicKey'), `${f}.publicKey`);
      const scopeKey = `${tierId}|${epoch}`;
      if (seenScopes.has(scopeKey)) {
        throw new ServeConfigError('InvalidAuth', `Duplicate scoped voucher key for (${tierId}, ${epoch})`, f);
      }
      seenScopes.add(scopeKey);
      entries.push(Object.freeze({ tierId, epoch, publicKey }));
    }
  } else {
    if (rawPub === undefined) {
      throw new ServeConfigError('InvalidAuth', 'auth.blindVouchers requires scopedKeys or issuerPublicKey', 'auth.blindVouchers');
    }
    const publicKey = parseIssuerPublicKey(rawPub, 'auth.blindVouchers.issuerPublicKey');
    if (rawTier !== undefined && rawTiers !== undefined) {
      throw new ServeConfigError('InvalidAuth', 'Specify either tierId or acceptedTiers, not both', 'auth.blindVouchers');
    }
    if (rawEpoch !== undefined && rawEpochs !== undefined) {
      throw new ServeConfigError('InvalidAuth', 'Specify either epoch or acceptedEpochs, not both', 'auth.blindVouchers');
    }
    let tierId: string;
    if (rawTier !== undefined) {
      tierId = parseTierId(rawTier, 'auth.blindVouchers.tierId');
    } else if (Array.isArray(rawTiers) && rawTiers.length === 1) {
      tierId = parseTierId(rawTiers[0], 'auth.blindVouchers.acceptedTiers[0]');
    } else {
      throw new ServeConfigError(
        'InvalidAuth',
        'Single issuerPublicKey requires exactly 1 tier (use scopedKeys with distinct RSA keypairs for multiple tiers)',
        'auth.blindVouchers.acceptedTiers',
      );
    }
    let epoch: number;
    if (rawEpoch !== undefined) {
      epoch = authIntInRange(rawEpoch, 0, Number.MAX_SAFE_INTEGER, 'auth.blindVouchers.epoch');
    } else if (Array.isArray(rawEpochs) && rawEpochs.length === 1) {
      epoch = authIntInRange(rawEpochs[0], 0, Number.MAX_SAFE_INTEGER, 'auth.blindVouchers.acceptedEpochs[0]');
    } else {
      throw new ServeConfigError(
        'InvalidAuth',
        'Single issuerPublicKey requires exactly 1 epoch (use scopedKeys with distinct RSA keypairs for multiple epochs)',
        'auth.blindVouchers.acceptedEpochs',
      );
    }
    entries.push(Object.freeze({ tierId, epoch, publicKey }));
  }

  try {
    assertDistinctScopedKeys(entries);
  } catch (err) {
    throw new ServeConfigError(
      'InvalidAuth',
      err instanceof Error ? err.message : 'Scoped voucher keys must use distinct RSA keypairs per (tierId, epoch)',
      'auth.blindVouchers.scopedKeys',
    );
  }
  return Object.freeze(entries);
}

export function parseServeAuthConfig(raw: unknown): ServeAuthConfig {
  if (raw === undefined) return Object.freeze({});
  const obj = asConfigObject(raw, 'auth');
  let bearerKeys: string[] | undefined;
  const rawKeys = ownProp(obj, 'bearerKeys');
  if (rawKeys !== undefined) {
    if (!Array.isArray(rawKeys)) throw new ServeConfigError('InvalidAuth', 'auth.bearerKeys must be an array', 'auth.bearerKeys');
    bearerKeys = rawKeys.map((k, i) => validateBearerKey(k, `auth.bearerKeys[${i}]`));
  }
  let hashcash: ServeHashcashAuthConfig | undefined;
  const rawHc = ownProp(obj, 'hashcash');
  if (rawHc !== undefined) {
    const hc = asConfigObject(rawHc, 'auth.hashcash');
    const sec = validateHashcashSecret(ownProp(hc, 'secret'), 'auth.hashcash.secret');
    const difficultyBits = authIntInRange(ownProp(hc, 'difficultyBits'), MIN_DIFFICULTY_BITS, MAX_DIFFICULTY_BITS, 'auth.hashcash.difficultyBits');
    const ttlMs = authIntInRange(ownProp(hc, 'ttlMs'), 1000, MAX_CHALLENGE_TTL_MS, 'auth.hashcash.ttlMs', DEFAULT_HASHCASH_TTL_MS);
    const resRaw = ownProp(hc, 'resource');
    if (resRaw !== undefined && typeof resRaw !== 'string') {
      throw new ServeConfigError('InvalidAuth', 'auth.hashcash.resource must be a string', 'auth.hashcash.resource');
    }
    const resource = resRaw === undefined ? DEFAULT_HASHCASH_RESOURCE : resRaw;
    if (resource.length === 0 || resource.length > 128 || /[\x00-\x1f\x7f|]/.test(resource)) {
      throw new ServeConfigError('InvalidAuth', 'Invalid auth.hashcash.resource', 'auth.hashcash.resource');
    }
    const maxReplayEntries = ownProp(hc, 'maxReplayEntries') !== undefined
      ? authIntInRange(ownProp(hc, 'maxReplayEntries'), 1, 1_000_000, 'auth.hashcash.maxReplayEntries')
      : undefined;
    hashcash = Object.freeze({ secret: sec, difficultyBits, ttlMs, resource, maxReplayEntries });
  }
  let blindVouchers: ServeBlindVoucherAuthConfig | undefined;
  const rawBv = ownProp(obj, 'blindVouchers');
  if (rawBv !== undefined) {
    const bv = asConfigObject(rawBv, 'auth.blindVouchers');
    const scopedKeys = resolveScopedVoucherKeys(bv);
    const maxSpentEntries = ownProp(bv, 'maxSpentEntries') !== undefined
      ? authIntInRange(ownProp(bv, 'maxSpentEntries'), 1, 1_000_000, 'auth.blindVouchers.maxSpentEntries')
      : undefined;
    blindVouchers = Object.freeze({ scopedKeys, maxSpentEntries });
  }
  return Object.freeze({
    bearerKeys,
    hashcash,
    blindVouchers,
    allowUnauthenticated: parseBoolField(ownProp(obj, 'allowUnauthenticated'), 'auth.allowUnauthenticated', false),
  });
}
