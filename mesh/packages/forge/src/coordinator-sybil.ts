import { sanitizeErrorMessage } from '@tensorfold/core';
import {
  BoundedNonceCache,
  SpentVoucherStore,
  assertDistinctScopedKeys,
  issueChallenge,
  verifySolution,
  verifyVoucher,
  type HashcashChallenge,
  type ScopedVoucherKey,
  type SpentVoucherStoreLike,
} from '@tensorfold/privacy';
import {
  ForgeCoordinatorError,
  assertValidTimestamp,
  type ForgeClaimRequest,
  type ForgeSybilConfig,
} from './coordinator-types.js';
import { ForgeError, secureZero } from './types.js';

const POW_RESOURCE_FORBIDDEN_RE = /[\x00-\x1f\x7f|]/;
const DEFAULT_POW_BITS = 12;
const DEFAULT_POW_TTL_MS = 120_000;
const MAX_POW_TTL_MS = 24 * 60 * 60 * 1000;
const DEFAULT_POW_RESOURCE = 'antseed-forge:claim';

function assertEpochOption(value: number | undefined, field: string): number | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new ForgeCoordinatorError('InvalidConfig', `${field} must be a non-negative safe integer`);
  }
  return value;
}

function resolveScopedVoucherMap(cfg: ForgeSybilConfig): {
  readonly scopedKeys: ReadonlyMap<string, ScopedVoucherKey>;
  readonly minActiveEpoch: number;
} | undefined {
  const hasScoped = cfg.voucherScopedKeys !== undefined;
  const hasLegacy = cfg.voucherIssuerPubKey !== undefined;
  if (!hasScoped && !hasLegacy) return undefined;
  if (hasScoped && hasLegacy) {
    throw new ForgeCoordinatorError(
      'InvalidConfig',
      'Specify either voucherScopedKeys or single-scope voucherIssuerPubKey, not both',
    );
  }

  const currentEpoch = assertEpochOption(cfg.voucherCurrentEpoch, 'voucherCurrentEpoch');
  const minEpoch = assertEpochOption(cfg.voucherMinEpoch, 'voucherMinEpoch');
  const maxEpoch = assertEpochOption(cfg.voucherMaxEpoch, 'voucherMaxEpoch');
  if (minEpoch !== undefined && maxEpoch !== undefined && minEpoch > maxEpoch) {
    throw new ForgeCoordinatorError('InvalidConfig', 'voucherMinEpoch cannot exceed voucherMaxEpoch');
  }

  let rawEntries: readonly ScopedVoucherKey[];
  if (hasScoped) {
    if (!Array.isArray(cfg.voucherScopedKeys) || cfg.voucherScopedKeys.length === 0) {
      throw new ForgeCoordinatorError('InvalidConfig', 'voucherScopedKeys must be a non-empty array');
    }
    rawEntries = cfg.voucherScopedKeys;
  } else {
    if (typeof cfg.voucherExpectedTierId !== 'string' || cfg.voucherExpectedTierId.length === 0) {
      throw new ForgeCoordinatorError(
        'InvalidConfig',
        'Single voucherIssuerPubKey requires an explicit voucherExpectedTierId; use voucherScopedKeys for multiple tiers',
      );
    }
    let pinnedEpoch: number;
    if (currentEpoch !== undefined) {
      if ((minEpoch !== undefined && minEpoch !== currentEpoch) || (maxEpoch !== undefined && maxEpoch !== currentEpoch)) {
        throw new ForgeCoordinatorError(
          'InvalidConfig',
          'Single voucherIssuerPubKey cannot span multiple epochs; use voucherScopedKeys with distinct RSA keys per (tierId, epoch)',
        );
      }
      pinnedEpoch = currentEpoch;
    } else if (minEpoch !== undefined && maxEpoch !== undefined && minEpoch === maxEpoch) {
      pinnedEpoch = minEpoch;
    } else {
      throw new ForgeCoordinatorError(
        'InvalidConfig',
        'Single voucherIssuerPubKey requires a single pinned epoch (voucherCurrentEpoch or voucherMinEpoch === voucherMaxEpoch); use voucherScopedKeys for multiple epochs',
      );
    }
    rawEntries = [{ tierId: cfg.voucherExpectedTierId, epoch: pinnedEpoch, publicKey: cfg.voucherIssuerPubKey! }];
  }

  try {
    assertDistinctScopedKeys(rawEntries);
  } catch (err) {
    throw new ForgeCoordinatorError(
      'InvalidConfig',
      err instanceof Error ? err.message : 'Scoped voucher keys must use distinct RSA keypairs per (tierId, epoch)',
    );
  }

  const scopedKeys = new Map<string, ScopedVoucherKey>();
  let minConfiguredEpoch = Number.MAX_SAFE_INTEGER;
  for (const entry of rawEntries) {
    const scopeKey = `${entry.tierId}|${entry.epoch}`;
    if (scopedKeys.has(scopeKey)) {
      throw new ForgeCoordinatorError('InvalidConfig', `Duplicate scoped voucher key for (${entry.tierId}, ${entry.epoch})`);
    }
    scopedKeys.set(
      scopeKey,
      Object.freeze({
        tierId: entry.tierId,
        epoch: entry.epoch,
        publicKey: Object.freeze({ n: entry.publicKey.n, e: entry.publicKey.e, keyBits: entry.publicKey.keyBits }),
      }),
    );
    if (entry.epoch < minConfiguredEpoch) minConfiguredEpoch = entry.epoch;
  }

  let minActiveEpoch = minConfiguredEpoch === Number.MAX_SAFE_INTEGER ? 0 : minConfiguredEpoch;
  if (minEpoch !== undefined && minEpoch > minActiveEpoch) minActiveEpoch = minEpoch;
  if (currentEpoch !== undefined && currentEpoch > minActiveEpoch) minActiveEpoch = currentEpoch;
  return { scopedKeys, minActiveEpoch };
}

export class ForgeSybilGuard {
  private readonly powSecret?: Uint8Array;
  private readonly powDifficultyBits: number;
  private readonly powTtlMs: number;
  private readonly powResource: string;
  private readonly powSpentCache?: BoundedNonceCache;
  private readonly voucherScopedKeys?: ReadonlyMap<string, ScopedVoucherKey>;
  private readonly voucherMinActiveEpoch: number = 0;
  private readonly spentVoucherStore?: SpentVoucherStoreLike;
  private readonly voucherExpectedTierId?: string;
  private readonly voucherCurrentEpoch?: number;
  private readonly voucherMinEpoch?: number;
  private readonly voucherMaxEpoch?: number;
  private destroyed = false;

  constructor(cfg: ForgeSybilConfig) {
    const bits = cfg.powDifficultyBits ?? DEFAULT_POW_BITS;
    const ttlMs = cfg.powTtlMs ?? DEFAULT_POW_TTL_MS;
    const resource = cfg.powResource ?? DEFAULT_POW_RESOURCE;
    if (!Number.isSafeInteger(bits) || bits < 1 || bits > 32) {
      throw new ForgeError('InvalidInput', 'powDifficultyBits must be an integer in [1, 32]');
    }
    if (!Number.isSafeInteger(ttlMs) || ttlMs < 1 || ttlMs > MAX_POW_TTL_MS) {
      throw new ForgeError('InvalidInput', 'powTtlMs must be a positive integer <= 24h');
    }
    if (typeof resource !== 'string' || resource.length === 0 || resource.length > 128 || POW_RESOURCE_FORBIDDEN_RE.test(resource)) {
      throw new ForgeError('InvalidInput', 'Invalid powResource');
    }
    if (cfg.powSecret !== undefined) {
      if (!(cfg.powSecret instanceof Uint8Array) || cfg.powSecret.byteLength < 16) {
        throw new ForgeError('InvalidInput', 'powSecret must be a Uint8Array of at least 16 bytes');
      }
      if (cfg.powSecret.every((b) => b === 0)) {
        throw new ForgeCoordinatorError('InvalidConfig', 'powSecret must not be all-zero bytes');
      }
      if (cfg.powSpentCache && cfg.powSpentCache.ttlMs < ttlMs) {
        throw new ForgeError('InvalidInput', 'powSpentCache.ttlMs must be >= powTtlMs');
      }
      this.powSecret = new Uint8Array(cfg.powSecret);
      this.powSpentCache = cfg.powSpentCache ?? new BoundedNonceCache({ ttlMs: Math.max(ttlMs * 2, 300_000) });
    }
    this.powDifficultyBits = bits;
    this.powTtlMs = ttlMs;
    this.powResource = resource;

    const resolvedVouchers = resolveScopedVoucherMap(cfg);
    if (resolvedVouchers) {
      this.voucherScopedKeys = resolvedVouchers.scopedKeys;
      this.voucherMinActiveEpoch = resolvedVouchers.minActiveEpoch;
      this.spentVoucherStore = cfg.spentVoucherStore ?? new SpentVoucherStore();
    }
    this.voucherExpectedTierId = cfg.voucherExpectedTierId;
    this.voucherCurrentEpoch = cfg.voucherCurrentEpoch;
    this.voucherMinEpoch = cfg.voucherMinEpoch;
    this.voucherMaxEpoch = cfg.voucherMaxEpoch;
  }

  get powEnabled(): boolean { return this.powSecret !== undefined && !this.destroyed; }
  get voucherEnabled(): boolean { return this.voucherScopedKeys !== undefined && !this.destroyed; }
  get required(): boolean { return this.powEnabled || this.voucherEnabled; }

  destroy(): void {
    this.destroyed = true;
    if (this.powSecret) secureZero(this.powSecret);
    this.powSpentCache?.clear();
  }

  issuePowChallenge(nowMs: number): HashcashChallenge {
    assertValidTimestamp(nowMs, 'nowMs');
    if (this.destroyed || !this.powSecret) throw new ForgeCoordinatorError('PowNotEnabled', 'Hashcash PoW is not enabled');
    return issueChallenge({
      resource: this.powResource,
      difficultyBits: this.powDifficultyBits,
      ttlMs: this.powTtlMs,
      secret: this.powSecret,
      now: nowMs,
    });
  }

  verifyClaimCredential(req: ForgeClaimRequest, nowMs: number): void {
    assertValidTimestamp(nowMs, 'nowMs');
    if (this.destroyed) throw new ForgeCoordinatorError('SybilCheckFailed', 'Sybil guard has been destroyed');
    if (!this.required) return;
    if (req.voucher && this.voucherScopedKeys && this.spentVoucherStore) {
      try {
        const { tierId, epoch } = req.voucher;
        if (typeof tierId !== 'string' || !Number.isSafeInteger(epoch) || epoch < 0) {
          throw new ForgeCoordinatorError('SybilCheckFailed', 'Invalid voucher tier or epoch');
        }
        if (this.voucherExpectedTierId !== undefined && tierId !== this.voucherExpectedTierId) {
          throw new ForgeCoordinatorError('SybilCheckFailed', 'Voucher tierId mismatch');
        }
        if (this.voucherCurrentEpoch !== undefined && epoch !== this.voucherCurrentEpoch) {
          throw new ForgeCoordinatorError('SybilCheckFailed', 'Voucher epoch mismatch');
        }
        if (this.voucherMinEpoch !== undefined && epoch < this.voucherMinEpoch) {
          throw new ForgeCoordinatorError('SybilCheckFailed', 'Voucher epoch expired');
        }
        if (this.voucherMaxEpoch !== undefined && epoch > this.voucherMaxEpoch) {
          throw new ForgeCoordinatorError('SybilCheckFailed', 'Voucher epoch is in the future');
        }
        const scoped = this.voucherScopedKeys.get(`${tierId}|${epoch}`);
        if (!scoped || scoped.tierId !== tierId || scoped.epoch !== epoch) {
          throw new ForgeCoordinatorError('SybilCheckFailed', 'No issuer key registered for voucher tier and epoch');
        }
        verifyVoucher({
          voucher: req.voucher,
          issuerPub: scoped.publicKey,
          spentStore: this.spentVoucherStore,
          expectedTierId: scoped.tierId,
          minEpoch: this.voucherMinActiveEpoch,
          maxEpoch: scoped.epoch,
        });
        return;
      } catch (err) {
        if (err instanceof ForgeCoordinatorError) throw err;
        throw new ForgeCoordinatorError('SybilCheckFailed', sanitizeErrorMessage(err));
      }
    }
    if (req.pow && this.powSecret && this.powSpentCache) {
      try {
        verifySolution({
          challenge: req.pow.challenge,
          counter: req.pow.counter,
          secret: this.powSecret,
          spentCache: this.powSpentCache,
          now: nowMs,
          expectedResource: this.powResource,
          minDifficultyBits: this.powDifficultyBits,
        });
        return;
      } catch (err) {
        throw new ForgeCoordinatorError('SybilCheckFailed', sanitizeErrorMessage(err));
      }
    }
    throw new ForgeCoordinatorError('SybilCheckFailed', 'Missing required Hashcash PoW or blind voucher credential');
  }
}
