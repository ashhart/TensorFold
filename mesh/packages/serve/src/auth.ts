import { createHash, timingSafeEqual } from 'node:crypto';
import type { IncomingHttpHeaders } from 'node:http';
import { zeroize as zeroizeBytes } from '@tensorfold/core';
import {
  BoundedNonceCache, HashcashError, SpentVoucherStore, VoucherAlreadySpentError,
  issueChallenge, verifySolution, verifyVoucher,
  type HashcashChallenge, type ScopedVoucherKey, type SpentVoucherStoreLike,
} from '@tensorfold/privacy';
import {
  DEFAULT_HASHCASH_RESOURCE, DEFAULT_HASHCASH_TTL_MS, hasConfiguredAuth,
  validateBearerKey, validateHashcashSecret, type ServeAuthConfig,
} from './config.js';
import { resolveScopedVoucherKeys } from './config-auth.js';
import {
  decodePowHeader, decodeVoucherHeader, encodePowHeader, encodeVoucherHeader, singleHeader,
} from './auth-codecs.js';

export { decodePowHeader, decodeVoucherHeader, encodePowHeader, encodeVoucherHeader };

export type AuthMethod = 'bearer' | 'blind_voucher' | 'hashcash' | 'none';
export interface AuthenticateOptions { readonly commit?: boolean; }
export type AuthResult =
  | { readonly ok: true; readonly method: AuthMethod; readonly tierId?: string; readonly epoch?: number; readonly commitSpend?: () => boolean }
  | { readonly ok: false; readonly statusCode: 401 | 403; readonly code: string; readonly message: string };
export interface ServeAuthenticatorOptions {
  readonly now?: () => number;
  readonly spentVoucherStore?: SpentVoucherStoreLike;
}

export class ServeAuthenticator {
  private readonly authRequired: boolean;
  private readonly bearerKeyHashes: readonly Buffer[];
  private readonly hashcashSecret?: Uint8Array;
  private readonly hashcashDifficulty?: number;
  private readonly hashcashTtlMs: number;
  private readonly hashcashResource: string;
  private readonly powReplayCache?: BoundedNonceCache;
  private readonly voucherScopedKeys?: ReadonlyMap<string, ScopedVoucherKey>;
  private readonly voucherMinActiveEpoch?: number;
  private readonly spentVouchers?: SpentVoucherStoreLike;
  private readonly now: () => number;
  private zeroized = false;

  constructor(config: ServeAuthConfig, options: ServeAuthenticatorOptions = {}) {
    this.now = options.now ?? Date.now;
    this.authRequired = hasConfiguredAuth(config);
    this.bearerKeyHashes = (config.bearerKeys ?? []).map((key, idx) => {
      const valid = validateBearerKey(key, `auth.bearerKeys[${idx}]`);
      return createHash('sha256').update(valid, 'utf8').digest();
    });
    if (config.hashcash) {
      const validSecret = validateHashcashSecret(config.hashcash.secret, 'auth.hashcash.secret');
      this.hashcashSecret =
        typeof validSecret === 'string'
          ? new Uint8Array(Buffer.from(validSecret, 'utf8'))
          : new Uint8Array(validSecret);
      this.hashcashDifficulty = config.hashcash.difficultyBits;
      this.hashcashTtlMs = config.hashcash.ttlMs ?? DEFAULT_HASHCASH_TTL_MS;
      this.hashcashResource = config.hashcash.resource ?? DEFAULT_HASHCASH_RESOURCE;
      this.powReplayCache = new BoundedNonceCache({
        maxEntries: config.hashcash.maxReplayEntries,
        ttlMs: this.hashcashTtlMs,
      });
    } else {
      this.hashcashTtlMs = DEFAULT_HASHCASH_TTL_MS;
      this.hashcashResource = DEFAULT_HASHCASH_RESOURCE;
    }
    if (config.blindVouchers) {
      const scopedKeys = resolveScopedVoucherKeys(config.blindVouchers);
      this.voucherScopedKeys = new Map(scopedKeys.map((k) => [`${k.tierId}|${k.epoch}`, k]));
      this.voucherMinActiveEpoch = Math.min(...scopedKeys.map((k) => k.epoch));
      this.spentVouchers =
        options.spentVoucherStore ?? new SpentVoucherStore({ maxEntries: config.blindVouchers.maxSpentEntries });
    }
  }

  get isZeroized(): boolean { return this.zeroized; }
  get hashcashEnabled(): boolean { return !this.zeroized && this.hashcashSecret !== undefined && this.hashcashDifficulty !== undefined; }
  get spentVoucherCount(): number { return this.spentVouchers?.size ?? 0; }

  issuePowChallenge(resource?: string): HashcashChallenge | null {
    if (this.zeroized || !this.hashcashSecret || this.hashcashDifficulty === undefined) return null;
    return issueChallenge({
      resource: resource ?? this.hashcashResource,
      difficultyBits: this.hashcashDifficulty,
      ttlMs: this.hashcashTtlMs,
      secret: this.hashcashSecret,
      now: this.now(),
    });
  }

  private verifyBearer(headerValue: string): boolean {
    if (this.bearerKeyHashes.length === 0) return false;
    const match = /^Bearer\s+([^\s]+)$/i.exec(headerValue);
    if (!match || !match[1]) return false;
    const candidateHash = createHash('sha256').update(match[1], 'utf8').digest();
    let ok = 0;
    for (const expected of this.bearerKeyHashes) {
      if (timingSafeEqual(candidateHash, expected)) ok |= 1;
    }
    return ok === 1;
  }

  private authenticateVoucher(raw: string, commit: boolean): AuthResult {
    if (!this.voucherScopedKeys || !this.spentVouchers || this.voucherMinActiveEpoch === undefined) {
      return { ok: false, statusCode: 401, code: 'voucher_not_enabled', message: 'Blind voucher authentication is not enabled' };
    }
    try {
      const voucher = decodeVoucherHeader(raw);
      const scoped = this.voucherScopedKeys.get(`${voucher.tierId}|${voucher.epoch}`);
      if (!scoped) {
        return { ok: false, statusCode: 401, code: 'voucher_scope_rejected', message: 'No issuer key registered for voucher tier and epoch' };
      }
      const minEpoch = this.voucherMinActiveEpoch;
      const verified = verifyVoucher({
        voucher,
        issuerPub: scoped.publicKey,
        ...(commit ? { spentStore: this.spentVouchers } : {}),
        expectedTierId: scoped.tierId,
        minEpoch,
        maxEpoch: scoped.epoch,
      });
      if (commit) return { ok: true, method: 'blind_voucher', tierId: verified.tierId, epoch: verified.epoch };
      if (this.spentVouchers.has(verified.nullifier)) throw new VoucherAlreadySpentError(verified.nullifier);
      const spentStore = this.spentVouchers;
      let committed = false;
      return {
        ok: true,
        method: 'blind_voucher',
        tierId: verified.tierId,
        epoch: verified.epoch,
        commitSpend: (): boolean => {
          if (committed || this.zeroized) return false;
          committed = true;
          try {
            const recorded = spentStore.record(verified.nullifier, verified.epoch, minEpoch);
            if (recorded === false) return false;
            return true;
          } catch {
            return false;
          }
        },
      };
    } catch (err) {
      if (err instanceof VoucherAlreadySpentError) {
        return { ok: false, statusCode: 401, code: 'voucher_already_spent', message: 'Blind voucher already spent' };
      }
      return { ok: false, statusCode: 401, code: 'invalid_voucher', message: 'Invalid blind voucher' };
    }
  }

  private verifyPowHeader(raw: string, commit: boolean): AuthResult {
    if (!this.hashcashSecret || this.hashcashDifficulty === undefined || !this.powReplayCache) {
      return { ok: false, statusCode: 401, code: 'pow_not_enabled', message: 'Hashcash PoW authentication is not enabled' };
    }
    try {
      const { challenge, counter } = decodePowHeader(raw);
      const now = this.now();
      const spentCache = commit
        ? this.powReplayCache
        : new BoundedNonceCache({ ttlMs: this.powReplayCache.ttlMs, maxEntries: 1 });
      verifySolution({
        challenge,
        counter,
        secret: this.hashcashSecret,
        spentCache,
        now,
        expectedResource: this.hashcashResource,
        minDifficultyBits: this.hashcashDifficulty,
      });
      if (commit) return { ok: true, method: 'hashcash' };
      if (this.powReplayCache.has(challenge.nonce, now)) {
        throw new HashcashError('ReplayDetected', 'Hashcash challenge has already been used');
      }
      const replayCache = this.powReplayCache;
      let committed = false;
      return {
        ok: true,
        method: 'hashcash',
        commitSpend: (): boolean => {
          if (committed || this.zeroized) return false;
          committed = true;
          const commitNow = this.now();
          if (challenge.expiresAt <= commitNow) return false;
          try { return replayCache.recordIfAbsent(challenge.nonce, commitNow, challenge.expiresAt); } catch { return false; }
        },
      };
    } catch (err) {
      if (err instanceof HashcashError && err.code === 'ReplayDetected') {
        return { ok: false, statusCode: 401, code: 'pow_replay_detected', message: 'Hashcash PoW solution already used' };
      }
      return { ok: false, statusCode: 401, code: 'invalid_pow', message: 'Invalid Hashcash PoW solution' };
    }
  }

  authenticate(headers: IncomingHttpHeaders, options: AuthenticateOptions = {}): AuthResult {
    if (this.zeroized) {
      return { ok: false, statusCode: 401, code: 'authenticator_stopped', message: 'Authenticator has been stopped' };
    }
    if (!this.authRequired) return { ok: true, method: 'none' };
    const commit = options.commit ?? true;
    const authHeader = singleHeader(headers, 'authorization');
    const voucherHeader = singleHeader(headers, 'x-tensorfold-voucher');
    const powHeader = singleHeader(headers, 'x-tensorfold-pow');
    if (authHeader !== undefined && this.bearerKeyHashes.length > 0) {
      if (this.verifyBearer(authHeader)) return { ok: true, method: 'bearer' };
      if (voucherHeader === undefined && powHeader === undefined) {
        return { ok: false, statusCode: 401, code: 'invalid_bearer_token', message: 'Invalid bearer token' };
      }
    }
    if (voucherHeader !== undefined) return this.authenticateVoucher(voucherHeader, commit);
    if (powHeader !== undefined) return this.verifyPowHeader(powHeader, commit);
    return { ok: false, statusCode: 401, code: 'authentication_required', message: 'Valid zero-IP authentication credential required' };
  }

  zeroize(): void {
    this.zeroized = true;
    if (this.hashcashSecret) zeroizeBytes(this.hashcashSecret);
    for (const h of this.bearerKeyHashes) zeroizeBytes(h);
  }
}
