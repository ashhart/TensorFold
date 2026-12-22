import { createHash } from 'node:crypto';
import { bitLength, gcd } from './rsa-math.js';

export const BLIND_VOUCHER_DOMAIN = 'tensorfold-blind-voucher/v1';
export const MIN_VOUCHER_RSA_BITS = 2048;
export const MAX_VOUCHER_RSA_BITS = 4096;
export const MAX_VOUCHER_PUBLIC_EXPONENT = 65537n;
export const VOUCHER_TOKEN_BYTES = 32;
export const DEFAULT_MAX_SPENT_ENTRIES = 100_000;

const MIN_MODULUS = 1n << BigInt(MIN_VOUCHER_RSA_BITS - 1);
const MAX_MODULUS_EXCLUSIVE = 1n << BigInt(MAX_VOUCHER_RSA_BITS);
const TIER_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;

export type VoucherErrorCode =
  | 'InvalidKey' | 'InvalidBlindedInput' | 'InvalidVoucher' | 'InvalidTier' | 'InvalidEpoch'
  | 'InvalidSignature' | 'AlreadySpent' | 'StoreFull' | 'InvalidConfig' | 'SigningFault';

export class VoucherError extends Error {
  readonly code: VoucherErrorCode;
  constructor(code: VoucherErrorCode, message?: string) {
    super(message ?? `Blind voucher error: ${code}`);
    this.name = 'VoucherError';
    this.code = code;
  }
}

export class VoucherAlreadySpentError extends VoucherError {
  readonly nullifier: string;
  constructor(nullifier: string) {
    super('AlreadySpent', 'Voucher has already been spent');
    this.name = 'VoucherAlreadySpentError';
    this.nullifier = nullifier;
  }
}

export interface VoucherIssuerPublicKey { readonly n: bigint; readonly e: bigint; readonly keyBits: number; }
export interface VoucherIssuerPrivateKey extends VoucherIssuerPublicKey {
  readonly d: bigint; readonly p?: bigint; readonly q?: bigint;
  readonly dp?: bigint; readonly dq?: bigint; readonly qi?: bigint; readonly pem?: string;
}
export interface ScopedVoucherKey { readonly tierId: string; readonly epoch: number; readonly publicKey: VoucherIssuerPublicKey; }
export interface VoucherIssuerKeyPair { readonly publicKey: VoucherIssuerPublicKey; readonly privateKey: VoucherIssuerPrivateKey; }
export interface BlindingState {
  readonly token: Uint8Array; readonly tierId: string; readonly epoch: number; readonly n: bigint; readonly e: bigint;
  getBlindingFactor(): bigint;
  zeroize(): void;
}
export interface BlindedVoucherRequest { readonly blinded: bigint; readonly state: BlindingState; }
export interface UnblindedVoucher { readonly token: Uint8Array; readonly tierId: string; readonly epoch: number; readonly signature: bigint; }
export interface VerifiedVoucherResult { readonly valid: true; readonly nullifier: string; readonly tierId: string; readonly epoch: number; }

export interface SpentVoucherStoreLike {
  readonly maxEntries: number;
  readonly size: number;
  has(nullifier: string): boolean;
  record(nullifier: string, epoch: number, minEpoch?: number): boolean | void;
  pruneBeforeEpoch(minEpoch: number): number;
  pruneEpochsBefore(minEpoch: number): number;
  clear(): void;
}

export function assertValidModulusRange(n: bigint): number {
  if (typeof n !== 'bigint' || n < MIN_MODULUS || n >= MAX_MODULUS_EXCLUSIVE || (n & 1n) === 0n) {
    throw new VoucherError('InvalidKey', `RSA modulus must be an odd integer between ${MIN_VOUCHER_RSA_BITS} and ${MAX_VOUCHER_RSA_BITS} bits`);
  }
  return bitLength(n);
}

export function assertValidPublicKey(pub: VoucherIssuerPublicKey): number {
  if (!pub || typeof pub !== 'object') throw new VoucherError('InvalidKey', 'RSA public key must be an object');
  if (!Number.isSafeInteger(pub.keyBits) || pub.keyBits < MIN_VOUCHER_RSA_BITS || pub.keyBits > MAX_VOUCHER_RSA_BITS) {
    throw new VoucherError('InvalidKey', `RSA keyBits must be between ${MIN_VOUCHER_RSA_BITS} and ${MAX_VOUCHER_RSA_BITS}`);
  }
  const bits = assertValidModulusRange(pub.n);
  if (pub.keyBits !== bits) throw new VoucherError('InvalidKey', 'RSA keyBits does not match modulus bit length');
  if (typeof pub.e !== 'bigint' || pub.e < 3n || pub.e > MAX_VOUCHER_PUBLIC_EXPONENT || (pub.e & 1n) === 0n || pub.e >= pub.n) {
    throw new VoucherError('InvalidKey', `RSA public exponent must be an odd integer between 3 and ${MAX_VOUCHER_PUBLIC_EXPONENT}`);
  }
  return Math.ceil(bits / 8);
}

export function assertTierAndEpoch(tierId: string, epoch: number): void {
  if (typeof tierId !== 'string' || !TIER_ID_RE.test(tierId)) throw new VoucherError('InvalidTier', 'Invalid voucher tierId');
  if (!Number.isSafeInteger(epoch) || epoch < 0) throw new VoucherError('InvalidEpoch', 'Epoch must be a non-negative safe integer');
}

export function assertValidToken(token: Uint8Array): void {
  if (!(token instanceof Uint8Array) || token.byteLength !== VOUCHER_TOKEN_BYTES) {
    throw new VoucherError('InvalidVoucher', `Voucher token must be ${VOUCHER_TOKEN_BYTES} bytes`);
  }
  let acc = 0;
  for (let i = 0; i < token.byteLength; i++) acc |= token[i]!;
  if (acc === 0) throw new VoucherError('InvalidVoucher', 'Voucher token must not be all-zero');
}

export function assertGroupMember(value: bigint, n: bigint, code: VoucherErrorCode): void {
  if (typeof value !== 'bigint' || value <= 1n || value >= n - 1n || gcd(value, n) !== 1n) {
    throw new VoucherError(code, 'Value is not a valid element of Z_n*');
  }
}

export function voucherNullifier(token: Uint8Array): string {
  assertValidToken(token);
  return createHash('sha256').update(token).digest('hex');
}

export function assertDistinctScopedKeys(keys: readonly ScopedVoucherKey[]): void {
  if (!Array.isArray(keys)) throw new VoucherError('InvalidConfig', 'Scoped voucher keys must be an array');
  const seenModuli = new Map<bigint, string>();
  for (const entry of keys) {
    if (!entry || typeof entry !== 'object') throw new VoucherError('InvalidConfig', 'Invalid scoped voucher key entry');
    assertTierAndEpoch(entry.tierId, entry.epoch);
    assertValidPublicKey(entry.publicKey);
    const scope = `${entry.tierId}|${entry.epoch}`;
    const existingScope = seenModuli.get(entry.publicKey.n);
    if (existingScope !== undefined && existingScope !== scope) {
      throw new VoucherError('InvalidKey', `RSA modulus reused across distinct voucher scopes (${existingScope} and ${scope})`);
    }
    seenModuli.set(entry.publicKey.n, scope);
  }
}

export function assertNullifier(nullifier: string): void {
  if (typeof nullifier !== 'string' || nullifier.length === 0 || nullifier.length > 128) {
    throw new VoucherError('InvalidVoucher', 'Nullifier must be a non-empty string');
  }
}

export function assertEpochInt(value: number, label = 'Epoch'): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new VoucherError('InvalidEpoch', `${label} must be a non-negative safe integer`);
  }
}

export class SpentVoucherStore implements SpentVoucherStoreLike {
  readonly maxEntries: number;
  private readonly spent = new Map<string, number>();

  constructor(options: { readonly maxEntries?: number } = {}) {
    const maxEntries = options.maxEntries ?? DEFAULT_MAX_SPENT_ENTRIES;
    if (!Number.isSafeInteger(maxEntries) || maxEntries <= 0) {
      throw new VoucherError('InvalidConfig', 'maxEntries must be a positive safe integer');
    }
    this.maxEntries = maxEntries;
  }

  get size(): number { return this.spent.size; }

  has(nullifier: string): boolean { return this.spent.has(nullifier); }

  record(nullifier: string, epoch: number, minEpoch?: number): void {
    assertNullifier(nullifier);
    assertEpochInt(epoch);
    if (minEpoch !== undefined) assertEpochInt(minEpoch, 'minEpoch');
    if (this.spent.has(nullifier)) throw new VoucherAlreadySpentError(nullifier);
    if (this.spent.size >= this.maxEntries && minEpoch !== undefined) this.pruneBeforeEpoch(minEpoch);
    if (this.spent.size >= this.maxEntries) throw new VoucherError('StoreFull', 'SpentVoucherStore reached maxEntries limit');
    this.spent.set(nullifier, epoch);
  }

  pruneBeforeEpoch(minEpoch: number): number {
    assertEpochInt(minEpoch, 'minEpoch');
    let removed = 0;
    for (const [key, ep] of this.spent) {
      if (ep < minEpoch) { this.spent.delete(key); removed++; }
    }
    return removed;
  }

  pruneEpochsBefore(minEpoch: number): number { return this.pruneBeforeEpoch(minEpoch); }

  clear(): void { this.spent.clear(); }
}

export { SpentVoucherStore as MemorySpentVoucherStore };
