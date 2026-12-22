import {
  constants, createHash, createPrivateKey, generateKeyPairSync,
  privateEncrypt, randomFillSync, timingSafeEqual, type KeyObject,
} from 'node:crypto';
import { encodeU64LE, zeroize } from '@tensorfold/core';
import {
  bigIntToFixedBytes, bitLength, bytesToBigInt, gcd,
  mgf1Sha256, modInverse, modPow, randomCoprimeBelow,
} from './rsa-math.js';
import {
  BLIND_VOUCHER_DOMAIN, MAX_VOUCHER_PUBLIC_EXPONENT, MAX_VOUCHER_RSA_BITS, MIN_VOUCHER_RSA_BITS,
  MemorySpentVoucherStore, SpentVoucherStore, VOUCHER_TOKEN_BYTES, VoucherAlreadySpentError,
  VoucherError, assertDistinctScopedKeys, assertEpochInt, assertGroupMember, assertTierAndEpoch,
  assertValidModulusRange, assertValidPublicKey, assertValidToken, voucherNullifier,
  type BlindedVoucherRequest, type BlindingState, type ScopedVoucherKey,
  type SpentVoucherStoreLike, type UnblindedVoucher, type VerifiedVoucherResult,
  type VoucherErrorCode, type VoucherIssuerKeyPair, type VoucherIssuerPrivateKey,
  type VoucherIssuerPublicKey,
} from './voucher-store.js';

export { gcd, modInverse, modPow } from './rsa-math.js';
export {
  BLIND_VOUCHER_DOMAIN, MAX_VOUCHER_PUBLIC_EXPONENT, MAX_VOUCHER_RSA_BITS, MIN_VOUCHER_RSA_BITS,
  MemorySpentVoucherStore, SpentVoucherStore, VOUCHER_TOKEN_BYTES, VoucherAlreadySpentError,
  VoucherError, assertDistinctScopedKeys, voucherNullifier,
  type BlindedVoucherRequest, type BlindingState, type ScopedVoucherKey,
  type SpentVoucherStoreLike, type UnblindedVoucher, type VerifiedVoucherResult,
  type VoucherErrorCode, type VoucherIssuerKeyPair, type VoucherIssuerPrivateKey,
  type VoucherIssuerPublicKey,
};

const TEXT_ENCODER = new TextEncoder();

export interface VerifyVoucherParams {
  readonly voucher: UnblindedVoucher;
  readonly issuerPub: VoucherIssuerPublicKey;
  readonly spentStore?: SpentVoucherStoreLike;
  readonly expectedTierId?: string;
  readonly currentEpoch?: number;
  readonly minEpoch?: number;
  readonly maxEpoch?: number;
}

function jwkPartToBigInt(value: string | undefined, name: string): bigint {
  if (typeof value !== 'string' || value.length === 0) throw new VoucherError('InvalidKey', `Missing RSA JWK parameter: ${name}`);
  const buf = Buffer.from(value, 'base64url');
  try { return bytesToBigInt(buf); } finally { zeroize(buf); }
}

function bigIntToBase64Url(value: bigint): string {
  if (value <= 0n) throw new VoucherError('InvalidKey', 'RSA JWK parameter must be positive');
  let hex = value.toString(16);
  if (hex.length % 2 === 1) hex = `0${hex}`;
  const buf = Buffer.from(hex, 'hex');
  try { return buf.toString('base64url'); } finally { zeroize(buf); }
}

function buildIssuerPrivateKeyObject(issuerPriv: VoucherIssuerPrivateKey): KeyObject {
  try {
    if (typeof issuerPriv.pem === 'string' && issuerPriv.pem.length > 0) return createPrivateKey(issuerPriv.pem);
    if (issuerPriv.p && issuerPriv.q && issuerPriv.dp && issuerPriv.dq && issuerPriv.qi) {
      return createPrivateKey({
        key: {
          kty: 'RSA', n: bigIntToBase64Url(issuerPriv.n), e: bigIntToBase64Url(issuerPriv.e),
          d: bigIntToBase64Url(issuerPriv.d), p: bigIntToBase64Url(issuerPriv.p), q: bigIntToBase64Url(issuerPriv.q),
          dp: bigIntToBase64Url(issuerPriv.dp), dq: bigIntToBase64Url(issuerPriv.dq), qi: bigIntToBase64Url(issuerPriv.qi),
        },
        format: 'jwk',
      });
    }
  } catch (err) {
    if (err instanceof VoucherError) throw err;
    throw new VoucherError('InvalidKey', 'Invalid RSA private key material for native signing');
  }
  throw new VoucherError('InvalidKey', 'RSA private key requires PEM or full CRT components (p, q, dp, dq, qi)');
}

export function generateVoucherIssuerKeys(modulusLength = 2048): VoucherIssuerKeyPair {
  if (!Number.isSafeInteger(modulusLength) || modulusLength < MIN_VOUCHER_RSA_BITS || modulusLength > MAX_VOUCHER_RSA_BITS) {
    throw new VoucherError('InvalidKey', `modulusLength must be between ${MIN_VOUCHER_RSA_BITS} and ${MAX_VOUCHER_RSA_BITS}`);
  }
  const { privateKey } = generateKeyPairSync('rsa', { modulusLength, publicExponent: 65537 });
  const jwk = privateKey.export({ format: 'jwk' }) as Record<string, string | undefined>;
  const pem = privateKey.export({ format: 'pem', type: 'pkcs8' }) as string;
  const n = jwkPartToBigInt(jwk.n, 'n');
  const e = jwkPartToBigInt(jwk.e, 'e');
  const d = jwkPartToBigInt(jwk.d, 'd');
  const p = jwk.p ? jwkPartToBigInt(jwk.p, 'p') : undefined;
  const q = jwk.q ? jwkPartToBigInt(jwk.q, 'q') : undefined;
  const dp = jwk.dp ? jwkPartToBigInt(jwk.dp, 'dp') : undefined;
  const dq = jwk.dq ? jwkPartToBigInt(jwk.dq, 'dq') : undefined;
  const qi = jwk.qi ? jwkPartToBigInt(jwk.qi, 'qi') : undefined;
  const keyBits = bitLength(n);
  return { publicKey: { n, e, keyBits }, privateKey: { n, e, d, p, q, dp, dq, qi, keyBits, pem } };
}

export function hashVoucherToGroup(n: bigint, tierId: string, epoch: number, token: Uint8Array): bigint {
  const bits = assertValidModulusRange(n);
  assertTierAndEpoch(tierId, epoch);
  assertValidToken(token);
  const byteLen = Math.ceil(bits / 8);
  const domainBuf = TEXT_ENCODER.encode(BLIND_VOUCHER_DOMAIN);
  const tierBuf = TEXT_ENCODER.encode(tierId);
  for (let attempt = 0; attempt < 64; attempt++) {
    const h = createHash('sha256');
    h.update(encodeU64LE(domainBuf.byteLength)).update(domainBuf);
    h.update(encodeU64LE(tierBuf.byteLength)).update(tierBuf);
    h.update(encodeU64LE(epoch));
    h.update(encodeU64LE(token.byteLength)).update(token);
    h.update(encodeU64LE(attempt));
    const digest = h.digest();
    let expanded: Uint8Array | undefined;
    try {
      expanded = mgf1Sha256(digest, byteLen);
      const m = bytesToBigInt(expanded) % n;
      if (m > 1n && m < n - 1n && gcd(m, n) === 1n) return m;
    } finally {
      zeroize(digest);
      if (expanded) zeroize(expanded);
    }
  }
  throw new VoucherError('InvalidVoucher', 'Failed to map voucher hash into Z_n*');
}

export function createBlindedVoucherRequest(
  issuerPub: VoucherIssuerPublicKey, tierId: string, epoch: number, token?: Uint8Array,
): BlindedVoucherRequest {
  assertValidPublicKey(issuerPub);
  assertTierAndEpoch(tierId, epoch);
  const rawToken = token ? new Uint8Array(token) : randomFillSync(new Uint8Array(VOUCHER_TOKEN_BYTES));
  try {
    assertValidToken(rawToken);
    const m = hashVoucherToGroup(issuerPub.n, tierId, epoch, rawToken);
    let r = randomCoprimeBelow(issuerPub.n);
    const blinded = (m * modPow(r, issuerPub.e, issuerPub.n)) % issuerPub.n;
    assertGroupMember(blinded, issuerPub.n, 'InvalidBlindedInput');
    let wiped = false;
    const state: BlindingState = {
      token: rawToken, tierId, epoch, n: issuerPub.n, e: issuerPub.e,
      getBlindingFactor() {
        if (wiped) throw new VoucherError('InvalidVoucher', 'Blinding state has been zeroized');
        return r;
      },
      zeroize() { wiped = true; r = 0n; zeroize(rawToken); },
    };
    return { blinded, state };
  } catch (err) {
    zeroize(rawToken);
    throw err;
  }
}

export function signBlindedVoucher(issuerPriv: VoucherIssuerPrivateKey, blinded: bigint): bigint {
  const byteLen = assertValidPublicKey(issuerPriv);
  if (typeof issuerPriv.d !== 'bigint' || issuerPriv.d <= 1n || issuerPriv.d >= issuerPriv.n) {
    throw new VoucherError('InvalidKey', 'Invalid RSA private exponent');
  }
  assertGroupMember(blinded, issuerPriv.n, 'InvalidBlindedInput');
  const privKeyObj = buildIssuerPrivateKeyObject(issuerPriv);
  let blindSig: bigint;
  let blindedBuf: Uint8Array | undefined;
  let signed: Buffer | undefined;
  try {
    blindedBuf = bigIntToFixedBytes(blinded, byteLen);
    signed = privateEncrypt(
      { key: privKeyObj, padding: constants.RSA_NO_PADDING },
      Buffer.from(blindedBuf.buffer, blindedBuf.byteOffset, blindedBuf.byteLength),
    );
    blindSig = bytesToBigInt(signed);
  } catch {
    throw new VoucherError('SigningFault', 'Native RSA blind signing failed');
  } finally {
    if (blindedBuf) zeroize(blindedBuf);
    if (signed) zeroize(signed);
  }
  if (modPow(blindSig, issuerPriv.e, issuerPriv.n) !== blinded) {
    throw new VoucherError('SigningFault', 'Blind signature failed self-verification');
  }
  return blindSig;
}

function assertRecoveredMatches(recovered: bigint, expected: bigint, byteLen: number, message: string): void {
  const recBytes = bigIntToFixedBytes(recovered, byteLen);
  const expBytes = bigIntToFixedBytes(expected, byteLen);
  try {
    if (!timingSafeEqual(recBytes, expBytes)) throw new VoucherError('InvalidSignature', message);
  } finally {
    zeroize(recBytes);
    zeroize(expBytes);
  }
}

export function unblindVoucherSignature(state: BlindingState, blindSig: bigint): UnblindedVoucher {
  const byteLen = Math.ceil(assertValidModulusRange(state.n) / 8);
  assertGroupMember(blindSig, state.n, 'InvalidSignature');
  const r = state.getBlindingFactor();
  assertGroupMember(r, state.n, 'InvalidVoucher');
  const signature = (blindSig * modInverse(r, state.n)) % state.n;
  const m = hashVoucherToGroup(state.n, state.tierId, state.epoch, state.token);
  assertRecoveredMatches(modPow(signature, state.e, state.n), m, byteLen, 'Unblinded voucher signature failed verification');
  return { token: new Uint8Array(state.token), tierId: state.tierId, epoch: state.epoch, signature };
}

export function verifyVoucher(params: VerifyVoucherParams): VerifiedVoucherResult {
  const byteLen = assertValidPublicKey(params.issuerPub);
  const { voucher } = params;
  assertTierAndEpoch(voucher.tierId, voucher.epoch);
  assertValidToken(voucher.token);
  if (params.currentEpoch !== undefined) assertEpochInt(params.currentEpoch, 'currentEpoch');
  if (params.minEpoch !== undefined) assertEpochInt(params.minEpoch, 'minEpoch');
  if (params.maxEpoch !== undefined) assertEpochInt(params.maxEpoch, 'maxEpoch');
  if (params.minEpoch !== undefined && params.maxEpoch !== undefined && params.minEpoch > params.maxEpoch) {
    throw new VoucherError('InvalidConfig', 'minEpoch must not exceed maxEpoch');
  }
  if (params.expectedTierId !== undefined && voucher.tierId !== params.expectedTierId) throw new VoucherError('InvalidTier', 'Voucher tierId mismatch');
  if (params.currentEpoch !== undefined && voucher.epoch !== params.currentEpoch) throw new VoucherError('InvalidEpoch', 'Voucher epoch mismatch');
  if (params.minEpoch !== undefined && voucher.epoch < params.minEpoch) throw new VoucherError('InvalidEpoch', 'Voucher epoch expired');
  if (params.maxEpoch !== undefined && voucher.epoch > params.maxEpoch) throw new VoucherError('InvalidEpoch', 'Voucher epoch is in the future');
  assertGroupMember(voucher.signature, params.issuerPub.n, 'InvalidSignature');
  const m = hashVoucherToGroup(params.issuerPub.n, voucher.tierId, voucher.epoch, voucher.token);
  assertRecoveredMatches(modPow(voucher.signature, params.issuerPub.e, params.issuerPub.n), m, byteLen, 'RSA blind voucher signature mismatch');
  const nullifier = voucherNullifier(voucher.token);
  if (params.spentStore?.record(nullifier, voucher.epoch, params.currentEpoch ?? params.minEpoch) === false) {
    throw new VoucherAlreadySpentError(nullifier);
  }
  return { valid: true, nullifier, tierId: voucher.tierId, epoch: voucher.epoch };
}
