import { createHash, timingSafeEqual } from 'node:crypto';
import { isLowerHex } from '@tensorfold/core';
import { ForgeError, isForbiddenKey } from './types.js';

export type ForgePrivacyTier =
  | 'public_open'
  | 'zero_log_ephemeral'
  | 'federated_local_data'
  | 'hardware_tee';

export type ForgeTeePlatform =
  | 'nvidia_cc_tdx'
  | 'nvidia_cc_sev_snp'
  | 'intel_tdx'
  | 'amd_sev_snp';

export const FORGE_PRIVACY_TIERS: readonly ForgePrivacyTier[] = [
  'public_open',
  'zero_log_ephemeral',
  'federated_local_data',
  'hardware_tee',
] as const;

export const FORGE_TEE_PLATFORMS: readonly ForgeTeePlatform[] = [
  'nvidia_cc_tdx',
  'nvidia_cc_sev_snp',
  'intel_tdx',
  'amd_sev_snp',
] as const;

export const FORGE_MAX_TEE_QUOTE_BYTES = 64 * 1024;
export const FORGE_MAX_TEE_MEASUREMENTS = 32;
const MAX_TEE_CLOCK_SKEW_SEC = 300;
const BASE64_RE = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;
const ZERO_HEX_64 = '0'.repeat(64);

const PRIVACY_TIER_SET = new Set<string>(FORGE_PRIVACY_TIERS);
const TEE_PLATFORM_SET = new Set<string>(FORGE_TEE_PLATFORMS);
const QUOTE_KEYS = new Set<string>([
  'platform',
  'measurementSha256',
  'enclavePubKeyHex',
  'quoteHashHex',
  'quoteBase64',
  'issuedAtUnix',
  'expiresAtUnix',
  'challengeNonceHex',
]);

export interface ForgeTeeAttestationQuote {
  readonly platform: ForgeTeePlatform;
  readonly measurementSha256: string;
  readonly enclavePubKeyHex: string;
  readonly quoteHashHex: string;
  readonly quoteBase64: string;
  readonly issuedAtUnix: number;
  readonly expiresAtUnix: number;
  readonly challengeNonceHex?: string;
}

export type ForgeTeeQuoteVerifier = (quote: ForgeTeeAttestationQuote, nowUnix: number) => boolean;

export type PrivacyTierMatchResult =
  | {
      readonly ok: true;
      readonly verifiedTeeMeasurement?: string;
      readonly verifiedEnclavePubKeyHex?: string;
    }
  | { readonly ok: false; readonly reason: string };

function isValidChallengeNonceHex(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    isLowerHex(value) &&
    value.length >= 32 &&
    value.length <= 64 &&
    value.length % 2 === 0
  );
}

export function isForgePrivacyTier(value: unknown): value is ForgePrivacyTier {
  return typeof value === 'string' && PRIVACY_TIER_SET.has(value);
}

export function isForgeTeePlatform(value: unknown): value is ForgeTeePlatform {
  return typeof value === 'string' && TEE_PLATFORM_SET.has(value);
}

export function deriveTeeEnclaveBindingHex(publicKeyBytes: Uint8Array): string {
  if (!(publicKeyBytes instanceof Uint8Array) || publicKeyBytes.byteLength !== 65 || publicKeyBytes[0] !== 0x04) {
    throw new ForgeError('InvalidWitness', 'TEE enclave binding requires 65-byte uncompressed P-256 public key bytes');
  }
  return createHash('sha256').update(publicKeyBytes).digest('hex');
}

export function validateTeeAttestationQuote(raw: unknown, nowUnix?: number): ForgeTeeAttestationQuote {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ForgeError('InvalidWitness', 'TEE attestation quote must be a plain object');
  }
  const proto = Object.getPrototypeOf(raw);
  if (proto !== Object.prototype && proto !== null) {
    throw new ForgeError('InvalidWitness', 'TEE attestation quote must be a plain object');
  }
  const rec = raw as Record<string, unknown>;
  for (const k of Object.keys(rec)) {
    if (isForbiddenKey(k)) throw new ForgeError('PrototypePollution', `Forbidden TEE quote key: ${k}`);
    if (!QUOTE_KEYS.has(k)) throw new ForgeError('InvalidWitness', `Unexpected TEE quote field: ${k}`);
  }
  if (!isForgeTeePlatform(rec.platform)) {
    throw new ForgeError('InvalidWitness', 'Unsupported hardware TEE platform');
  }
  if (typeof rec.measurementSha256 !== 'string' || !isLowerHex(rec.measurementSha256, 64)) {
    throw new ForgeError('InvalidWitness', 'TEE measurementSha256 must be 64-char lowercase hex');
  }
  if (
    typeof rec.enclavePubKeyHex !== 'string' ||
    !isLowerHex(rec.enclavePubKeyHex, 64) ||
    rec.enclavePubKeyHex === ZERO_HEX_64
  ) {
    throw new ForgeError('InvalidWitness', 'TEE enclavePubKeyHex must be non-zero 64-char lowercase hex');
  }
  if (typeof rec.quoteHashHex !== 'string' || !isLowerHex(rec.quoteHashHex, 64)) {
    throw new ForgeError('InvalidWitness', 'TEE quoteHashHex must be 64-char lowercase hex');
  }
  if (
    typeof rec.quoteBase64 !== 'string' ||
    rec.quoteBase64.length === 0 ||
    rec.quoteBase64.length > Math.ceil(FORGE_MAX_TEE_QUOTE_BYTES / 3) * 4 ||
    !BASE64_RE.test(rec.quoteBase64)
  ) {
    throw new ForgeError('InvalidWitness', 'TEE quoteBase64 is missing, oversized, or malformed');
  }
  const quoteBytes = Buffer.from(rec.quoteBase64, 'base64');
  if (
    quoteBytes.byteLength === 0 ||
    quoteBytes.byteLength > FORGE_MAX_TEE_QUOTE_BYTES ||
    quoteBytes.toString('base64') !== rec.quoteBase64
  ) {
    throw new ForgeError('InvalidWitness', 'TEE quoteBase64 is non-canonical or out of bounds');
  }
  const computedHash = createHash('sha256').update(quoteBytes).digest();
  const claimedHash = Buffer.from(rec.quoteHashHex, 'hex');
  if (!timingSafeEqual(computedHash, claimedHash)) {
    throw new ForgeError('ChecksumMismatch', 'TEE quoteBase64 SHA-256 does not match quoteHashHex');
  }
  if (typeof rec.issuedAtUnix !== 'number' || !Number.isSafeInteger(rec.issuedAtUnix) || rec.issuedAtUnix < 0) {
    throw new ForgeError('InvalidWitness', 'Invalid TEE quote issuedAtUnix');
  }
  if (
    typeof rec.expiresAtUnix !== 'number' ||
    !Number.isSafeInteger(rec.expiresAtUnix) ||
    rec.expiresAtUnix <= rec.issuedAtUnix
  ) {
    throw new ForgeError('InvalidWitness', 'Invalid TEE quote expiresAtUnix');
  }
  let challengeNonceHex: string | undefined;
  if (rec.challengeNonceHex !== undefined) {
    if (!isValidChallengeNonceHex(rec.challengeNonceHex)) {
      throw new ForgeError('InvalidWitness', 'TEE challengeNonceHex must be 32..64 even-length lowercase hex');
    }
    challengeNonceHex = rec.challengeNonceHex;
  }
  if (nowUnix !== undefined) {
    if (!Number.isFinite(nowUnix) || nowUnix < 0) {
      throw new ForgeError('InvalidWitness', 'Invalid TEE verification timestamp');
    }
    if (nowUnix >= rec.expiresAtUnix) {
      throw new ForgeError('InvalidWitness', 'TEE attestation quote has expired');
    }
    if (rec.issuedAtUnix > nowUnix + MAX_TEE_CLOCK_SKEW_SEC) {
      throw new ForgeError('InvalidWitness', 'TEE attestation quote issuedAtUnix is in the future');
    }
  }
  return {
    platform: rec.platform,
    measurementSha256: rec.measurementSha256,
    enclavePubKeyHex: rec.enclavePubKeyHex,
    quoteHashHex: rec.quoteHashHex,
    quoteBase64: rec.quoteBase64,
    issuedAtUnix: rec.issuedAtUnix,
    expiresAtUnix: rec.expiresAtUnix,
    ...(challengeNonceHex !== undefined ? { challengeNonceHex } : {}),
  };
}

export function evaluatePrivacyTierMatch(params: {
  readonly requiredTier: ForgePrivacyTier;
  readonly requiredTeeMeasurements?: readonly string[];
  readonly workerTier: ForgePrivacyTier;
  readonly teeAttestation?: unknown;
  readonly verifyTeeQuote?: ForgeTeeQuoteVerifier;
  readonly expectedChallengeNonceHex?: string;
  readonly nowUnix: number;
}): PrivacyTierMatchResult {
  const {
    requiredTier,
    requiredTeeMeasurements,
    workerTier,
    teeAttestation,
    verifyTeeQuote,
    expectedChallengeNonceHex,
    nowUnix,
  } = params;
  if (!isForgePrivacyTier(requiredTier)) {
    return { ok: false, reason: 'Invalid required privacyTier' };
  }
  if (!isForgePrivacyTier(workerTier)) {
    return { ok: false, reason: 'Invalid worker privacyTier' };
  }
  if (requiredTier === 'public_open') {
    return { ok: true };
  }
  if (requiredTier === 'zero_log_ephemeral') {
    if (workerTier === 'public_open') {
      return { ok: false, reason: 'Job requires zero_log_ephemeral or stricter worker privacy tier' };
    }
    return { ok: true };
  }
  if (requiredTier === 'federated_local_data') {
    if (workerTier !== 'federated_local_data') {
      return { ok: false, reason: 'Job requires federated_local_data mode so raw data never leaves the local node' };
    }
    return { ok: true };
  }

  // hardware_tee fails closed: requires hardware platform quote, measurement match, and cryptographic verifier.
  if (workerTier !== 'hardware_tee') {
    return { ok: false, reason: 'Job requires hardware_tee (SEV-SNP/TDX + NVIDIA CC); silent downgrade is forbidden' };
  }
  if (teeAttestation === undefined) {
    return { ok: false, reason: 'Missing hardware TEE attestation quote for hardware_tee job' };
  }
  let quote: ForgeTeeAttestationQuote;
  try {
    quote = validateTeeAttestationQuote(teeAttestation, nowUnix);
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : 'Invalid TEE attestation quote' };
  }
  if (requiredTeeMeasurements !== undefined) {
    if (!Array.isArray(requiredTeeMeasurements) || requiredTeeMeasurements.length === 0) {
      return { ok: false, reason: 'Empty requiredTeeMeasurements allowlist fails closed' };
    }
    if (!requiredTeeMeasurements.includes(quote.measurementSha256)) {
      return { ok: false, reason: 'TEE measurementSha256 is not in manifest requiredTeeMeasurements allowlist' };
    }
  }
  if (expectedChallengeNonceHex !== undefined) {
    if (!isValidChallengeNonceHex(expectedChallengeNonceHex)) {
      return { ok: false, reason: 'Invalid expectedChallengeNonceHex' };
    }
    if (!quote.challengeNonceHex || quote.challengeNonceHex.length !== expectedChallengeNonceHex.length) {
      return { ok: false, reason: 'TEE attestation challengeNonceHex missing or length mismatch' };
    }
    const actualNonce = Buffer.from(quote.challengeNonceHex, 'hex');
    const expectedNonce = Buffer.from(expectedChallengeNonceHex, 'hex');
    if (!timingSafeEqual(actualNonce, expectedNonce)) {
      return { ok: false, reason: 'TEE attestation challengeNonceHex mismatch' };
    }
  }
  if (!verifyTeeQuote) {
    return { ok: false, reason: 'Hardware TEE quote verifier not configured (fail-closed)' };
  }
  let verified = false;
  try {
    verified = verifyTeeQuote(quote, nowUnix) === true;
  } catch {
    return { ok: false, reason: 'Hardware TEE quote cryptographic verification threw an error' };
  }
  if (!verified) {
    return { ok: false, reason: 'Hardware TEE quote cryptographic verification failed' };
  }
  return {
    ok: true,
    verifiedTeeMeasurement: quote.measurementSha256,
    verifiedEnclavePubKeyHex: quote.enclavePubKeyHex,
  };
}

export function canWorkerSatisfyPrivacyTier(
  requiredTier: ForgePrivacyTier,
  requiredTeeMeasurements: readonly string[] | undefined,
  workerTier: ForgePrivacyTier,
  teeAttestation?: ForgeTeeAttestationQuote,
  nowUnix: number = Math.floor(Date.now() / 1000),
): boolean {
  if (!isForgePrivacyTier(requiredTier) || !isForgePrivacyTier(workerTier)) return false;
  if (requiredTier === 'public_open') return true;
  if (requiredTier === 'zero_log_ephemeral') return workerTier !== 'public_open';
  if (requiredTier === 'federated_local_data') return workerTier === 'federated_local_data';
  if (workerTier !== 'hardware_tee' || teeAttestation === undefined) return false;
  let quote: ForgeTeeAttestationQuote;
  try {
    quote = validateTeeAttestationQuote(teeAttestation, nowUnix);
  } catch {
    return false;
  }
  if (requiredTeeMeasurements !== undefined) {
    if (!Array.isArray(requiredTeeMeasurements) || requiredTeeMeasurements.length === 0) return false;
    return requiredTeeMeasurements.includes(quote.measurementSha256);
  }
  return true;
}
