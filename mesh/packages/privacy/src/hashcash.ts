import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { isLowerHex, zeroize } from '@tensorfold/core';
import { BoundedNonceCache, NonceCacheError } from './nonce-cache.js';

export const HASHCASH_POW_DOMAIN = 'tensorfold-pow/v1';
export const HASHCASH_MAC_DOMAIN = 'tensorfold-pow-challenge/v1';
export const MIN_DIFFICULTY_BITS = 1;
export const MAX_DIFFICULTY_BITS = 32;
export const MAX_CHALLENGE_TTL_MS = 24 * 60 * 60 * 1000;
export const DEFAULT_MAX_SOLVE_ITERATIONS = 10_000_000;

const RESOURCE_FORBIDDEN_RE = /[\x00-\x1f\x7f|]/;

export type HashcashErrorCode =
  | 'InvalidConfig'
  | 'InvalidChallenge'
  | 'InvalidCounter'
  | 'InvalidMac'
  | 'ChallengeExpired'
  | 'CacheTtlTooShort'
  | 'ResourceMismatch'
  | 'InsufficientDifficulty'
  | 'InsufficientWork'
  | 'ReplayDetected'
  | 'MaxIterationsExceeded';

export class HashcashError extends Error {
  readonly code: HashcashErrorCode;
  constructor(code: HashcashErrorCode, message?: string) {
    super(message ?? `Hashcash error: ${code}`);
    this.name = 'HashcashError';
    this.code = code;
  }
}

export interface HashcashChallenge {
  readonly nonce: string;
  readonly resource: string;
  readonly difficultyBits: number;
  readonly expiresAt: number;
  readonly mac: string;
}

export interface IssueChallengeParams {
  readonly resource: string;
  readonly difficultyBits: number;
  readonly ttlMs: number;
  readonly secret: Uint8Array;
  readonly now?: number;
}

export interface SolveChallengeResult {
  readonly counter: number;
  readonly hashHex: string;
  readonly leadingZeroBits: number;
}

export interface VerifySolutionParams {
  readonly challenge: HashcashChallenge;
  readonly counter: number;
  readonly secret: Uint8Array;
  readonly spentCache: BoundedNonceCache;
  readonly now?: number;
  readonly expectedResource?: string;
  readonly minDifficultyBits?: number;
}

export interface VerifiedSolutionResult {
  readonly valid: true;
  readonly hashHex: string;
  readonly leadingZeroBits: number;
}

function assertSecret(secret: Uint8Array): void {
  if (!(secret instanceof Uint8Array) || secret.byteLength < 16) {
    throw new HashcashError('InvalidConfig', 'HMAC secret must be a Uint8Array of at least 16 bytes');
  }
}

function assertResource(resource: string): void {
  if (typeof resource !== 'string' || resource.length === 0 || resource.length > 128 || RESOURCE_FORBIDDEN_RE.test(resource)) {
    throw new HashcashError('InvalidChallenge', 'Invalid challenge resource identifier');
  }
}

function assertDifficulty(
  difficultyBits: number,
  code: HashcashErrorCode = 'InvalidChallenge',
  label = 'difficultyBits',
): void {
  if (!Number.isSafeInteger(difficultyBits) || difficultyBits < MIN_DIFFICULTY_BITS || difficultyBits > MAX_DIFFICULTY_BITS) {
    throw new HashcashError(code, `${label} must be an integer between ${MIN_DIFFICULTY_BITS} and ${MAX_DIFFICULTY_BITS}`);
  }
}

function computeChallengeMac(
  nonce: string, resource: string, difficultyBits: number, expiresAt: number, secret: Uint8Array,
): Buffer {
  const payload = `${HASHCASH_MAC_DOMAIN}|${nonce}|${resource}|${difficultyBits}|${expiresAt}`;
  return createHmac('sha256', secret).update(payload, 'utf8').digest();
}

function assertChallengeShape(challenge: HashcashChallenge): void {
  if (!challenge || typeof challenge !== 'object') throw new HashcashError('InvalidChallenge');
  if (!isLowerHex(challenge.nonce, 32)) throw new HashcashError('InvalidChallenge', 'Invalid challenge nonce');
  assertResource(challenge.resource);
  assertDifficulty(challenge.difficultyBits);
  if (!Number.isSafeInteger(challenge.expiresAt) || challenge.expiresAt <= 0) {
    throw new HashcashError('InvalidChallenge', 'Invalid challenge expiresAt');
  }
  if (!isLowerHex(challenge.mac, 64)) throw new HashcashError('InvalidChallenge', 'Invalid challenge mac');
}

export function countLeadingZeroBits(digest: Uint8Array): number {
  let bits = 0;
  for (let i = 0; i < digest.byteLength; i++) {
    const byte = digest[i]!;
    if (byte === 0) {
      bits += 8;
    } else {
      bits += Math.clz32(byte) - 24;
      break;
    }
  }
  return bits;
}

export function issueChallenge(params: IssueChallengeParams): HashcashChallenge {
  assertSecret(params.secret);
  assertResource(params.resource);
  assertDifficulty(params.difficultyBits);
  if (!Number.isSafeInteger(params.ttlMs) || params.ttlMs <= 0 || params.ttlMs > MAX_CHALLENGE_TTL_MS) {
    throw new HashcashError('InvalidConfig', 'ttlMs must be a positive integer <= 24h');
  }
  const now = params.now ?? Date.now();
  if (!Number.isSafeInteger(now) || now < 0) throw new HashcashError('InvalidConfig', 'Invalid timestamp');
  const nonce = randomBytes(16).toString('hex');
  const expiresAt = now + params.ttlMs;
  const macBuf = computeChallengeMac(nonce, params.resource, params.difficultyBits, expiresAt, params.secret);
  try {
    return { nonce, resource: params.resource, difficultyBits: params.difficultyBits, expiresAt, mac: macBuf.toString('hex') };
  } finally {
    zeroize(macBuf);
  }
}

export function solveChallenge(
  challenge: HashcashChallenge, maxIterations = DEFAULT_MAX_SOLVE_ITERATIONS,
): SolveChallengeResult {
  assertChallengeShape(challenge);
  if (!Number.isSafeInteger(maxIterations) || maxIterations <= 0) {
    throw new HashcashError('InvalidConfig', 'maxIterations must be a positive safe integer');
  }
  const prefix = `${HASHCASH_POW_DOMAIN}|${challenge.nonce}|${challenge.resource}|`;
  for (let counter = 0; counter < maxIterations; counter++) {
    const digest = createHash('sha256').update(`${prefix}${counter}`, 'utf8').digest();
    const leadingZeroBits = countLeadingZeroBits(digest);
    if (leadingZeroBits >= challenge.difficultyBits) {
      return { counter, hashHex: digest.toString('hex'), leadingZeroBits };
    }
  }
  throw new HashcashError('MaxIterationsExceeded', `No solution found within ${maxIterations} iterations`);
}

export function verifySolution(params: VerifySolutionParams): VerifiedSolutionResult {
  assertSecret(params.secret);
  assertChallengeShape(params.challenge);
  if (!Number.isSafeInteger(params.counter) || params.counter < 0) {
    throw new HashcashError('InvalidCounter', 'Counter must be a non-negative safe integer');
  }
  const { challenge } = params;
  if (params.expectedResource !== undefined && challenge.resource !== params.expectedResource) {
    throw new HashcashError('ResourceMismatch', 'Challenge resource mismatch');
  }
  if (params.minDifficultyBits !== undefined) {
    assertDifficulty(params.minDifficultyBits, 'InvalidConfig', 'minDifficultyBits');
    if (challenge.difficultyBits < params.minDifficultyBits) {
      throw new HashcashError('InsufficientDifficulty', 'Challenge difficulty below required minimum');
    }
  }
  const expectedMac = computeChallengeMac(
    challenge.nonce, challenge.resource, challenge.difficultyBits, challenge.expiresAt, params.secret,
  );
  const actualMac = Buffer.from(challenge.mac, 'hex');
  try {
    if (!timingSafeEqual(expectedMac, actualMac)) {
      throw new HashcashError('InvalidMac', 'Challenge HMAC verification failed');
    }
  } finally {
    zeroize(expectedMac);
    zeroize(actualMac);
  }
  const now = params.now ?? Date.now();
  if (!Number.isSafeInteger(now) || now < 0) {
    throw new HashcashError('InvalidConfig', 'Invalid timestamp');
  }
  if (challenge.expiresAt <= now) {
    throw new HashcashError('ChallengeExpired', 'Challenge has expired');
  }
  if (challenge.expiresAt - now > params.spentCache.ttlMs) {
    throw new HashcashError('CacheTtlTooShort', 'Spent cache TTL must cover challenge lifetime to prevent replay');
  }
  const preimage = `${HASHCASH_POW_DOMAIN}|${challenge.nonce}|${challenge.resource}|${params.counter}`;
  const digest = createHash('sha256').update(preimage, 'utf8').digest();
  const leadingZeroBits = countLeadingZeroBits(digest);
  if (leadingZeroBits < challenge.difficultyBits) {
    throw new HashcashError('InsufficientWork', 'Hashcash digest does not meet difficultyBits');
  }
  const replayKey = challenge.nonce;
  try {
    if (!params.spentCache.recordIfAbsent(replayKey, now, challenge.expiresAt)) {
      throw new HashcashError('ReplayDetected', 'Hashcash challenge has already been used');
    }
  } catch (err) {
    if (err instanceof HashcashError) throw err;
    if (err instanceof NonceCacheError) throw err;
    throw new HashcashError('ReplayDetected', 'Failed to record solution in replay cache');
  }
  return { valid: true, hashHex: digest.toString('hex'), leadingZeroBits };
}
