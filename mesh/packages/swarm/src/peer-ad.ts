import {
  createHash,
  createPrivateKey,
  createPublicKey,
  sign as cryptoSign,
  timingSafeEqual,
  verify as cryptoVerify,
  type KeyObject,
} from 'node:crypto';
import type { SwarmPeerDescriptor } from './placement.js';
import { validatePeerDescriptor } from './router-types.js';

export const PEER_AD_DOMAIN = 'tensorfold-swarm-peer-ad-v1\n';
export const DEFAULT_PEER_AD_TTL_MS = 60_000;
export const MAX_PEER_AD_TTL_MS = 24 * 60 * 60 * 1000;
export const MAX_CONFIGURABLE_PEER_AD_TTL_MS = 30 * 24 * 60 * 60 * 1000;
export const DEFAULT_PEER_AD_MAX_CLOCK_SKEW_MS = 30_000;

export function isValidPeerAdMaxTtlMs(maxTtlMs: number): boolean {
  return Number.isFinite(maxTtlMs) && maxTtlMs > 0 && maxTtlMs <= MAX_CONFIGURABLE_PEER_AD_TTL_MS;
}

export type PeerDirectoryErrorCode =
  | 'InvalidConfig'
  | 'InvalidAdvertisement'
  | 'InvalidKey'
  | 'ExpiredAdvertisement'
  | 'FutureSkew'
  | 'SignatureInvalid'
  | 'UntrustedKey'
  | 'CapacityExceeded';

export class PeerDirectoryError extends Error {
  readonly code: PeerDirectoryErrorCode;
  constructor(code: PeerDirectoryErrorCode, message: string) {
    super(message);
    this.name = 'PeerDirectoryError';
    this.code = code;
  }
}

export interface SwarmPeerAdvertisement {
  readonly version: 1;
  readonly issuedAtMs: number;
  readonly expiresAtMs: number;
  readonly peer: SwarmPeerDescriptor;
  readonly publicKeyPem: string;
  readonly signatureB64: string;
}

export interface SignPeerAdvertisementOptions {
  readonly issuedAtMs?: number;
  readonly ttlMs?: number;
  readonly expiresAtMs?: number;
  readonly publicKeyPem?: string;
}

export interface VerifyPeerAdvertisementOptions {
  readonly nowMs?: number;
  readonly maxClockSkewMs?: number;
  readonly maxTtlMs?: number;
  readonly allowedPublicKeys?: ReadonlySet<string> | readonly string[];
  readonly requireKeyDerivedPeerId?: boolean;
}

export type VerifyPeerAdvertisementResult =
  | { readonly ok: true; readonly peer: SwarmPeerDescriptor; readonly publicKeyHex: string }
  | { readonly ok: false; readonly code: PeerDirectoryErrorCode; readonly reason: string };

export function extractP256Hex(pubKey: KeyObject): string {
  if (pubKey.asymmetricKeyType !== 'ec' || pubKey.asymmetricKeyDetails?.namedCurve !== 'prime256v1') {
    throw new PeerDirectoryError('InvalidKey', 'Public key must be EC P-256 (prime256v1)');
  }
  const spki = pubKey.export({ format: 'der', type: 'spki' });
  const raw = spki.subarray(spki.length - 65);
  if (raw.length !== 65 || raw[0] !== 0x04) {
    throw new PeerDirectoryError('InvalidKey', 'Unexpected P-256 SPKI key format');
  }
  return Buffer.from(raw).toString('hex');
}

export function derivePeerIdFromPublicKey(publicKeyPem: string): string {
  if (typeof publicKeyPem !== 'string' || publicKeyPem.trim().length === 0) {
    throw new PeerDirectoryError('InvalidKey', 'publicKeyPem must be a non-empty string');
  }
  let pubKey: KeyObject;
  try { pubKey = createPublicKey(publicKeyPem); } catch {
    throw new PeerDirectoryError('InvalidKey', 'Invalid P-256 publicKeyPem');
  }
  extractP256Hex(pubKey);
  const spkiDer = pubKey.export({ format: 'der', type: 'spki' });
  return `peer-${createHash('sha256').update(spkiDer).digest('hex').slice(0, 32)}`;
}

export function normalizeAllowedKeys(keys?: ReadonlySet<string> | readonly string[]): Set<string> | undefined {
  if (!keys) return undefined;
  const out = new Set<string>();
  for (const k of keys) {
    const trimmed = k.trim();
    if (trimmed.length === 0) continue;
    out.add(trimmed);
    if (trimmed.startsWith('-----BEGIN')) {
      try { out.add(extractP256Hex(createPublicKey(trimmed))); } catch { /* ignore unparseable pin */ }
    }
  }
  return out;
}

function cloneSafePeer(peer: SwarmPeerDescriptor): SwarmPeerDescriptor {
  return {
    peerId: peer.peerId, endpoint: peer.endpoint, backend: peer.backend, region: peer.region,
    stageIndex: peer.stageIndex, stageState: peer.stageState, freeMemMib: peer.freeMemMib,
    ecoMode: Boolean(peer.ecoMode), rttMs: peer.rttMs, witnessVerified: Boolean(peer.witnessVerified),
    signingPubkeyHex: peer.signingPubkeyHex, tokensPerSec: peer.tokensPerSec, lastSeenMs: peer.lastSeenMs,
    ...(peer.expectedWitnessDigestHex !== undefined ? { expectedWitnessDigestHex: peer.expectedWitnessDigestHex } : {}),
    ...(peer.witnessPublicKeyPem !== undefined ? { witnessPublicKeyPem: peer.witnessPublicKeyPem } : {}),
  };
}

function canonicalPeerAdBytes(
  version: 1,
  issuedAtMs: number,
  expiresAtMs: number,
  peer: SwarmPeerDescriptor,
  publicKeyPem: string,
): Buffer {
  const canonical = {
    expiresAtMs, issuedAtMs,
    peer: {
      backend: peer.backend, ecoMode: Boolean(peer.ecoMode), endpoint: peer.endpoint,
      expectedWitnessDigestHex: peer.expectedWitnessDigestHex ?? null, freeMemMib: peer.freeMemMib,
      lastSeenMs: peer.lastSeenMs, peerId: peer.peerId, region: peer.region, rttMs: peer.rttMs,
      signingPubkeyHex: peer.signingPubkeyHex, stageIndex: peer.stageIndex, stageState: peer.stageState,
      tokensPerSec: peer.tokensPerSec, witnessPublicKeyPem: peer.witnessPublicKeyPem ?? null,
      witnessVerified: Boolean(peer.witnessVerified),
    },
    publicKeyPem: publicKeyPem.trim(), version,
  };
  return Buffer.concat([Buffer.from(PEER_AD_DOMAIN, 'utf8'), Buffer.from(JSON.stringify(canonical), 'utf8')]);
}

export function signPeerAdvertisement(
  peer: SwarmPeerDescriptor,
  privateKeyPem: string | KeyObject,
  options: SignPeerAdvertisementOptions = {},
): SwarmPeerAdvertisement {
  try { validatePeerDescriptor(peer); } catch (err) {
    throw new PeerDirectoryError('InvalidAdvertisement', err instanceof Error ? err.message : 'Invalid peer descriptor');
  }
  let privKey: KeyObject;
  let pubKey: KeyObject;
  try {
    privKey = typeof privateKeyPem === 'string' ? createPrivateKey(privateKeyPem) : privateKeyPem;
    if (privKey.asymmetricKeyType !== 'ec' || privKey.asymmetricKeyDetails?.namedCurve !== 'prime256v1') {
      throw new Error('not P-256');
    }
    pubKey = createPublicKey(privKey);
  } catch {
    throw new PeerDirectoryError('InvalidKey', 'Private key must be a valid EC P-256 key');
  }
  if (extractP256Hex(pubKey) !== peer.signingPubkeyHex) {
    throw new PeerDirectoryError('InvalidKey', 'Private key does not match peer.signingPubkeyHex');
  }
  const publicKeyPem = (options.publicKeyPem ?? (pubKey.export({ format: 'pem', type: 'spki' }) as string)).trim();
  const issuedAtMs = options.issuedAtMs ?? Date.now();
  const expiresAtMs = options.expiresAtMs ?? issuedAtMs + (options.ttlMs ?? DEFAULT_PEER_AD_TTL_MS);
  if (!Number.isSafeInteger(issuedAtMs) || issuedAtMs < 0 || !Number.isSafeInteger(expiresAtMs) || expiresAtMs <= issuedAtMs) {
    throw new PeerDirectoryError('InvalidAdvertisement', 'Invalid issuedAtMs or expiresAtMs');
  }
  const cleanPeer = cloneSafePeer(peer);
  const payload = canonicalPeerAdBytes(1, issuedAtMs, expiresAtMs, cleanPeer, publicKeyPem);
  const sig = cryptoSign('sha256', payload, privKey);
  return { version: 1, issuedAtMs, expiresAtMs, peer: cleanPeer, publicKeyPem, signatureB64: sig.toString('base64') };
}

export function verifyPeerAdvertisement(
  ad: SwarmPeerAdvertisement,
  options: VerifyPeerAdvertisementOptions = {},
): VerifyPeerAdvertisementResult {
  if (!ad || typeof ad !== 'object' || Array.isArray(ad) || ad.version !== 1) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'Unsupported or malformed peer advertisement' };
  }
  if (
    !Number.isSafeInteger(ad.issuedAtMs) || ad.issuedAtMs < 0 ||
    !Number.isSafeInteger(ad.expiresAtMs) || ad.expiresAtMs <= ad.issuedAtMs ||
    typeof ad.publicKeyPem !== 'string' || ad.publicKeyPem.trim().length === 0 ||
    typeof ad.signatureB64 !== 'string' || ad.signatureB64.length === 0 || ad.signatureB64.length > 512
  ) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'Invalid advertisement envelope fields' };
  }
  try { validatePeerDescriptor(ad.peer); } catch (err) {
    return { ok: false, code: 'InvalidAdvertisement', reason: err instanceof Error ? err.message : 'Invalid peer' };
  }
  const nowMs = options.nowMs ?? Date.now();
  const maxSkew = options.maxClockSkewMs ?? DEFAULT_PEER_AD_MAX_CLOCK_SKEW_MS;
  const maxTtlMs = options.maxTtlMs ?? MAX_PEER_AD_TTL_MS;
  if (!Number.isFinite(nowMs) || nowMs < 0) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'nowMs must be a non-negative finite number' };
  }
  if (!Number.isFinite(maxSkew) || maxSkew < 0) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'maxClockSkewMs must be a non-negative finite number' };
  }
  if (!isValidPeerAdMaxTtlMs(maxTtlMs)) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'maxTtlMs must be a finite positive number <= 30 days' };
  }
  if (ad.expiresAtMs - ad.issuedAtMs > maxTtlMs) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'Peer advertisement TTL exceeds maxTtlMs' };
  }
  if (nowMs >= ad.expiresAtMs) {
    return { ok: false, code: 'ExpiredAdvertisement', reason: 'Peer advertisement has expired' };
  }
  if (ad.issuedAtMs > nowMs + maxSkew) {
    return { ok: false, code: 'FutureSkew', reason: 'Peer advertisement issuedAtMs exceeds clock skew limit' };
  }
  if (ad.expiresAtMs > nowMs + maxTtlMs + maxSkew) {
    return { ok: false, code: 'InvalidAdvertisement', reason: 'Peer advertisement expiresAtMs exceeds maximum TTL horizon' };
  }
  let pubKey: KeyObject;
  let publicKeyHex: string;
  try {
    pubKey = createPublicKey(ad.publicKeyPem);
    publicKeyHex = extractP256Hex(pubKey);
  } catch {
    return { ok: false, code: 'InvalidKey', reason: 'Invalid P-256 publicKeyPem' };
  }
  if (!timingSafeEqual(Buffer.from(publicKeyHex, 'hex'), Buffer.from(ad.peer.signingPubkeyHex, 'hex'))) {
    return { ok: false, code: 'InvalidKey', reason: 'publicKeyPem does not match peer.signingPubkeyHex' };
  }
  if (options.requireKeyDerivedPeerId && ad.peer.peerId !== derivePeerIdFromPublicKey(ad.publicKeyPem)) {
    return { ok: false, code: 'InvalidKey', reason: 'peerId must match derivePeerIdFromPublicKey(publicKeyPem)' };
  }
  const allowed = normalizeAllowedKeys(options.allowedPublicKeys);
  if (allowed && !allowed.has(publicKeyHex) && !allowed.has(ad.publicKeyPem.trim())) {
    return { ok: false, code: 'UntrustedKey', reason: 'Advertisement signing key is not in allowedPublicKeys' };
  }
  const cleanPeer = cloneSafePeer(ad.peer);
  const payload = canonicalPeerAdBytes(1, ad.issuedAtMs, ad.expiresAtMs, cleanPeer, ad.publicKeyPem.trim());
  const sigBuf = Buffer.from(ad.signatureB64, 'base64');
  if (sigBuf.byteLength === 0 || !cryptoVerify('sha256', payload, pubKey, sigBuf)) {
    return { ok: false, code: 'SignatureInvalid', reason: 'Invalid P-256 peer advertisement signature' };
  }
  return { ok: true, peer: cleanPeer, publicKeyHex };
}
