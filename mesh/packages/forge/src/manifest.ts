import {
  createHash,
  sign as cryptoSign,
  timingSafeEqual,
  verify as cryptoVerify,
  type KeyObject,
} from 'node:crypto';
import { isLowerHex, parseP256PublicKey, type WitnessKeyPair } from '@tensorfold/core';
import { computeEscrowJobId } from './eip712.js';
import {
  FORGE_MAX_HEADER_BYTES,
  ForgeError,
  canonicalJson,
  isForgeWorkloadKind,
  parseJsonStrict,
  type ForgeErrorCode,
  type ForgeWorkloadKind,
} from './types.js';
import {
  FORGE_MAX_SLOTS,
  MANIFEST_KEYS,
  assertPlainRecord,
  normalizeUnsignedManifest,
  type ForgeJobManifest,
} from './manifest-schema.js';

export {
  FORGE_MANIFEST_VERSION,
  FORGE_MANIFEST_WIRE_OVERHEAD_BYTES,
  FORGE_MAX_BOUNTY_USDC,
  FORGE_MAX_SLOTS,
  FORGE_MAX_VERIFIERS,
  effectiveRequiredPrivacyTier,
  type CalibStatsSlotSpec,
  type DisaggTrainSlotSpec,
  type ForgeJobManifest,
  type ForgeSlotSpec,
  type ForgeVerificationPolicy,
  type QuantSliceSlotSpec,
  type SyntheticBatchSlotSpec,
} from './manifest-schema.js';

export const FORGE_MANIFEST_DOMAIN = 'antseed-forge-manifest-v1\n';
export const FORGE_MAGNET_PREFIX = 'antseed://forge/';

const UINT_DEC_RE = /^(?:0|[1-9]\d*)$/;
const POS_INT_RE = /^[1-9]\d*$/;

export interface ForgeMagnetLink {
  readonly manifestHash: string;
  readonly workloadKind: ForgeWorkloadKind;
  readonly slotCount: number;
}

export type ForgeManifestVerifyResult =
  | { readonly ok: true; readonly manifestHash: string }
  | { readonly ok: false; readonly code: ForgeErrorCode; readonly reason: string };

export function validateForgeManifest(manifest: ForgeJobManifest): void {
  normalizeUnsignedManifest(manifest);
}

function manifestPreimage(unsigned: Omit<ForgeJobManifest, 'signatureHex'>): Buffer {
  return Buffer.from(`${FORGE_MANIFEST_DOMAIN}${canonicalJson(unsigned)}`, 'utf8');
}

export function computeForgeManifestHash(manifest: ForgeJobManifest): string {
  const unsigned = normalizeUnsignedManifest(manifest);
  return createHash('sha256').update(manifestPreimage(unsigned)).digest('hex');
}

export function deriveManifestEscrowJobId(
  manifest: ForgeJobManifest,
  manifestHash?: string,
): string | undefined {
  const unsigned = normalizeUnsignedManifest(manifest);
  const hash = createHash('sha256').update(manifestPreimage(unsigned)).digest('hex');
  if (manifestHash !== undefined && manifestHash !== hash) {
    throw new ForgeError('InvalidManifest', 'Provided manifestHash does not match canonical manifest');
  }
  if (unsigned.escrowSponsorAddress === undefined || unsigned.escrowSaltHex === undefined) {
    return undefined;
  }
  return computeEscrowJobId(unsigned.escrowSponsorAddress, `0x${hash}`, unsigned.escrowSaltHex);
}

export function signForgeManifest(
  manifest: ForgeJobManifest,
  signer: WitnessKeyPair | KeyObject,
): ForgeJobManifest {
  const unsigned = normalizeUnsignedManifest(manifest);
  if ('publicKeyHex' in signer && signer.publicKeyHex !== unsigned.sponsorPubKeyHex) {
    throw new ForgeError('InvalidSignature', 'Signer public key does not match manifest sponsorPubKeyHex');
  }
  const key = 'privateKey' in signer ? signer.privateKey : signer;
  const sig = cryptoSign('sha256', manifestPreimage(unsigned), { key, dsaEncoding: 'ieee-p1363' });
  if (sig.byteLength !== 64) throw new ForgeError('InvalidSignature', 'Unexpected IEEE-P1363 signature length');
  return { ...unsigned, signatureHex: sig.toString('hex') };
}

export function verifyForgeManifest(
  manifest: ForgeJobManifest,
  nowUnix: number = Math.floor(Date.now() / 1000),
): ForgeManifestVerifyResult {
  let unsigned: Omit<ForgeJobManifest, 'signatureHex'>;
  try {
    unsigned = normalizeUnsignedManifest(manifest);
  } catch (err) {
    const fe = err instanceof ForgeError ? err : new ForgeError('InvalidManifest', 'Manifest validation failed');
    return { ok: false, code: fe.code, reason: fe.message };
  }
  if (!Number.isFinite(nowUnix) || nowUnix < 0) {
    return { ok: false, code: 'ExpiredManifest', reason: 'Invalid verification timestamp' };
  }
  if (nowUnix >= unsigned.expiresAtUnix) {
    return { ok: false, code: 'ExpiredManifest', reason: 'Manifest has expired' };
  }
  if (!manifest.signatureHex || !isLowerHex(manifest.signatureHex, 128)) {
    return { ok: false, code: 'InvalidSignature', reason: 'Missing or malformed manifest signature' };
  }
  const preimage = manifestPreimage(unsigned);
  let valid = false;
  try {
    const pubKey = parseP256PublicKey(unsigned.sponsorPubKeyHex);
    valid = cryptoVerify(
      'sha256',
      preimage,
      { key: pubKey, dsaEncoding: 'ieee-p1363' },
      Buffer.from(manifest.signatureHex, 'hex'),
    );
  } catch {
    return { ok: false, code: 'InvalidSignature', reason: 'Signature verification failed' };
  }
  if (!valid) {
    return { ok: false, code: 'InvalidSignature', reason: 'Invalid P-256 manifest signature' };
  }
  return { ok: true, manifestHash: createHash('sha256').update(preimage).digest('hex') };
}

export function formatForgeMagnet(manifest: ForgeJobManifest): string {
  const hash = computeForgeManifestHash(manifest);
  return `${FORGE_MAGNET_PREFIX}${hash}?kind=${manifest.workloadKind}&slots=${manifest.slotCount}`;
}

export function parseForgeMagnet(uri: string): ForgeMagnetLink {
  if (typeof uri !== 'string' || uri.length === 0 || uri.length > 512 || /[\s\x00-\x1f\x7f]/.test(uri) || uri.includes('..')) {
    throw new ForgeError('InvalidMagnetUri', 'Magnet URI contains invalid characters, traversal, or length');
  }
  if (!uri.startsWith(FORGE_MAGNET_PREFIX)) {
    throw new ForgeError('InvalidMagnetUri', 'Magnet URI must start with antseed://forge/');
  }
  let parsed: URL;
  try { parsed = new URL(uri); } catch { throw new ForgeError('InvalidMagnetUri', 'Malformed magnet URI'); }
  if (parsed.protocol !== 'antseed:' || parsed.hostname !== 'forge' || parsed.username || parsed.password || parsed.port || parsed.hash) {
    throw new ForgeError('InvalidMagnetUri', 'Magnet URI contains forbidden URL components');
  }
  const rest = uri.slice(FORGE_MAGNET_PREFIX.length);
  const qIdx = rest.indexOf('?');
  if (qIdx !== 64) throw new ForgeError('InvalidMagnetUri', 'Magnet URI must carry a 64-char hex hash and query');
  const manifestHash = rest.slice(0, 64);
  if (!isLowerHex(manifestHash, 64)) throw new ForgeError('InvalidMagnetUri', 'Invalid manifestHash in magnet URI');
  const rawQuery = rest.slice(qIdx + 1);
  if (rawQuery.length === 0 || rawQuery.includes('#') || rawQuery.includes('%')) {
    throw new ForgeError('InvalidMagnetUri', 'Invalid magnet query string');
  }
  const pairs = rawQuery.split('&');
  if (pairs.length !== 2) throw new ForgeError('InvalidMagnetUri', 'Magnet URI must specify exact kind and slots params');
  const map = Object.create(null) as Record<string, string>;
  for (const pair of pairs) {
    const eq = pair.indexOf('=');
    if (eq <= 0 || eq !== pair.lastIndexOf('=')) {
      throw new ForgeError('InvalidMagnetUri', 'Malformed magnet query parameter');
    }
    const k = pair.slice(0, eq);
    const v = pair.slice(eq + 1);
    if ((k !== 'kind' && k !== 'slots') || Object.hasOwn(map, k)) {
      throw new ForgeError('InvalidMagnetUri', `Unexpected or duplicate magnet parameter: ${k}`);
    }
    map[k] = v;
  }
  if (!isForgeWorkloadKind(map.kind)) throw new ForgeError('InvalidMagnetUri', 'Invalid kind in magnet URI');
  if (!map.slots || !POS_INT_RE.test(map.slots)) throw new ForgeError('InvalidMagnetUri', 'Invalid slots in magnet URI');
  const slotCount = Number(map.slots);
  if (!Number.isSafeInteger(slotCount) || slotCount < 1 || slotCount > FORGE_MAX_SLOTS) {
    throw new ForgeError('InvalidMagnetUri', 'slots out of valid range');
  }
  return { manifestHash, workloadKind: map.kind, slotCount };
}

export function verifyManifestMatchesMagnet(manifest: ForgeJobManifest, uri: ForgeMagnetLink | string): boolean {
  try {
    const link = typeof uri === 'string' ? parseForgeMagnet(uri) : uri;
    const hash = computeForgeManifestHash(manifest);
    return (
      isLowerHex(link.manifestHash, 64) &&
      timingSafeEqual(Buffer.from(hash, 'hex'), Buffer.from(link.manifestHash, 'hex')) &&
      manifest.workloadKind === link.workloadKind &&
      manifest.slotCount === link.slotCount
    );
  } catch {
    return false;
  }
}

export function serializeForgeManifest(manifest: ForgeJobManifest): string {
  const unsigned = normalizeUnsignedManifest(manifest);
  const wire: Record<string, unknown> = {
    ...unsigned,
    bountyPerSlotUsdc: unsigned.bountyPerSlotUsdc.toString(10),
    ...(manifest.signatureHex !== undefined ? { signatureHex: manifest.signatureHex } : {}),
  };
  return canonicalJson(wire);
}

export function parseForgeManifest(raw: string | Record<string, unknown>): ForgeJobManifest {
  let obj: unknown = raw;
  if (typeof raw === 'string') {
    if (Buffer.byteLength(raw, 'utf8') > FORGE_MAX_HEADER_BYTES) {
      throw new ForgeError('HeaderTooLarge', 'Serialized manifest exceeds header limit');
    }
    obj = parseJsonStrict(raw);
  }
  const rec = assertPlainRecord(obj, MANIFEST_KEYS, 'manifest');
  const rawBounty = rec.bountyPerSlotUsdc;
  let bounty: bigint;
  if (typeof rawBounty === 'bigint') {
    bounty = rawBounty;
  } else if (typeof rawBounty === 'string' && rawBounty.length <= 20 && UINT_DEC_RE.test(rawBounty)) {
    bounty = BigInt(rawBounty);
  } else {
    throw new ForgeError('InvalidUsdcAmount', 'bountyPerSlotUsdc must be an unsigned integer string or bigint');
  }
  const candidate = { ...rec, bountyPerSlotUsdc: bounty } as unknown as ForgeJobManifest;
  const unsigned = normalizeUnsignedManifest(candidate);
  return candidate.signatureHex !== undefined
    ? { ...unsigned, signatureHex: candidate.signatureHex }
    : unsigned;
}
