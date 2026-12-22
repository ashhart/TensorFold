import { sign as cryptoSign, verify as cryptoVerify, type KeyObject } from 'node:crypto';
import {
  appendLengthPrefixedField,
  encodeU64LE,
  isLowerHex,
  parseP256PublicKey,
  type WitnessKeyPair,
} from './witness.js';
import { isLowOrderX25519PublicKey } from './x25519.js';

export const E2E_V4_PROTOCOL_VERSION = 4;
export const E2E_V4_KEY_DOMAIN = 'tensorfold e2e key v4';
export const E2E_V4_KEY_TTL_S = 3600;
export const E2E_V4_MAX_KEY_HORIZON_S = 365 * 86_400;
export const E2E_V4_KEY_MSG_LEN = 245;

export type E2eV4ErrorCode =
  | 'InvalidWitnessHex'
  | 'InvalidModel'
  | 'InvalidRoute'
  | 'InvalidPrefix'
  | 'InvalidStatus'
  | 'InvalidSequence'
  | 'CiphertextTooShort'
  | 'IdentityElement'
  | 'AuthenticationFailed'
  | 'InvalidFieldLength'
  | 'InvalidHex'
  | 'InvalidPublicKey'
  | 'InvalidKeyLength';

export class E2eV4Error extends Error {
  readonly code: E2eV4ErrorCode;
  constructor(code: E2eV4ErrorCode, message?: string) {
    super(message ?? `E2E v4 error: ${code}`);
    this.name = 'E2eV4Error';
    this.code = code;
  }
}

export interface EngineE2eKeyAnnouncement {
  readonly version: number;
  readonly e2e_pubkey: string;
  readonly witness: string;
  readonly instance: string;
  readonly epoch: number;
  readonly expires_at: number;
  readonly signing_pubkey: string;
  readonly signature: string;
}

export interface VerifyE2eKeyOptions {
  readonly expectedWitness?: string;
  readonly expectedSigningPubkey?: string;
  readonly nowSeconds?: number;
  readonly checkExpiry?: boolean;
  readonly maxHorizonSeconds?: number;
}

export type VerifyE2eKeyResult =
  | { readonly ok: true; readonly e2ePublicKey: Uint8Array; readonly announcement: EngineE2eKeyAnnouncement }
  | { readonly ok: false; readonly reason: string };

export function encodeKeyAnnouncementMessage(
  witnessHex: string,
  e2ePubkeyHex: string,
  instanceHex: string,
  epoch: number | bigint,
  expiresAt: number | bigint,
): Uint8Array {
  if (!isLowerHex(witnessHex, 64) || !isLowerHex(e2ePubkeyHex, 64) || !isLowerHex(instanceHex, 32)) {
    throw new E2eV4Error('InvalidHex');
  }
  const chunks: Uint8Array[] = [];
  appendLengthPrefixedField(chunks, E2E_V4_KEY_DOMAIN);
  appendLengthPrefixedField(chunks, witnessHex);
  appendLengthPrefixedField(chunks, e2ePubkeyHex);
  appendLengthPrefixedField(chunks, instanceHex);
  appendLengthPrefixedField(chunks, encodeU64LE(epoch));
  appendLengthPrefixedField(chunks, encodeU64LE(expiresAt));
  const out = Buffer.concat(chunks);
  if (out.byteLength !== E2E_V4_KEY_MSG_LEN) throw new E2eV4Error('InvalidFieldLength');
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

export function signEngineE2eKeyAnnouncement(
  signer: WitnessKeyPair | KeyObject,
  params: Omit<EngineE2eKeyAnnouncement, 'version' | 'signing_pubkey' | 'signature'>,
  signingPubkeyHex?: string,
): EngineE2eKeyAnnouncement {
  const key = 'privateKey' in signer ? signer.privateKey : signer;
  const pubHex = signingPubkeyHex ?? ('publicKeyHex' in signer ? signer.publicKeyHex : '');
  if (!isLowerHex(pubHex, 130)) throw new E2eV4Error('InvalidPublicKey');
  const msg = encodeKeyAnnouncementMessage(
    params.witness, params.e2e_pubkey, params.instance, params.epoch, params.expires_at,
  );
  const sig = cryptoSign('sha256', msg, { key, dsaEncoding: 'ieee-p1363' });
  return {
    version: E2E_V4_PROTOCOL_VERSION,
    e2e_pubkey: params.e2e_pubkey,
    witness: params.witness,
    instance: params.instance,
    epoch: params.epoch,
    expires_at: params.expires_at,
    signing_pubkey: pubHex,
    signature: sig.toString('hex'),
  };
}

export function verifyEngineE2eKeyAnnouncement(
  raw: unknown,
  opts: VerifyE2eKeyOptions = {},
): VerifyE2eKeyResult {
  const fail = (reason: string): VerifyE2eKeyResult => ({ ok: false, reason });
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return fail('Invalid announcement object');
  const o = raw as Record<string, unknown>;
  const get = (k: string): unknown => (Object.hasOwn(o, k) ? o[k] : undefined);
  const version = get('version');
  const e2ePub = get('e2e_pubkey');
  const witness = get('witness');
  const instance = get('instance');
  const epoch = get('epoch');
  const expiresAt = get('expires_at');
  const signingPub = get('signing_pubkey');
  const signature = get('signature');
  if (version !== E2E_V4_PROTOCOL_VERSION) return fail('Unsupported E2E key version');
  if (typeof e2ePub !== 'string' || !isLowerHex(e2ePub, 64)) return fail('Invalid e2e_pubkey');
  if (typeof witness !== 'string' || !isLowerHex(witness, 64)) return fail('Invalid witness hex');
  if (typeof instance !== 'string' || !isLowerHex(instance, 32)) return fail('Invalid instance hex');
  if (typeof epoch !== 'number' || !Number.isSafeInteger(epoch) || epoch < 0) return fail('Invalid epoch');
  if (typeof expiresAt !== 'number' || !Number.isSafeInteger(expiresAt) || expiresAt < 0) return fail('Invalid expires_at');
  if (typeof signingPub !== 'string' || !isLowerHex(signingPub, 130)) return fail('Invalid signing_pubkey');
  if (typeof signature !== 'string' || !isLowerHex(signature, 128)) return fail('Invalid signature hex');
  if (opts.expectedWitness !== undefined && witness !== opts.expectedWitness) return fail('Witness mismatch');
  if (opts.expectedSigningPubkey !== undefined && signingPub !== opts.expectedSigningPubkey) return fail('Signing pubkey mismatch');
  if (opts.checkExpiry !== false) {
    const now = opts.nowSeconds ?? Math.floor(Date.now() / 1000);
    if (expiresAt <= now) return fail('E2E key announcement expired');
    const maxHorizon = opts.maxHorizonSeconds ?? E2E_V4_MAX_KEY_HORIZON_S;
    if (!Number.isFinite(maxHorizon) || maxHorizon <= 0 || expiresAt > now + maxHorizon) {
      return fail('E2E key announcement expires_at exceeds maximum horizon');
    }
  }
  const e2eBytes = new Uint8Array(Buffer.from(e2ePub, 'hex'));
  if (isLowOrderX25519PublicKey(e2eBytes)) return fail('Low-order X25519 public key');
  try {
    const pubKeyObj = parseP256PublicKey(signingPub);
    const msg = encodeKeyAnnouncementMessage(witness, e2ePub, instance, epoch, expiresAt);
    const valid = cryptoVerify('sha256', msg, { key: pubKeyObj, dsaEncoding: 'ieee-p1363' }, Buffer.from(signature, 'hex'));
    if (!valid) return fail('Invalid P-256 signature');
  } catch {
    return fail('Signature verification error');
  }
  return {
    ok: true,
    e2ePublicKey: e2eBytes,
    announcement: {
      version: E2E_V4_PROTOCOL_VERSION,
      e2e_pubkey: e2ePub,
      witness,
      instance,
      epoch,
      expires_at: expiresAt,
      signing_pubkey: signingPub,
      signature,
    },
  };
}
