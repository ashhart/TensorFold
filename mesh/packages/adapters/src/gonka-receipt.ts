import { createPublicKey, timingSafeEqual, type KeyObject } from 'node:crypto';
import {
  isLowerHex,
  parseJsonStrict,
  parseP256PublicKey,
  signWitnessReceipt,
  verifyWitnessReceipt,
  type WitnessKeyPair,
  type WitnessReceiptFields,
} from '@tensorfold/core';
import { AdapterValidationError } from './header-utils.js';

export const MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN = 4096;

const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/;
const ALIAS_CONFLICT = Symbol('alias_conflict');

export interface GonkaWitnessReceiptPayload {
  readonly witnessHex: string;
  readonly bindingHex: string;
  readonly promptTokens: number;
  readonly completionTokens: number;
  readonly topkLogitSha256: string;
  readonly instanceHex: string;
  readonly epoch: number;
  readonly signatureHex: string;
  readonly pubkeyHex?: string;
}

export interface VerifyGonkaWitnessOptions {
  readonly expectedBodySha256Hex?: string;
  readonly expectedPublicKeyPem?: string;
  readonly expectedPublicKeyHex?: string;
  readonly expectedWitnessDigestHex?: string;
  readonly requirePinnedKey?: boolean;
}

export type GonkaWitnessVerificationResult =
  | {
      readonly ok: true;
      readonly witnessHex: string;
      readonly bindingHex: string;
      readonly pubkeyHex: string;
      readonly receipt: GonkaWitnessReceiptPayload;
    }
  | { readonly ok: false; readonly reason: string };

export type HeaderLookupMap = Readonly<Record<string, string | readonly string[] | undefined>>;

export function createGonkaWitnessReceiptJson(signer: WitnessKeyPair, fields: WitnessReceiptFields): string {
  const promptTokens = Number(fields.promptTokens);
  const completionTokens = Number(fields.completionTokens);
  const epoch = Number(fields.epoch);
  if (!Number.isSafeInteger(promptTokens) || !Number.isSafeInteger(completionTokens) || !Number.isSafeInteger(epoch)) {
    throw new AdapterValidationError('InvalidReceiptField', 'Receipt token counts and epoch must be safe integers');
  }
  const payload: GonkaWitnessReceiptPayload = {
    witnessHex: fields.witnessHex,
    bindingHex: fields.bindingHex,
    promptTokens,
    completionTokens,
    topkLogitSha256: fields.topkLogitSha256,
    instanceHex: fields.instanceHex,
    epoch,
    signatureHex: signWitnessReceipt(signer, fields),
    pubkeyHex: signer.publicKeyHex,
  };
  return JSON.stringify(payload);
}

export function encodeGonkaReceiptHeader(receiptJson: string): string {
  if (typeof receiptJson !== 'string' || receiptJson.length === 0 || receiptJson.includes('\0')) {
    throw new AdapterValidationError('InvalidReceipt', 'witnessReceiptJson must be a non-empty string without NUL');
  }
  const encoded = Buffer.from(receiptJson, 'utf8').toString('base64url');
  if (encoded.length === 0 || encoded.length > MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN || !BASE64URL_RE.test(encoded)) {
    throw new AdapterValidationError(
      'ReceiptTooLarge',
      `Encoded X-Gonka-Witness-Receipt exceeds ${MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN} bytes`,
    );
  }
  return encoded;
}

function getHeaderCI(headers: HeaderLookupMap, lowerName: string): string | null | undefined {
  let found: string | undefined;
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase() !== lowerName) continue;
    const raw = headers[key];
    if (raw === undefined) continue;
    if (found !== undefined || Array.isArray(raw) || typeof raw !== 'string') return null;
    if (CONTROL_CHAR_RE.test(raw) || raw.includes(',')) return null;
    const trimmed = raw.trim();
    if (trimmed.length === 0) return null;
    found = trimmed;
  }
  return found;
}

function pickUniqueOwn(obj: Record<string, unknown>, keys: readonly string[]): unknown {
  let seen = false;
  let result: unknown = undefined;
  for (const k of keys) {
    if (!Object.hasOwn(obj, k)) continue;
    if (seen) return ALIAS_CONFLICT;
    seen = true;
    result = obj[k];
  }
  return result;
}

function parseReceiptObject(raw: unknown): GonkaWitnessReceiptPayload | null {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const proto = Object.getPrototypeOf(raw);
  if (proto !== Object.prototype && proto !== null) return null;
  const o = raw as Record<string, unknown>;
  const witnessHex = pickUniqueOwn(o, ['witnessHex', 'witness_hex', 'witness']);
  const bindingHex = pickUniqueOwn(o, ['bindingHex', 'binding_hex', 'binding']);
  const promptTokens = pickUniqueOwn(o, ['promptTokens', 'prompt_tokens']);
  const completionTokens = pickUniqueOwn(o, ['completionTokens', 'completion_tokens']);
  const topkLogitSha256 = pickUniqueOwn(o, ['topkLogitSha256', 'topk_logit_sha256']);
  const instanceHex = pickUniqueOwn(o, ['instanceHex', 'instance_hex', 'instance']);
  const epoch = pickUniqueOwn(o, ['epoch']);
  const signatureHex = pickUniqueOwn(o, ['signatureHex', 'signature_hex', 'signature', 'sig']);
  const pubkeyHex = pickUniqueOwn(o, ['pubkeyHex', 'pubkey_hex', 'signing_pubkey']);

  if (typeof witnessHex !== 'string' || !isLowerHex(witnessHex, 64)) return null;
  if (typeof bindingHex !== 'string' || !isLowerHex(bindingHex, 64)) return null;
  if (typeof topkLogitSha256 !== 'string' || !isLowerHex(topkLogitSha256, 64)) return null;
  if (typeof instanceHex !== 'string' || !isLowerHex(instanceHex, 32)) return null;
  if (typeof signatureHex !== 'string' || !isLowerHex(signatureHex, 128)) return null;
  if (typeof promptTokens !== 'number' || !Number.isSafeInteger(promptTokens) || promptTokens < 0) return null;
  if (typeof completionTokens !== 'number' || !Number.isSafeInteger(completionTokens) || completionTokens < 0) return null;
  if (typeof epoch !== 'number' || !Number.isSafeInteger(epoch) || epoch < 0) return null;
  if (pubkeyHex !== undefined && (typeof pubkeyHex !== 'string' || !isLowerHex(pubkeyHex, 130))) return null;

  return {
    witnessHex, bindingHex, promptTokens, completionTokens, topkLogitSha256, instanceHex, epoch, signatureHex,
    ...(pubkeyHex !== undefined ? { pubkeyHex } : {}),
  };
}

function equalHexConstantTime(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'hex');
  const bufB = Buffer.from(b, 'hex');
  return bufA.byteLength === bufB.byteLength && timingSafeEqual(bufA, bufB);
}

function verifyPinnedKey(headerKeyObj: KeyObject, pubkeyHeader: string, opts: VerifyGonkaWitnessOptions): string | null {
  if (opts.requirePinnedKey === true && opts.expectedPublicKeyPem === undefined && opts.expectedPublicKeyHex === undefined) {
    return 'Pinned witness public key is required';
  }
  if (opts.expectedPublicKeyPem !== undefined) {
    if (typeof opts.expectedPublicKeyPem !== 'string' || opts.expectedPublicKeyPem.trim().length === 0) {
      return 'Invalid expectedPublicKeyPem';
    }
    let pinnedKey: KeyObject;
    try { pinnedKey = createPublicKey({ key: opts.expectedPublicKeyPem, format: 'pem' }); } catch {
      return 'Invalid expectedPublicKeyPem';
    }
    if (pinnedKey.type !== 'public' || pinnedKey.asymmetricKeyType !== 'ec' || pinnedKey.asymmetricKeyDetails?.namedCurve !== 'prime256v1') {
      return 'expectedPublicKeyPem must be a P-256 public key';
    }
    const headerSpki = headerKeyObj.export({ format: 'der', type: 'spki' });
    const pinnedSpki = pinnedKey.export({ format: 'der', type: 'spki' });
    if (headerSpki.byteLength !== pinnedSpki.byteLength || !timingSafeEqual(headerSpki, pinnedSpki)) {
      return 'X-Gonka-Witness-Pubkey does not match expectedPublicKeyPem';
    }
  }
  if (opts.expectedPublicKeyHex !== undefined) {
    if (!isLowerHex(opts.expectedPublicKeyHex, 130)) return 'Invalid expectedPublicKeyHex';
    try { parseP256PublicKey(opts.expectedPublicKeyHex); } catch { return 'Invalid expectedPublicKeyHex'; }
    if (!equalHexConstantTime(opts.expectedPublicKeyHex, pubkeyHeader)) {
      return 'X-Gonka-Witness-Pubkey does not match expectedPublicKeyHex';
    }
  }
  return null;
}

export function verifyGonkaWitnessHeaders(
  headers: HeaderLookupMap,
  expectedBodySha256HexOrOpts?: string | VerifyGonkaWitnessOptions,
  options?: VerifyGonkaWitnessOptions,
): GonkaWitnessVerificationResult {
  const fail = (reason: string): GonkaWitnessVerificationResult => ({ ok: false, reason });
  if (!headers || typeof headers !== 'object') return fail('Invalid headers');
  const opts: VerifyGonkaWitnessOptions =
    typeof expectedBodySha256HexOrOpts === 'string'
      ? { ...options, expectedBodySha256Hex: expectedBodySha256HexOrOpts }
      : { ...(expectedBodySha256HexOrOpts ?? {}), ...(options ?? {}) };

  const encodedReceipt = getHeaderCI(headers, 'x-gonka-witness-receipt');
  if (!encodedReceipt) return fail('Missing or malformed X-Gonka-Witness-Receipt header');
  if (encodedReceipt.length > MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN || !BASE64URL_RE.test(encodedReceipt)) {
    return fail('Invalid base64url encoding or size for X-Gonka-Witness-Receipt');
  }
  const pubkeyHeader = getHeaderCI(headers, 'x-gonka-witness-pubkey');
  if (!pubkeyHeader || !isLowerHex(pubkeyHeader, 130)) return fail('Missing or invalid X-Gonka-Witness-Pubkey header');
  let headerKeyObj: KeyObject;
  try { headerKeyObj = parseP256PublicKey(pubkeyHeader); } catch { return fail('Invalid P-256 X-Gonka-Witness-Pubkey'); }
  const digestHeader = getHeaderCI(headers, 'x-gonka-witness-digest');
  if (!digestHeader || !isLowerHex(digestHeader, 64)) return fail('Missing or invalid X-Gonka-Witness-Digest header');
  const pinErr = verifyPinnedKey(headerKeyObj, pubkeyHeader, opts);
  if (pinErr !== null) return fail(pinErr);
  if (opts.expectedWitnessDigestHex !== undefined) {
    if (!isLowerHex(opts.expectedWitnessDigestHex, 64)) return fail('Invalid expectedWitnessDigestHex');
    if (!equalHexConstantTime(opts.expectedWitnessDigestHex, digestHeader)) {
      return fail('X-Gonka-Witness-Digest does not match expectedWitnessDigestHex');
    }
  }
  if (opts.expectedBodySha256Hex !== undefined && !isLowerHex(opts.expectedBodySha256Hex, 64)) {
    return fail('Invalid expectedBodySha256Hex');
  }
  let parsedRaw: unknown;
  try { parsedRaw = parseJsonStrict(Buffer.from(encodedReceipt, 'base64url').toString('utf8')); } catch {
    return fail('Malformed JSON inside X-Gonka-Witness-Receipt');
  }
  const receipt = parseReceiptObject(parsedRaw);
  if (!receipt) return fail('Invalid witness receipt payload fields');
  if (receipt.pubkeyHex !== undefined && !equalHexConstantTime(receipt.pubkeyHex, pubkeyHeader)) {
    return fail('Receipt pubkeyHex does not match X-Gonka-Witness-Pubkey');
  }
  if (!equalHexConstantTime(digestHeader, receipt.witnessHex)) {
    return fail('X-Gonka-Witness-Digest does not match receipt witnessHex');
  }
  if (opts.expectedBodySha256Hex !== undefined && !equalHexConstantTime(opts.expectedBodySha256Hex, receipt.bindingHex)) {
    return fail('Receipt bindingHex does not match expected body SHA-256');
  }
  const valid = verifyWitnessReceipt(pubkeyHeader, receipt.signatureHex, {
    witnessHex: receipt.witnessHex, bindingHex: receipt.bindingHex,
    promptTokens: receipt.promptTokens, completionTokens: receipt.completionTokens,
    topkLogitSha256: receipt.topkLogitSha256, instanceHex: receipt.instanceHex, epoch: receipt.epoch,
  });
  if (!valid) return fail('P-256 witness receipt signature verification failed');
  return { ok: true, witnessHex: receipt.witnessHex, bindingHex: receipt.bindingHex, pubkeyHex: pubkeyHeader, receipt };
}
