import type { IncomingHttpHeaders } from 'node:http';
import { isLowerHex } from '@tensorfold/core';
import {
  HashcashError,
  VoucherError,
  type HashcashChallenge,
  type UnblindedVoucher,
} from '@tensorfold/privacy';
import { parseJsonStrict } from './config.js';

const MAX_VOUCHER_HEADER_BYTES = 8192;
const MAX_POW_HEADER_BYTES = 4096;
const LOWER_HEX_RE = /^[0-9a-f]+$/;

export function singleHeader(headers: IncomingHttpHeaders, name: string): string | undefined {
  const val = headers[name];
  if (typeof val === 'string') return val.trim();
  if (Array.isArray(val) && val.length === 1 && typeof val[0] === 'string') return val[0].trim();
  return undefined;
}

function decodeJsonHeader(raw: string, maxBytes: number, label: string): Record<string, unknown> {
  if (raw.length === 0 || Buffer.byteLength(raw, 'utf8') > maxBytes) {
    throw new Error(`${label} header size out of bounds`);
  }
  const text = raw.startsWith('{') ? raw : Buffer.from(raw, 'base64url').toString('utf8');
  if (Buffer.byteLength(text, 'utf8') > maxBytes) {
    throw new Error(`${label} decoded payload too large`);
  }
  const parsed = parseJsonStrict(text, label);
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`${label} payload must be a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

export function encodeVoucherHeader(voucher: UnblindedVoucher): string {
  const payload = {
    token: Buffer.from(voucher.token).toString('hex'),
    tierId: voucher.tierId,
    epoch: voucher.epoch,
    signature: voucher.signature.toString(16),
  };
  return Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
}

export function decodeVoucherHeader(raw: string): UnblindedVoucher {
  const obj = decodeJsonHeader(raw, MAX_VOUCHER_HEADER_BYTES, 'voucher');
  const tokenHex = Object.hasOwn(obj, 'token') ? obj.token : undefined;
  const tierId = Object.hasOwn(obj, 'tierId') ? obj.tierId : undefined;
  const epoch = Object.hasOwn(obj, 'epoch') ? obj.epoch : undefined;
  const sigHex = Object.hasOwn(obj, 'signature') ? obj.signature : undefined;
  if (typeof tokenHex !== 'string' || !isLowerHex(tokenHex, 64)) {
    throw new VoucherError('InvalidVoucher', 'Invalid voucher token hex');
  }
  if (typeof tierId !== 'string' || tierId.length === 0) {
    throw new VoucherError('InvalidTier', 'Invalid voucher tierId');
  }
  if (typeof epoch !== 'number' || !Number.isSafeInteger(epoch) || epoch < 0) {
    throw new VoucherError('InvalidEpoch', 'Invalid voucher epoch');
  }
  if (typeof sigHex !== 'string' || sigHex.length === 0 || sigHex.length > 2048 || !LOWER_HEX_RE.test(sigHex)) {
    throw new VoucherError('InvalidSignature', 'Invalid voucher signature hex');
  }
  return {
    token: new Uint8Array(Buffer.from(tokenHex, 'hex')),
    tierId,
    epoch,
    signature: BigInt(`0x${sigHex}`),
  };
}

export function encodePowHeader(challenge: HashcashChallenge, counter: number): string {
  return Buffer.from(JSON.stringify({ challenge, counter }), 'utf8').toString('base64url');
}

export function decodePowHeader(raw: string): { readonly challenge: HashcashChallenge; readonly counter: number } {
  const obj = decodeJsonHeader(raw, MAX_POW_HEADER_BYTES, 'pow');
  const ch = Object.hasOwn(obj, 'challenge') ? obj.challenge : undefined;
  const counter = Object.hasOwn(obj, 'counter') ? obj.counter : undefined;
  if (ch === null || typeof ch !== 'object' || Array.isArray(ch)) {
    throw new HashcashError('InvalidChallenge', 'Missing PoW challenge object');
  }
  if (typeof counter !== 'number' || !Number.isSafeInteger(counter) || counter < 0) {
    throw new HashcashError('InvalidCounter', 'Invalid PoW counter');
  }
  return { challenge: ch as HashcashChallenge, counter };
}
