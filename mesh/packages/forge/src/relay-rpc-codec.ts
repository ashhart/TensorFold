import { isLowerHex, safeHeaders } from '@tensorfold/core';
import type { UnblindedVoucher } from '@tensorfold/privacy';
import { ForgeTransportError, parseJsonObjectStrict } from './http-transport-io.js';
import { ForgeError, isForbiddenKey, secureZero } from './types.js';

const MAX_RELAY_RPC_META_BYTES = 64 * 1024;
const FORBIDDEN_TUNNEL_PATH_RE = /[\x00-\x20\x7f?#%\\]/;
const UTF8_ENCODER = new TextEncoder();
const VOUCHER_KEYS = new Set(['tokenHex', 'tierId', 'epoch', 'signatureHex']);

export interface RelayRpcRequest {
  readonly method: 'GET' | 'POST';
  readonly path: string;
  readonly headers: Record<string, string>;
  readonly body: Uint8Array;
}

export interface RelayRpcResponse {
  readonly status: number;
  readonly contentType: string;
  readonly headers?: Record<string, string>;
  readonly body: Uint8Array;
}

function parseRelayHeaders(rawHeaders: unknown, label: string): Record<string, string> {
  if (rawHeaders === undefined) return Object.create(null) as Record<string, string>;
  if (rawHeaders === null || typeof rawHeaders !== 'object' || Array.isArray(rawHeaders)) {
    throw new ForgeTransportError('RelayError', `${label} must be a plain object`);
  }
  const proto = Object.getPrototypeOf(rawHeaders);
  if (proto !== Object.prototype && proto !== null) {
    throw new ForgeTransportError('RelayError', `${label} must be a plain object`);
  }
  const hRec = rawHeaders as Record<string, unknown>;
  for (const k of Object.keys(hRec)) {
    if (isForbiddenKey(k) || typeof hRec[k] !== 'string') {
      throw new ForgeTransportError('RelayError', `Invalid ${label} entry`);
    }
  }
  return safeHeaders(hRec as Record<string, string>);
}

export function encodeRelayRpcRequest(req: RelayRpcRequest): Uint8Array {
  const meta = UTF8_ENCODER.encode(
    JSON.stringify({ method: req.method, path: req.path, headers: safeHeaders(req.headers) }),
  );
  try {
    if (meta.byteLength > MAX_RELAY_RPC_META_BYTES) {
      throw new ForgeTransportError('PayloadTooLarge', 'Relay RPC metadata too large');
    }
    const out = new Uint8Array(4 + meta.byteLength + req.body.byteLength);
    new DataView(out.buffer).setUint32(0, meta.byteLength, false);
    out.set(meta, 4);
    out.set(req.body, 4 + meta.byteLength);
    return out;
  } finally {
    secureZero(meta);
  }
}

export function decodeRelayRpcRequest(raw: Uint8Array): RelayRpcRequest {
  if (raw.byteLength < 6) throw new ForgeTransportError('RelayError', 'Truncated relay RPC request');
  const metaLen = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(0, false);
  if (metaLen < 2 || metaLen > MAX_RELAY_RPC_META_BYTES || 4 + metaLen > raw.byteLength) {
    throw new ForgeTransportError('RelayError', 'Malformed relay RPC metadata length');
  }
  let parsed: Record<string, unknown>;
  try {
    parsed = parseJsonObjectStrict(raw.subarray(4, 4 + metaLen));
  } catch {
    throw new ForgeTransportError('RelayError', 'Malformed relay RPC metadata JSON');
  }
  const method = parsed.method;
  const path = parsed.path;
  if (method !== 'GET' && method !== 'POST') {
    throw new ForgeTransportError('RelayError', 'Unsupported tunneled HTTP method');
  }
  if (
    typeof path !== 'string' ||
    !path.startsWith('/v1/forge/') ||
    path === '/v1/forge/relay' ||
    path.includes('..') ||
    FORBIDDEN_TUNNEL_PATH_RE.test(path)
  ) {
    throw new ForgeTransportError('RelayError', 'Forbidden tunneled Forge path');
  }
  const headers = parseRelayHeaders(parsed.headers, 'Relay RPC headers');
  const bodyLen = raw.byteLength - (4 + metaLen);
  if (method === 'GET' && bodyLen > 0) {
    throw new ForgeTransportError('RelayError', 'GET relay RPC request must not include a body');
  }
  return { method, path, headers, body: raw.slice(4 + metaLen) };
}

export function encodeRelayRpcResponse(resp: RelayRpcResponse): Uint8Array {
  const metaObj: Record<string, unknown> = { status: resp.status, contentType: resp.contentType };
  if (resp.headers && Object.keys(resp.headers).length > 0) {
    metaObj.headers = safeHeaders(resp.headers);
  }
  const meta = UTF8_ENCODER.encode(JSON.stringify(metaObj));
  try {
    if (meta.byteLength > MAX_RELAY_RPC_META_BYTES) {
      throw new ForgeTransportError('PayloadTooLarge', 'Relay RPC response metadata too large');
    }
    const out = new Uint8Array(4 + meta.byteLength + resp.body.byteLength);
    new DataView(out.buffer).setUint32(0, meta.byteLength, false);
    out.set(meta, 4);
    out.set(resp.body, 4 + meta.byteLength);
    return out;
  } finally {
    secureZero(meta);
  }
}

export function decodeRelayRpcResponse(raw: Uint8Array): RelayRpcResponse {
  if (raw.byteLength < 6) throw new ForgeTransportError('RelayError', 'Truncated relay RPC response');
  const metaLen = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(0, false);
  if (metaLen < 2 || metaLen > MAX_RELAY_RPC_META_BYTES || 4 + metaLen > raw.byteLength) {
    throw new ForgeTransportError('RelayError', 'Malformed relay RPC response header');
  }
  let parsed: Record<string, unknown>;
  try {
    parsed = parseJsonObjectStrict(raw.subarray(4, 4 + metaLen));
  } catch {
    throw new ForgeTransportError('RelayError', 'Malformed relay RPC response JSON');
  }
  const status = parsed.status;
  const contentType = parsed.contentType;
  if (
    typeof status !== 'number' ||
    !Number.isInteger(status) ||
    status < 100 ||
    status > 599 ||
    typeof contentType !== 'string' ||
    /[\x00-\x1f\x7f]/.test(contentType)
  ) {
    throw new ForgeTransportError('RelayError', 'Malformed relay RPC response status');
  }
  const headers = parsed.headers !== undefined
    ? parseRelayHeaders(parsed.headers, 'Relay RPC response headers')
    : undefined;
  return {
    status,
    contentType,
    ...(headers !== undefined ? { headers } : {}),
    body: raw.slice(4 + metaLen),
  };
}

export function serializeVoucherForJson(v: UnblindedVoucher): Record<string, unknown> {
  return {
    tokenHex: Buffer.from(v.token).toString('hex'),
    tierId: v.tierId,
    epoch: v.epoch,
    signatureHex: v.signature.toString(16),
  };
}

export function deserializeVoucherFromJson(raw: unknown): UnblindedVoucher {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ForgeError('InvalidInput', 'Invalid voucher payload');
  }
  const proto = Object.getPrototypeOf(raw);
  if (proto !== Object.prototype && proto !== null) {
    throw new ForgeError('InvalidInput', 'Voucher payload must be a plain object');
  }
  const r = raw as Record<string, unknown>;
  for (const k of Object.keys(r)) {
    if (isForbiddenKey(k)) throw new ForgeError('PrototypePollution', `Forbidden voucher key: ${k}`);
    if (!VOUCHER_KEYS.has(k)) throw new ForgeError('InvalidInput', `Unexpected voucher field: ${k}`);
  }
  if (typeof r.tokenHex !== 'string' || !isLowerHex(r.tokenHex, 64)) {
    throw new ForgeError('InvalidInput', 'Invalid voucher tokenHex');
  }
  if (
    typeof r.tierId !== 'string' ||
    r.tierId.length === 0 ||
    r.tierId.length > 64 ||
    /[\x00-\x1f\x7f]/.test(r.tierId)
  ) {
    throw new ForgeError('InvalidInput', 'Invalid voucher tierId');
  }
  if (typeof r.epoch !== 'number' || !Number.isSafeInteger(r.epoch) || r.epoch < 0 || r.epoch > 0xffffffff) {
    throw new ForgeError('InvalidInput', 'Invalid voucher epoch');
  }
  if (
    typeof r.signatureHex !== 'string' ||
    r.signatureHex.length < 1 ||
    r.signatureHex.length > 1024 ||
    !isLowerHex(r.signatureHex)
  ) {
    throw new ForgeError('InvalidInput', 'Invalid voucher signatureHex');
  }
  const signature = BigInt(`0x${r.signatureHex}`);
  if (signature <= 0n) throw new ForgeError('InvalidInput', 'Voucher signature must be positive');
  return { token: new Uint8Array(Buffer.from(r.tokenHex, 'hex')), tierId: r.tierId, epoch: r.epoch, signature };
}
