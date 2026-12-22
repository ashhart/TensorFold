import type * as http from 'node:http';
import { isLowerHex, safeHeaders, zeroize } from '@tensorfold/core';
import { ServeConfigError, parseJsonStrict } from './config.js';

export type ProxyStreamErrorCode =
  | 'PayloadTooLarge'
  | 'InvalidJson'
  | 'InvalidHeaders'
  | 'invalid_witness_affinity'
  | 'Aborted'
  | 'RequestTimeout'
  | 'UpstreamRedirect'
  | 'UpstreamError'
  | 'ResponseTooLarge';

export class ProxyStreamError extends Error {
  readonly code: ProxyStreamErrorCode;
  readonly statusCode: number;
  constructor(code: ProxyStreamErrorCode, statusCode: number, message: string) {
    super(message);
    this.name = 'ProxyStreamError';
    this.code = code;
    this.statusCode = statusCode;
  }
}

export interface BoundedJsonBody {
  readonly rawBody: Buffer;
  readonly json: Record<string, unknown>;
}

export interface E2eAffinityHeaders {
  readonly backendId?: string;
  readonly witnessDigest?: string;
  readonly instanceId?: string;
}

export const MODEL_QUERY_RE = /^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,191}$/;
const BACKEND_ID_HDR_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

export function isSafeModelId(model: string): boolean {
  if (!MODEL_QUERY_RE.test(model) || model.includes('..')) return false;
  for (const seg of model.split('/')) {
    if (seg.length === 0 || seg === '.' || seg === '..') return false;
  }
  return true;
}

export const E2E_PASSTHROUGH_REQUEST_HEADERS = [
  'x-tensorfold-e2e-v4',
  'x-tensorfold-buyer-epk',
  'x-tensorfold-response-salt',
  'x-tensorfold-model',
] as const;

export function writeJson(
  res: http.ServerResponse,
  statusCode: number,
  payload: unknown,
  extraHeaders?: Record<string, string>,
): void {
  if (res.writableEnded || res.destroyed) return;
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': String(body.byteLength),
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
    ...extraHeaders,
  });
  res.end(body);
}

export function writeJsonError(
  res: http.ServerResponse,
  statusCode: number,
  code: string,
  message: string,
  extraHeaders?: Record<string, string>,
): void {
  writeJson(res, statusCode, { error: { message, type: 'tensorfold_serve_error', code } }, extraHeaders);
}

export function extractE2eRequestHeaders(headers: http.IncomingHttpHeaders): Record<string, string> {
  const out: Record<string, string> = Object.create(null);
  for (const name of E2E_PASSTHROUGH_REQUEST_HEADERS) {
    const val = headers[name];
    if (val === undefined) continue;
    if (Array.isArray(val) || typeof val !== 'string' || val.trim().length === 0 || val.length > 512 || /[\x00-\x1f\x7f]/.test(val)) {
      throw new ProxyStreamError('InvalidHeaders', 400, `Invalid ${name} header`);
    }
    const trimmed = val.trim();
    if (name === 'x-tensorfold-model' && !isSafeModelId(trimmed)) {
      throw new ProxyStreamError('InvalidHeaders', 400, 'Invalid x-tensorfold-model header');
    }
    out[name] = trimmed;
  }
  return safeHeaders(out);
}

function parseHexHeaderValue(raw: string | string[] | undefined, name: string, len: number): string | undefined {
  if (raw === undefined) return undefined;
  if (Array.isArray(raw) || typeof raw !== 'string' || !isLowerHex(raw.trim(), len)) {
    throw new ProxyStreamError('invalid_witness_affinity', 400, `Invalid ${name} header`);
  }
  return raw.trim();
}

export function extractAffinityHeaders(headers: http.IncomingHttpHeaders): E2eAffinityHeaders {
  const rawId = headers['x-tensorfold-backend-id'];
  let backendId: string | undefined;
  if (rawId !== undefined) {
    if (Array.isArray(rawId) || typeof rawId !== 'string' || !BACKEND_ID_HDR_RE.test(rawId.trim())) {
      throw new ProxyStreamError('InvalidHeaders', 400, 'Invalid x-tensorfold-backend-id header');
    }
    backendId = rawId.trim();
  }
  const hWitness = parseHexHeaderValue(headers['x-tensorfold-witness'], 'x-tensorfold-witness', 64);
  const hDigest = parseHexHeaderValue(headers['x-tensorfold-witness-digest'], 'x-tensorfold-witness-digest', 64);
  if (hWitness !== undefined && hDigest !== undefined && hWitness !== hDigest) {
    throw new ProxyStreamError('invalid_witness_affinity', 400, 'Conflicting witness affinity headers');
  }
  const instanceId = parseHexHeaderValue(headers['x-tensorfold-instance'], 'x-tensorfold-instance', 32);
  return { backendId, witnessDigest: hWitness ?? hDigest, instanceId };
}

export async function readBoundedRawBody(
  req: http.IncomingMessage,
  maxBytes: number,
  signal?: AbortSignal,
  timeoutMs?: number,
): Promise<Buffer> {
  const contentLengthRaw = req.headers['content-length'];
  if (contentLengthRaw !== undefined) {
    if (Array.isArray(contentLengthRaw) || !/^\d+$/.test(contentLengthRaw.trim())) {
      throw new ProxyStreamError('InvalidHeaders', 400, 'Invalid Content-Length header');
    }
    const declared = Number(contentLengthRaw.trim());
    if (!Number.isSafeInteger(declared) || declared > maxBytes) {
      throw new ProxyStreamError('PayloadTooLarge', 413, 'Request payload exceeds maximum allowed size');
    }
  }
  if (signal?.aborted || req.aborted) {
    if (!req.destroyed) req.destroy();
    throw new ProxyStreamError('Aborted', 499, 'Client aborted request');
  }
  if (req.readableEnded) return Buffer.alloc(0);

  return new Promise<Buffer>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const zeroChunks = (): void => {
      for (const c of chunks) zeroize(c);
      chunks.length = 0;
    };
    const cleanup = (): void => {
      if (timer !== undefined) { clearTimeout(timer); timer = undefined; }
      req.removeListener('data', onData);
      req.removeListener('end', onEnd);
      req.removeListener('error', onError);
      req.removeListener('aborted', onReqAborted);
      req.removeListener('close', onClose);
      signal?.removeEventListener('abort', onAbort);
    };
    const fail = (err: ProxyStreamError, destroyReq: boolean): void => {
      if (settled) return;
      settled = true;
      cleanup();
      zeroChunks();
      if (destroyReq && !req.destroyed) req.destroy();
      reject(err);
    };
    const onData = (chunk: Buffer | string): void => {
      if (settled) return;
      if (signal?.aborted) { fail(new ProxyStreamError('Aborted', 499, 'Client aborted request'), true); return; }
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      total += buf.byteLength;
      if (total > maxBytes) {
        zeroize(buf);
        req.pause();
        fail(new ProxyStreamError('PayloadTooLarge', 413, 'Request payload exceeds maximum allowed size'), false);
        return;
      }
      chunks.push(buf);
    };
    const onEnd = (): void => {
      if (settled) return;
      settled = true;
      cleanup();
      const combined = Buffer.concat(chunks, total);
      zeroChunks();
      resolve(combined);
    };
    const onAbort = (): void => fail(new ProxyStreamError('Aborted', 499, 'Client aborted request'), true);
    const onReqAborted = (): void => fail(new ProxyStreamError('Aborted', 499, 'Client aborted request'), false);
    const onError = (): void => fail(new ProxyStreamError('Aborted', 499, 'Request stream error'), false);
    const onClose = (): void => { if (!settled) fail(new ProxyStreamError('Aborted', 499, 'Client aborted request'), false); };

    if (timeoutMs !== undefined && Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => fail(new ProxyStreamError('RequestTimeout', 408, 'Request body read timed out'), true), timeoutMs);
      timer.unref();
    }
    signal?.addEventListener('abort', onAbort, { once: true });
    req.on('data', onData);
    req.once('end', onEnd);
    req.once('error', onError);
    req.once('aborted', onReqAborted);
    req.once('close', onClose);
  });
}

export function parseJsonBodyBuffer(rawBody: Buffer): Record<string, unknown> {
  if (rawBody.byteLength === 0) {
    throw new ProxyStreamError('InvalidJson', 400, 'Request body must be a JSON object');
  }
  let parsed: unknown;
  try {
    parsed = parseJsonStrict(rawBody.toString('utf8'), 'request body');
  } catch (err) {
    const msg =
      err instanceof ServeConfigError && err.code === 'PrototypePollution'
        ? 'Forbidden key in JSON request body'
        : 'Malformed JSON request body';
    throw new ProxyStreamError('InvalidJson', 400, msg);
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new ProxyStreamError('InvalidJson', 400, 'Request body must be a JSON object');
  }
  return parsed as Record<string, unknown>;
}

export async function readBoundedJsonBody(
  req: http.IncomingMessage,
  maxBytes: number,
  signal?: AbortSignal,
  timeoutMs?: number,
): Promise<BoundedJsonBody> {
  const rawBody = await readBoundedRawBody(req, maxBytes, signal, timeoutMs);
  try {
    return { rawBody, json: parseJsonBodyBuffer(rawBody) };
  } catch (err) {
    zeroize(rawBody);
    throw err;
  }
}
