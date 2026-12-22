import type * as http from 'node:http';
import { safeHeaders, sanitizeErrorMessage } from '@tensorfold/core';
import { ForgeTransportError, type ForgeTransportErrorCode } from './http-transport-io.js';
import { cancelBodyQuietly, secureZero } from './types.js';

const STRICT_UINT_RE = /^\d+$/;

export function zeroizeChunks(chunks: readonly Uint8Array[]): void {
  for (const c of chunks) secureZero(c);
}

export function concatAndZeroizeChunks(chunks: readonly Uint8Array[], total: number): Uint8Array {
  const out = new Uint8Array(total);
  let off = 0;
  try {
    for (const c of chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  } finally {
    zeroizeChunks(chunks);
  }
}

export function parseStrictContentLength(
  raw: string | string[] | null | undefined,
  maxBytes: number,
  invalidCode: ForgeTransportErrorCode = 'HttpError',
  oversizeStatus = 413,
): void {
  if (raw === undefined || raw === null) return;
  if (Array.isArray(raw)) {
    throw new ForgeTransportError(invalidCode, 'Duplicate Content-Length header', 400);
  }
  const trimmed = raw.trim();
  if (!STRICT_UINT_RE.test(trimmed)) {
    throw new ForgeTransportError(invalidCode, 'Invalid Content-Length header', 400);
  }
  const cl = Number(trimmed);
  if (!Number.isSafeInteger(cl) || cl > maxBytes) {
    throw new ForgeTransportError('PayloadTooLarge', `Body exceeds ${maxBytes} bytes`, oversizeStatus);
  }
}

export function raceWithAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(new ForgeTransportError('Timeout', 'Request timed out or aborted', 504));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(new ForgeTransportError('Timeout', 'Request timed out or aborted', 504));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (v) => { signal.removeEventListener('abort', onAbort); resolve(v); },
      (e: unknown) => { signal.removeEventListener('abort', onAbort); reject(e); },
    );
  });
}

export function readIncomingBody(
  req: http.IncomingMessage,
  maxBytes: number,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  if (signal?.aborted) {
    req.pause();
    return Promise.reject(new ForgeTransportError('Timeout', 'Request timed out or aborted', 504));
  }
  try {
    parseStrictContentLength(req.headers['content-length'], maxBytes, 'HttpError', 413);
  } catch (err) {
    req.pause();
    return Promise.reject(err);
  }
  return new Promise<Uint8Array>((resolve, reject) => {
    const chunks: Uint8Array[] = [];
    let total = 0;
    let settled = false;
    const finish = (err: Error | null, data?: Uint8Array): void => {
      if (settled) return;
      settled = true;
      req.removeListener('data', onData);
      req.removeListener('end', onEnd);
      req.removeListener('error', onError);
      req.removeListener('close', onClose);
      if (signal) signal.removeEventListener('abort', onAbort);
      if (err) { zeroizeChunks(chunks); chunks.length = 0; reject(err); } else { resolve(data!); }
    };
    const onAbort = (): void => { req.pause(); finish(new ForgeTransportError('Timeout', 'Request timed out or aborted', 504)); };
    const onData = (chunk: Buffer | string): void => {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      total += buf.byteLength;
      if (total > maxBytes) {
        req.pause();
        secureZero(buf);
        finish(new ForgeTransportError('PayloadTooLarge', `Body exceeds ${maxBytes} bytes`, 413));
        return;
      }
      chunks.push(buf);
    };
    const onEnd = (): void => { const out = concatAndZeroizeChunks(chunks, total); chunks.length = 0; finish(null, out); };
    const onError = (err: Error): void => {
      finish(signal?.aborted
        ? new ForgeTransportError('Timeout', 'Request timed out or aborted', 504)
        : new ForgeTransportError('HttpError', sanitizeErrorMessage(err)));
    };
    const onClose = (): void => {
      if (!req.complete) {
        finish(signal?.aborted
          ? new ForgeTransportError('Timeout', 'Request timed out or aborted', 504)
          : new ForgeTransportError('HttpError', 'Request closed before body completed'));
      }
    };
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
    req.on('close', onClose);
  });
}

export async function readFetchBodyBounded(
  res: Response,
  maxBytes: number,
  signal: AbortSignal,
): Promise<Uint8Array> {
  try {
    parseStrictContentLength(res.headers.get('content-length'), maxBytes, 'InvalidResponse', 413);
  } catch (err) {
    cancelBodyQuietly(res.body);
    throw err;
  }
  if (!res.body) return new Uint8Array(0);
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  let cancelled = false;
  const cancelOnce = (): void => { if (!cancelled) { cancelled = true; cancelBodyQuietly(reader); } };
  try {
    while (true) {
      const { done, value } = await raceWithAbort(reader.read(), signal);
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      if (total + value.byteLength > maxBytes) {
        cancelOnce();
        secureZero(value);
        throw new ForgeTransportError('PayloadTooLarge', `Response body exceeds ${maxBytes} bytes`, 413);
      }
      chunks.push(value);
      total += value.byteLength;
    }
    return concatAndZeroizeChunks(chunks, total);
  } catch (err) {
    cancelOnce();
    zeroizeChunks(chunks);
    if (err instanceof ForgeTransportError) throw err;
    throw new ForgeTransportError(signal.aborted ? 'Timeout' : 'HttpError', sanitizeErrorMessage(err));
  }
}

export function writeResponse(
  res: http.ServerResponse,
  status: number,
  contentType: string,
  body: Uint8Array,
  zeroizeAfterFlush = false,
  extraHeaders?: Record<string, string>,
): void {
  let zeroed = false;
  const zeroOnce = (): void => {
    if (zeroizeAfterFlush && !zeroed) { zeroed = true; secureZero(body); }
  };
  if (res.writableEnded || res.destroyed) { zeroOnce(); return; }
  if (zeroizeAfterFlush) {
    res.once('finish', zeroOnce);
    res.once('close', zeroOnce);
  }
  try {
    res.writeHead(status, safeHeaders({
      ...(extraHeaders ?? {}),
      'content-type': contentType,
      'content-length': String(body.byteLength),
      'cache-control': 'no-store',
      'x-content-type-options': 'nosniff',
      ...(status === 413 ? { connection: 'close' } : {}),
    }));
    res.end(body, () => {
      zeroOnce();
      if (status === 413) res.req?.destroy();
    });
  } catch {
    zeroOnce();
  }
}

export function listenServer(server: http.Server, target: { port: number; host: string } | string): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    const onListen = (): void => { server.removeListener('error', reject); resolve(); };
    if (typeof target === 'string') server.listen(target, onListen);
    else server.listen(target.port, target.host, onListen);
  });
}
