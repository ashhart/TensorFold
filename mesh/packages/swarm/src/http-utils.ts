import { timingSafeEqual } from 'node:crypto';
import type * as http from 'node:http';
import { extractHostHeaderHostname, isLoopbackHost, normalizeHost, zeroize } from '@tensorfold/core';

export function buildAllowedHostSet(allowedHosts?: readonly string[]): ReadonlySet<string> | null {
  return allowedHosts ? new Set(allowedHosts.map(normalizeHost)) : null;
}

export function hasDuplicateHostHeader(req: http.IncomingMessage): boolean {
  if (Array.isArray(req.headers.host)) return true;
  if (!Array.isArray(req.rawHeaders)) return false;
  let count = 0;
  for (let i = 0; i < req.rawHeaders.length; i += 2) {
    if (req.rawHeaders[i]?.toLowerCase() === 'host') {
      count += 1;
      if (count > 1) return true;
    }
  }
  return false;
}

export function isHostAllowed(
  reqOrHost: http.IncomingMessage | string | undefined,
  allowedSet: ReadonlySet<string> | null,
): boolean {
  let hostHeader: string | undefined;
  if (reqOrHost !== undefined && typeof reqOrHost === 'object') {
    if (hasDuplicateHostHeader(reqOrHost)) return false;
    hostHeader = typeof reqOrHost.headers.host === 'string' ? reqOrHost.headers.host : undefined;
  } else {
    hostHeader = reqOrHost;
  }
  const hostname = extractHostHeaderHostname(hostHeader);
  if (hostname === null) return false;
  return allowedSet === null ? isLoopbackHost(hostname) : allowedSet.has(normalizeHost(hostname));
}

export function isBearerAuthorized(authHeader: string | undefined, apiKey: string): boolean {
  if (apiKey.length === 0 || typeof authHeader !== 'string' || !authHeader.startsWith('Bearer ')) return false;
  const provided = Buffer.from(authHeader.slice(7), 'utf8');
  const expected = Buffer.from(apiKey, 'utf8');
  return provided.byteLength === expected.byteLength && timingSafeEqual(provided, expected);
}

export function extractMediaType(contentType: string | undefined): string {
  return (contentType ?? '').split(';')[0]!.trim().toLowerCase();
}

export function sendJsonResponse(
  res: http.ServerResponse,
  status: number,
  payload: unknown,
  extraHeaders?: Record<string, string>,
): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': String(Buffer.byteLength(body, 'utf8')),
    'cache-control': 'no-store',
    ...extraHeaders,
  });
  res.end(body);
}

export function sendJsonResponseAndClose(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  status: number,
  payload: unknown,
  extraHeaders?: Record<string, string>,
): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': String(Buffer.byteLength(body, 'utf8')),
    'cache-control': 'no-store',
    ...extraHeaders,
    connection: 'close',
  });
  const sock = res.socket ?? req.socket;
  res.end(body, () => {
    req.destroy();
    sock?.destroy();
  });
}

export function readBoundedRequestBody(req: http.IncomingMessage, maxBytes: number): Promise<Buffer | 'too_large'> {
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) {
    return Promise.reject(new RangeError('maxBytes must be a positive safe integer'));
  }
  const clRaw = req.headers['content-length'];
  if (clRaw !== undefined) {
    const cl = Number(Array.isArray(clRaw) ? clRaw[0] : clRaw);
    if (!Number.isSafeInteger(cl) || cl < 0 || cl > maxBytes) {
      req.pause();
      return Promise.resolve('too_large');
    }
  }
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    let settled = false;
    const cleanup = (): void => {
      req.removeListener('data', onData);
      req.removeListener('end', onEnd);
      req.removeListener('error', onError);
    };
    const onData = (chunk: Buffer | Uint8Array): void => {
      if (settled) return;
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      total += buf.byteLength;
      if (total > maxBytes) {
        settled = true;
        for (const c of chunks) zeroize(c);
        chunks.length = 0;
        zeroize(buf);
        cleanup();
        req.pause();
        resolve('too_large');
        return;
      }
      chunks.push(buf);
    };
    const onEnd = (): void => {
      if (settled) return;
      settled = true;
      cleanup();
      const merged = Buffer.concat(chunks, total);
      for (const c of chunks) zeroize(c);
      resolve(merged);
    };
    const onError = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanup();
      for (const c of chunks) zeroize(c);
      reject(err);
    };
    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
  });
}
