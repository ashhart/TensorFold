import * as http from 'node:http';
import * as https from 'node:https';
import type { LookupFunction } from 'node:net';
import {
  BlockedAddressError,
  safeHeaders,
  sanitizeErrorMessage,
  stripHostBrackets,
} from '@tensorfold/core';
import type { OriginRangeRequest } from './segment-http.js';
import { ForgeError, cancelBodyQuietly, secureZero } from './types.js';

const CONTENT_RANGE_RE = /^bytes (\d+)-(\d+)\/(\d+|\*)$/;
const STRICT_UINT_RE = /^\d+$/;
export const BLOCKED_ORIGIN_MSG = 'Origin address blocked by egress policy';

export function raceSegmentWithAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(new ForgeError('Timeout', 'Segment fetch aborted or timed out'));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(new ForgeError('Timeout', 'Segment fetch aborted or timed out'));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (val) => { signal.removeEventListener('abort', onAbort); resolve(val); },
      (err: unknown) => { signal.removeEventListener('abort', onAbort); reject(err); },
    );
  });
}

function validateResponseMeta(
  status: number,
  contentRange: string | null,
  contentLength: string | null,
  req: OriginRangeRequest,
  expectedLen: number,
): void {
  if (status >= 300 && status < 400) {
    throw new ForgeError('BlockedOrigin', 'Origin redirect rejected');
  }
  const fullFileOk = status === 200 && req.start === 0 && expectedLen === req.totalBytes;
  if (status !== 206 && !fullFileOk) {
    throw new ForgeError('SegmentFetchFailed', `Unexpected HTTP status ${status}`);
  }
  if (status === 206 && contentRange !== null) {
    const m = CONTENT_RANGE_RE.exec(contentRange.trim());
    if (
      !m || Number(m[1]) !== req.start || Number(m[2]) !== req.endInclusive ||
      (m[3] !== '*' && Number(m[3]) !== req.totalBytes)
    ) {
      throw new ForgeError('SegmentFetchFailed', 'Origin Content-Range mismatch');
    }
  }
  if (contentLength !== null) {
    const trimmed = contentLength.trim();
    if (!STRICT_UINT_RE.test(trimmed)) {
      throw new ForgeError('SegmentFetchFailed', 'Malformed Content-Length header');
    }
    const cl = Number(trimmed);
    if (!Number.isSafeInteger(cl) || cl !== expectedLen) {
      throw new ForgeError(cl > expectedLen ? 'ResponseTooLarge' : 'SegmentFetchFailed', 'Content-Length mismatch');
    }
  }
}

function headerSingleString(val: string | string[] | undefined): string | null {
  if (val === undefined) return null;
  if (Array.isArray(val)) return val.length === 1 ? val[0]! : '';
  return val;
}

export function fetchViaPinnedNodeHttp(
  parsed: URL,
  req: OriginRangeRequest,
  expectedLen: number,
  pinnedLookup: LookupFunction | undefined,
  signal: AbortSignal,
  isTimedOut: () => boolean,
): Promise<Uint8Array> {
  if (signal.aborted) return Promise.reject(new ForgeError('Timeout', 'Segment fetch aborted or timed out'));
  const transport = parsed.protocol === 'https:' ? https : http;
  const hostname = stripHostBrackets(parsed.hostname);
  return new Promise<Uint8Array>((resolve, reject) => {
    let settled = false;
    let buf: Uint8Array | null = null;
    const finish = (err: Error | null, data?: Uint8Array): void => {
      if (settled) return;
      settled = true;
      signal.removeEventListener('abort', onAbort);
      if (err) {
        if (buf) secureZero(buf);
        reject(err);
      } else {
        resolve(data!);
      }
    };
    const httpReq = transport.request(
      {
        protocol: parsed.protocol,
        hostname,
        port: parsed.port || undefined,
        path: `${parsed.pathname}${parsed.search}`,
        method: 'GET',
        headers: safeHeaders({ range: `bytes=${req.start}-${req.endInclusive}` }),
        agent: false,
        ...(pinnedLookup ? { lookup: pinnedLookup } : {}),
      },
      (res) => {
        const status = res.statusCode ?? 0;
        try {
          validateResponseMeta(
            status,
            headerSingleString(res.headers['content-range']),
            headerSingleString(res.headers['content-length']),
            req,
            expectedLen,
          );
        } catch (err) {
          res.destroy();
          finish(err instanceof ForgeError ? err : new ForgeError('SegmentFetchFailed', sanitizeErrorMessage(err)));
          return;
        }
        buf = new Uint8Array(expectedLen);
        let written = 0;
        res.on('data', (chunk: Buffer | string) => {
          const b = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          try {
            if (written + b.byteLength > expectedLen) {
              res.destroy();
              finish(new ForgeError('ResponseTooLarge', 'Origin body exceeded exact segment length'));
              return;
            }
            buf!.set(b, written);
            written += b.byteLength;
          } finally {
            secureZero(b);
          }
        });
        res.on('end', () => {
          if (written !== expectedLen) {
            finish(new ForgeError('SegmentFetchFailed', 'Origin response truncated'));
            return;
          }
          finish(null, buf!);
        });
        res.on('close', () => {
          if (!res.complete) {
            finish(isTimedOut() || signal.aborted
              ? new ForgeError('Timeout', 'Segment fetch aborted or timed out')
              : new ForgeError('SegmentFetchFailed', 'Origin response truncated'));
          }
        });
        res.on('error', (err) => {
          finish(isTimedOut() || signal.aborted
            ? new ForgeError('Timeout', 'Segment fetch aborted or timed out')
            : new ForgeError('SegmentFetchFailed', sanitizeErrorMessage(err)));
        });
      },
    );
    const onAbort = (): void => { httpReq.destroy(); finish(new ForgeError('Timeout', 'Segment fetch aborted or timed out')); };
    signal.addEventListener('abort', onAbort, { once: true });
    httpReq.on('error', (err) => {
      if (isTimedOut() || signal.aborted) { finish(new ForgeError('Timeout', 'Segment fetch aborted or timed out')); return; }
      if (err instanceof ForgeError) { finish(err); return; }
      if (err instanceof BlockedAddressError || (err as NodeJS.ErrnoException)?.code === 'ERR_PINNED_LOOKUP_REJECTED') {
        finish(new ForgeError('BlockedOrigin', BLOCKED_ORIGIN_MSG));
        return;
      }
      finish(new ForgeError('SegmentFetchFailed', sanitizeErrorMessage(err)));
    });
    httpReq.end();
  });
}

export async function fetchViaCustomFetch(
  parsed: URL,
  req: OriginRangeRequest,
  expectedLen: number,
  signal: AbortSignal,
  isTimedOut: () => boolean,
): Promise<Uint8Array> {
  const res = await raceSegmentWithAbort(
    req.fetchImpl!(parsed.toString(), {
      method: 'GET',
      headers: safeHeaders({ range: `bytes=${req.start}-${req.endInclusive}` }),
      redirect: 'error',
      credentials: 'omit',
      signal,
    }),
    signal,
  );
  try {
    validateResponseMeta(
      res.status,
      res.headers.get('content-range'),
      res.headers.get('content-length'),
      req,
      expectedLen,
    );
  } catch (err) {
    cancelBodyQuietly(res.body);
    throw err;
  }
  if (!res.body) throw new ForgeError('SegmentFetchFailed', 'Origin response missing body stream');

  const reader = res.body.getReader();
  const buf = new Uint8Array(expectedLen);
  let written = 0;
  let cancelled = false;
  const cancelOnce = (): void => { if (!cancelled) { cancelled = true; cancelBodyQuietly(reader); } };
  try {
    while (true) {
      const { done, value } = await raceSegmentWithAbort(reader.read(), signal);
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      try {
        if (written + value.byteLength > expectedLen) {
          cancelOnce();
          throw new ForgeError('ResponseTooLarge', 'Origin body exceeded exact segment length');
        }
        buf.set(value, written);
        written += value.byteLength;
      } finally {
        secureZero(value);
      }
    }
    if (written !== expectedLen) throw new ForgeError('SegmentFetchFailed', 'Origin response truncated');
    return buf;
  } catch (err) {
    cancelOnce();
    secureZero(buf);
    if (err instanceof ForgeError) throw err;
    throw new ForgeError(isTimedOut() || signal.aborted ? 'Timeout' : 'SegmentFetchFailed', sanitizeErrorMessage(err));
  }
}
