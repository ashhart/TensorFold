import * as http from 'node:http';
import * as https from 'node:https';
import type * as net from 'node:net';
import { safeHeaders, sanitizeErrorMessage, stripHostBrackets } from '@tensorfold/core';
import {
  ForgeTransportError,
  concatAndZeroizeChunks,
  parseStrictContentLength,
  zeroizeChunks,
} from './http-transport-io.js';
import { secureZero } from './types.js';

const JSON_CT = 'application/json; charset=utf-8';

export interface RelayForwardParams {
  readonly targetUrl: string;
  readonly method: 'GET' | 'POST';
  readonly pathOverride?: string;
  readonly headers: Record<string, string>;
  readonly body: Uint8Array;
  readonly maxReplyBytes: number;
  readonly lookup: net.LookupFunction | undefined;
  readonly signal: AbortSignal;
  readonly isTimedOut: () => boolean;
  readonly label: string;
}

export function forwardUpstreamHttp(
  params: RelayForwardParams,
): Promise<{ status: number; contentType: string; body: Uint8Array }> {
  const { targetUrl, method, pathOverride, headers, body, maxReplyBytes, lookup, signal, isTimedOut, label } = params;
  const abortError = (): ForgeTransportError =>
    isTimedOut()
      ? new ForgeTransportError('Timeout', `${label} upstream timed out`, 504)
      : new ForgeTransportError('RelayError', 'Client aborted relay request', 499);
  if (signal.aborted) return Promise.reject(abortError());
  let parsed: URL;
  try { parsed = new URL(targetUrl); } catch { return Promise.reject(new ForgeTransportError('RelayError', `Invalid ${label} target URL`, 400)); }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return Promise.reject(new ForgeTransportError('RelayError', `Invalid ${label} target protocol`, 400));
  }
  if (parsed.port) {
    const p = Number(parsed.port);
    if (!Number.isInteger(p) || p < 1 || p > 65_535) {
      return Promise.reject(new ForgeTransportError('RelayError', `Invalid ${label} target port`, 400));
    }
  }
  const transport = parsed.protocol === 'https:' ? https : http;
  return new Promise((resolve, reject) => {
    let settled = false;
    const chunks: Uint8Array[] = [];
    const done = (err: Error | null, res?: { status: number; contentType: string; body: Uint8Array }): void => {
      if (settled) return;
      settled = true;
      signal.removeEventListener('abort', onAbort);
      if (err) { zeroizeChunks(chunks); chunks.length = 0; reject(err); } else { resolve(res!); }
    };
    const outboundHeaders = safeHeaders(headers);
    delete outboundHeaders['host'];
    delete outboundHeaders['content-length'];
    delete outboundHeaders['transfer-encoding'];
    outboundHeaders['host'] = parsed.host;
    if (method === 'POST') outboundHeaders['content-length'] = String(body.byteLength);
    const req = transport.request(
      {
        protocol: parsed.protocol,
        hostname: stripHostBrackets(parsed.hostname),
        port: parsed.port || undefined,
        path: pathOverride ?? `${parsed.pathname}${parsed.search}`,
        method,
        headers: outboundHeaders,
        agent: false,
        ...(lookup ? { lookup } : {}),
      },
      (res) => {
        const status = res.statusCode ?? 0;
        if (status >= 300 && status < 400) {
          res.destroy();
          done(new ForgeTransportError('RelayError', `${label} redirect ${status} rejected`, 502));
          return;
        }
        if (status < 200 || status > 599 || status === 204 || status === 304) {
          res.destroy();
          done(new ForgeTransportError('RelayError', `Unsupported ${label} status ${status}`, 502));
          return;
        }
        try {
          parseStrictContentLength(res.headers['content-length'], maxReplyBytes, 'RelayError', 502);
        } catch (err) {
          res.destroy();
          done(new ForgeTransportError(
            err instanceof ForgeTransportError ? err.code : 'RelayError',
            `${label} reply Content-Length invalid or too large`, 502,
          ));
          return;
        }
        const contentType = typeof res.headers['content-type'] === 'string' ? res.headers['content-type'] : JSON_CT;
        let total = 0;
        res.on('data', (chunk: Buffer | string) => {
          const b = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          total += b.byteLength;
          if (total > maxReplyBytes) {
            res.destroy();
            secureZero(b);
            done(new ForgeTransportError('PayloadTooLarge', `${label} reply exceeds byte cap`, 502));
            return;
          }
          chunks.push(b);
        });
        res.on('end', () => {
          const out = concatAndZeroizeChunks(chunks, total);
          chunks.length = 0;
          done(null, { status, contentType, body: out });
        });
        res.on('close', () => {
          if (!res.complete) done(signal.aborted ? abortError() : new ForgeTransportError('RelayError', `${label} response truncated`, 502));
        });
        res.on('error', (err) => {
          done(signal.aborted ? abortError() : new ForgeTransportError('RelayError', sanitizeErrorMessage(err), 502));
        });
      },
    );
    const onAbort = (): void => { req.destroy(); done(abortError()); };
    signal.addEventListener('abort', onAbort, { once: true });
    req.on('error', (err) => {
      if (signal.aborted) { done(abortError()); return; }
      done(err instanceof ForgeTransportError ? err : new ForgeTransportError('RelayError', sanitizeErrorMessage(err), 502));
    });
    if (method === 'POST' && body.byteLength > 0) req.write(body);
    req.end();
  });
}
