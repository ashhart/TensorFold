import * as http from 'node:http';
import * as https from 'node:https';
import {
  BlockedAddressError,
  createGuardedLookup,
  isBlockedHost,
  safeHeaders,
  stripHostBrackets,
  verifyOwnerOnlySocket,
  zeroize,
  type LookupFn,
  type TensorFoldBackend,
} from '@tensorfold/core';
import type { ServeBackendTarget } from './config.js';
import { ProxyStreamError, writeJsonError } from './http-io.js';
import type { HeaderStageState } from './pool.js';

export {
  E2E_PASSTHROUGH_REQUEST_HEADERS,
  ProxyStreamError,
  extractAffinityHeaders,
  extractE2eRequestHeaders,
  parseJsonBodyBuffer,
  readBoundedJsonBody,
  readBoundedRawBody,
  writeJson,
  writeJsonError,
  type BoundedJsonBody,
  type E2eAffinityHeaders,
  type ProxyStreamErrorCode,
} from './http-io.js';

export interface ForwardInferenceOptions {
  readonly target: ServeBackendTarget;
  readonly endpoint: '/v1/chat/completions' | '/v1/completions' | '/v1/responses';
  readonly rawBody: Buffer;
  readonly contentType: string;
  readonly accept?: string;
  readonly e2eHeaders: Readonly<Record<string, string>>;
  readonly backend: TensorFoldBackend;
  readonly backendId?: string;
  readonly witnessDigest: string | null;
  readonly stageState: HeaderStageState;
  readonly timeoutMs: number;
  readonly maxResponseBytes: number;
  readonly clientRes: http.ServerResponse;
  readonly signal: AbortSignal;
  readonly lookup?: LookupFn;
}

export interface ForwardInferenceResult {
  readonly statusCode: number;
  readonly responseBytes: number;
  readonly aborted: boolean;
}

const ALLOWED_UPSTREAM_RESPONSE_HEADERS = [
  'content-type',
  'x-tensorfold-e2e-v4',
  'x-tensorfold-response-salt',
  'x-tensorfold-receipt',
  'x-tensorfold-receipt-sig',
] as const;

function waitForDrainOrAbort(res: http.ServerResponse, signal: AbortSignal): Promise<void> {
  if (signal.aborted || res.destroyed) return Promise.resolve();
  return new Promise<void>((resolve) => {
    const done = (): void => {
      res.removeListener('drain', done);
      res.removeListener('close', done);
      signal.removeEventListener('abort', done);
      resolve();
    };
    res.once('drain', done);
    res.once('close', done);
    signal.addEventListener('abort', done, { once: true });
  });
}

async function openUpstreamRequest(opts: ForwardInferenceOptions): Promise<{
  req: http.ClientRequest;
  res: http.IncomingMessage;
}> {
  if (opts.signal.aborted) throw new ProxyStreamError('Aborted', 499, 'Aborted');
  const rawHeaders: Record<string, string> = {
    'content-type': opts.contentType,
    accept: opts.accept ?? 'text/event-stream, application/json',
    'content-length': String(opts.rawBody.byteLength),
    ...opts.e2eHeaders,
  };
  if (opts.target.apiKey) rawHeaders.authorization = `Bearer ${opts.target.apiKey}`;
  const headers = safeHeaders(rawHeaders);
  let reqOptions: http.RequestOptions;
  let transport: typeof http | typeof https = http;
  if (opts.target.kind === 'unix') {
    await verifyOwnerOnlySocket(opts.target.socketPath!);
    if (opts.signal.aborted) throw new ProxyStreamError('Aborted', 499, 'Aborted');
    reqOptions = {
      socketPath: opts.target.socketPath!,
      path: opts.endpoint,
      method: 'POST',
      headers,
      timeout: opts.timeoutMs,
      agent: false,
    };
  } else {
    const url = new URL(opts.target.baseUrl!);
    const cleanHost = stripHostBrackets(url.hostname);
    if (!opts.target.allowPrivateAddresses && isBlockedHost(cleanHost)) {
      throw new BlockedAddressError(cleanHost, 'Host or literal IP is forbidden');
    }
    transport = url.protocol === 'https:' ? https : http;
    const prefix = url.pathname.replace(/\/+$/, '');
    const hostHdr = cleanHost.includes(':')
      ? (url.port ? `[${cleanHost}]:${url.port}` : `[${cleanHost}]`)
      : (url.port ? `${cleanHost}:${url.port}` : cleanHost);
    reqOptions = {
      protocol: url.protocol,
      hostname: cleanHost,
      port: url.port || undefined,
      path: `${prefix}${opts.endpoint}`,
      method: 'POST',
      headers: { ...headers, host: hostHdr },
      timeout: opts.timeoutMs,
      agent: false,
      ...(opts.target.allowPrivateAddresses ? {} : { lookup: createGuardedLookup(opts.lookup) }),
    };
  }
  if (opts.signal.aborted) throw new ProxyStreamError('Aborted', 499, 'Aborted');
  return new Promise((resolve, reject) => {
    const onAbort = (): void => { req.destroy(new ProxyStreamError('Aborted', 499, 'Aborted')); };
    const req = transport.request(reqOptions, (res) => {
      opts.signal.removeEventListener('abort', onAbort);
      const code = res.statusCode ?? 0;
      if (code >= 300 && code < 400) {
        res.destroy();
        reject(new ProxyStreamError('UpstreamRedirect', 502, 'Upstream redirect rejected'));
        return;
      }
      resolve({ req, res });
    });
    opts.signal.addEventListener('abort', onAbort, { once: true });
    req.on('timeout', () => req.destroy(new ProxyStreamError('UpstreamError', 504, 'Upstream request timed out')));
    req.on('error', (err) => {
      opts.signal.removeEventListener('abort', onAbort);
      reject(
        err instanceof ProxyStreamError || err instanceof BlockedAddressError
          ? err
          : new ProxyStreamError('UpstreamError', 502, 'Upstream backend unreachable'),
      );
    });
    req.on('close', () => { opts.signal.removeEventListener('abort', onAbort); });
    req.end(opts.rawBody);
  });
}

export async function forwardInferenceStream(opts: ForwardInferenceOptions): Promise<ForwardInferenceResult> {
  if (opts.signal.aborted) return { statusCode: 499, responseBytes: 0, aborted: true };
  const { req: upstreamReq, res: upstreamRes } = await openUpstreamRequest(opts);
  const pendingChunks = new Set<Buffer>();
  const wipePending = (): void => {
    for (const c of pendingChunks) zeroize(c);
    pendingChunks.clear();
  };
  const onAbort = (): void => {
    upstreamReq.destroy();
    upstreamRes.destroy();
    if (!opts.clientRes.writableEnded && !opts.clientRes.destroyed) opts.clientRes.destroy();
    wipePending();
  };
  opts.signal.addEventListener('abort', onAbort, { once: true });
  if (opts.signal.aborted) {
    onAbort();
    opts.signal.removeEventListener('abort', onAbort);
    return { statusCode: 499, responseBytes: 0, aborted: true };
  }
  const baseHeaders: Record<string, string> = {
    'x-tensorfold-stage-state': opts.stageState,
    'x-tensorfold-backend': opts.backend,
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
  };
  if (opts.backendId) baseHeaders['x-tensorfold-backend-id'] = opts.backendId;
  if (opts.witnessDigest) {
    baseHeaders['x-tensorfold-witness-digest'] = opts.witnessDigest;
    baseHeaders['x-tensorfold-witness'] = opts.witnessDigest;
  }
  try {
    const status = upstreamRes.statusCode ?? 502;
    if (status < 200 || status >= 300) {
      upstreamRes.destroy();
      const mapped = status === 400 || status === 429 || status === 503 ? status : 502;
      writeJsonError(opts.clientRes, mapped, 'upstream_http_error', 'Upstream inference backend error', baseHeaders);
      return { statusCode: mapped, responseBytes: 0, aborted: false };
    }
    const outHeaders: Record<string, string> = { ...baseHeaders, 'content-type': 'application/json; charset=utf-8' };
    for (const h of ALLOWED_UPSTREAM_RESPONSE_HEADERS) {
      const v = upstreamRes.headers[h];
      if (typeof v === 'string' && !/[\r\n\0]/.test(v)) outHeaders[h] = v;
    }
    opts.clientRes.writeHead(status, outHeaders);
    opts.clientRes.flushHeaders();
    let totalBytes = 0;
    for await (const rawChunk of upstreamRes) {
      const buf = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk);
      if (opts.signal.aborted || opts.clientRes.destroyed) {
        zeroize(buf);
        upstreamRes.destroy();
        if (!opts.clientRes.writableEnded && !opts.clientRes.destroyed) opts.clientRes.destroy();
        wipePending();
        return { statusCode: status, responseBytes: totalBytes, aborted: true };
      }
      totalBytes += buf.byteLength;
      if (totalBytes > opts.maxResponseBytes) {
        zeroize(buf);
        upstreamRes.destroy();
        opts.clientRes.destroy();
        wipePending();
        return { statusCode: status, responseBytes: totalBytes, aborted: true };
      }
      pendingChunks.add(buf);
      const ok = opts.clientRes.write(buf, () => {
        pendingChunks.delete(buf);
        zeroize(buf);
      });
      if (!ok) await waitForDrainOrAbort(opts.clientRes, opts.signal);
    }
    if (!opts.clientRes.writableEnded && !opts.clientRes.destroyed) opts.clientRes.end();
    return { statusCode: status, responseBytes: totalBytes, aborted: opts.signal.aborted };
  } catch {
    upstreamRes.destroy();
    wipePending();
    if (!opts.clientRes.headersSent && !opts.signal.aborted) {
      writeJsonError(opts.clientRes, 502, 'upstream_stream_error', 'Upstream inference stream failed', baseHeaders);
      return { statusCode: 502, responseBytes: 0, aborted: false };
    }
    if (!opts.clientRes.writableEnded && !opts.clientRes.destroyed) opts.clientRes.destroy();
    return { statusCode: opts.signal.aborted ? 499 : 502, responseBytes: 0, aborted: true };
  } finally {
    opts.signal.removeEventListener('abort', onAbort);
  }
}
