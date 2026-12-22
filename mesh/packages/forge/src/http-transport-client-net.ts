import * as http from 'node:http';
import * as https from 'node:https';
import { isIP } from 'node:net';
import {
  BlockedAddressError,
  assertPublicAddress,
  createPinnedLookup,
  isBlockedHost,
  isForbiddenIp,
  normalizeHost,
  safeHeaders,
  sanitizeErrorMessage,
  stripHostBrackets,
  verifyOwnerOnlySocket,
  type LookupFn,
  type ResolvedAddress,
} from '@tensorfold/core';
import { openRelayReply, wrapTwoHopEnvelope } from '@tensorfold/privacy';
import {
  BLOCKED_ORIGIN_MESSAGE,
  FORGE_RELAY_MAX_REPLY_BYTES,
  ForgeTransportError,
  concatAndZeroizeChunks,
  decodeRelayRpcResponse,
  encodeRelayRpcRequest,
  parseStrictContentLength,
  raceWithAbort,
  readFetchBodyBounded,
  zeroizeChunks,
} from './http-transport-io.js';
import { cancelBodyQuietly, secureZero } from './types.js';

export interface ForgeObliviousRelayConfig {
  readonly hop1Url: string;
  readonly hop1PubKeyHex: string;
  readonly hop2PubKeyHex: string;
  readonly hop2TargetUrl?: string;
}

export interface ForgeHttpClientOptions {
  readonly baseUrl?: string;
  readonly unixSocketPath?: string;
  readonly allowPrivateAddresses?: boolean;
  readonly timeoutMs?: number;
  readonly lookup?: LookupFn;
  readonly fetchImpl?: typeof globalThis.fetch;
  readonly obliviousRelay?: ForgeObliviousRelayConfig;
}

export interface ParsedRelayConfig {
  readonly hop1Url: URL;
  readonly hop1Pub: Uint8Array;
  readonly hop2Pub: Uint8Array;
  readonly hop2TargetUrl: URL;
}

export interface RawClientResponse {
  readonly status: number;
  readonly headers?: Record<string, string>;
  readonly body: Uint8Array;
}

export interface ClientNetConfig {
  readonly baseUrl?: URL;
  readonly unixSocketPath?: string;
  readonly allowPrivateAddresses: boolean;
  readonly lookup?: LookupFn;
  readonly fetchImpl?: typeof globalThis.fetch;
  readonly relay?: ParsedRelayConfig;
}

export function parseHttpUrl(raw: string, label: string): URL {
  let parsed: URL;
  try { parsed = new URL(raw); } catch { throw new ForgeTransportError('InvalidConfig', `Malformed ${label}`); }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.username || parsed.password) {
    throw new ForgeTransportError('InvalidConfig', `${label} must be http(s) without credentials`);
  }
  if (parsed.search || parsed.hash) {
    throw new ForgeTransportError('InvalidConfig', `${label} must not contain query string or fragment`);
  }
  if (parsed.port) {
    const p = Number(parsed.port);
    if (!Number.isInteger(p) || p < 1 || p > 65_535) {
      throw new ForgeTransportError('InvalidConfig', `Invalid port in ${label}`);
    }
  }
  return parsed;
}

function assertLocalSyntacticHostAllowed(url: URL): void {
  const clean = normalizeHost(url.hostname);
  const family = isIP(clean);
  if ((family === 4 || family === 6) && isForbiddenIp(clean)) {
    throw new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403);
  }
  if (isBlockedHost(url.hostname)) {
    throw new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403);
  }
}

async function guardHost(cfg: ClientNetConfig, url: URL, signal: AbortSignal): Promise<readonly ResolvedAddress[]> {
  if (cfg.allowPrivateAddresses) {
    if (cfg.lookup && !isIP(stripHostBrackets(url.hostname))) {
      const resolved = await raceWithAbort(cfg.lookup(normalizeHost(url.hostname)), signal);
      if (resolved.length === 0) throw new ForgeTransportError('HttpError', 'DNS lookup returned no addresses');
      return resolved;
    }
    return [];
  }
  try {
    return await raceWithAbort(assertPublicAddress(url.hostname, cfg.lookup), signal);
  } catch (err) {
    if (err instanceof ForgeTransportError) throw err;
    throw new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403);
  }
}

function sendNodeHttpRequest(
  transport: typeof http | typeof https,
  reqOptions: http.RequestOptions,
  method: 'GET' | 'POST',
  body: Uint8Array,
  maxResponseBytes: number,
  signal: AbortSignal,
  timeoutMsg: string,
): Promise<RawClientResponse> {
  if (signal.aborted) return Promise.reject(new ForgeTransportError('Timeout', timeoutMsg));
  return new Promise<RawClientResponse>((resolve, reject) => {
    let settled = false;
    const chunks: Uint8Array[] = [];
    const done = (err: Error | null, res?: RawClientResponse): void => {
      if (settled) return;
      settled = true;
      signal.removeEventListener('abort', onAbort);
      if (err) {
        zeroizeChunks(chunks);
        chunks.length = 0;
        reject(err);
      } else {
        resolve(res!);
      }
    };
    const req = transport.request(reqOptions, (res) => {
      const status = res.statusCode ?? 0;
      if (status >= 300 && status < 400) {
        res.destroy();
        done(new ForgeTransportError('HttpError', `Redirect ${status} rejected`, status));
        return;
      }
      try {
        parseStrictContentLength(res.headers['content-length'], maxResponseBytes, 'InvalidResponse', 413);
      } catch (err) {
        res.destroy();
        done(err instanceof ForgeTransportError ? err : new ForgeTransportError('InvalidResponse', sanitizeErrorMessage(err)));
        return;
      }
      let total = 0;
      res.on('data', (chunk: Buffer | string) => {
        const b = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        total += b.byteLength;
        if (total > maxResponseBytes) {
          res.destroy();
          secureZero(b);
          done(new ForgeTransportError('PayloadTooLarge', 'Response body exceeds byte cap', 413));
          return;
        }
        chunks.push(b);
      });
      res.on('end', () => {
        const out = concatAndZeroizeChunks(chunks, total);
        chunks.length = 0;
        done(null, { status, body: out });
      });
      res.on('close', () => {
        if (!res.complete) {
          done(signal.aborted
            ? new ForgeTransportError('Timeout', timeoutMsg)
            : new ForgeTransportError('HttpError', 'HTTP response truncated'));
        }
      });
      res.on('error', (err) => {
        done(signal.aborted
          ? new ForgeTransportError('Timeout', timeoutMsg)
          : new ForgeTransportError('HttpError', sanitizeErrorMessage(err)));
      });
    });
    const onAbort = (): void => { req.destroy(); done(new ForgeTransportError('Timeout', timeoutMsg)); };
    signal.addEventListener('abort', onAbort, { once: true });
    req.on('error', (err) => {
      if (signal.aborted) { done(new ForgeTransportError('Timeout', timeoutMsg)); return; }
      if (err instanceof ForgeTransportError) { done(err); return; }
      if (err instanceof BlockedAddressError || (err as NodeJS.ErrnoException)?.code === 'ERR_PINNED_LOOKUP_REJECTED') {
        done(new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403));
        return;
      }
      done(new ForgeTransportError('HttpError', sanitizeErrorMessage(err)));
    });
    if (method === 'POST' && body.byteLength > 0) req.write(body);
    req.end();
  });
}

async function sendFetch(
  cfg: ClientNetConfig,
  url: URL,
  method: 'GET' | 'POST',
  headers: Record<string, string>,
  body: Uint8Array,
  maxResponseBytes: number,
  signal: AbortSignal,
): Promise<RawClientResponse> {
  const resolved = await guardHost(cfg, url, signal);
  if (!cfg.fetchImpl) {
    const transport = url.protocol === 'https:' ? https : http;
    const pinnedLookup = resolved.length > 0 ? createPinnedLookup(url.hostname, resolved) : undefined;
    const reqHeaders = safeHeaders({
      ...headers,
      ...(method === 'POST' ? { 'content-length': String(body.byteLength) } : {}),
    });
    return sendNodeHttpRequest(
      transport,
      {
        protocol: url.protocol,
        hostname: stripHostBrackets(url.hostname),
        port: url.port || undefined,
        path: `${url.pathname}${url.search}`,
        method,
        headers: reqHeaders,
        agent: false,
        ...(pinnedLookup ? { lookup: pinnedLookup } : {}),
      },
      method, body, maxResponseBytes, signal, 'Request timed out or aborted',
    );
  }
  const res = await raceWithAbort(
    cfg.fetchImpl(url.toString(), {
      method,
      headers: safeHeaders(headers),
      ...(method === 'POST' ? { body: Buffer.from(body.buffer, body.byteOffset, body.byteLength) } : {}),
      redirect: 'error',
      credentials: 'omit',
      signal,
    }),
    signal,
  );
  if (res.status >= 300 && res.status < 400) {
    cancelBodyQuietly(res.body);
    throw new ForgeTransportError('HttpError', `Redirect ${res.status} rejected`, res.status);
  }
  const respBytes = await readFetchBodyBounded(res, maxResponseBytes, signal);
  return { status: res.status, body: respBytes };
}

async function sendViaRelay(
  cfg: ClientNetConfig,
  method: 'GET' | 'POST',
  path: string,
  headers: Record<string, string>,
  body: Uint8Array,
  maxResponseBytes: number,
  signal: AbortSignal,
): Promise<RawClientResponse> {
  const relay = cfg.relay!;
  const workerTargetUrl = cfg.baseUrl ?? relay.hop2TargetUrl;
  if (!cfg.allowPrivateAddresses) {
    assertLocalSyntacticHostAllowed(relay.hop2TargetUrl);
    assertLocalSyntacticHostAllowed(workerTargetUrl);
  }
  const innerReq = encodeRelayRpcRequest({ method, path, headers, body });
  let wrapped: ReturnType<typeof wrapTwoHopEnvelope>;
  try {
    wrapped = wrapTwoHopEnvelope({
      hop1Pub: relay.hop1Pub,
      hop2Pub: relay.hop2Pub,
      hop2Target: relay.hop2TargetUrl.toString(),
      workerTarget: workerTargetUrl.toString(),
      encryptedWorkerPayload: innerReq,
    });
  } finally {
    secureZero(innerReq);
  }
  try {
    const resp = await sendFetch(
      cfg, relay.hop1Url, 'POST',
      safeHeaders({ 'content-type': 'application/octet-stream' }),
      wrapped.envelope, FORGE_RELAY_MAX_REPLY_BYTES, signal,
    );
    try {
      if (resp.status < 200 || resp.status >= 300) {
        throw new ForgeTransportError('RelayError', `Relay hop returned HTTP ${resp.status}`, resp.status);
      }
      const plain = openRelayReply(wrapped.replyKey, 0, resp.body, true);
      try {
        const rpc = decodeRelayRpcResponse(plain);
        if (rpc.body.byteLength > maxResponseBytes) {
          secureZero(rpc.body);
          throw new ForgeTransportError('PayloadTooLarge', 'Tunneled response exceeds byte cap', 413);
        }
        return { status: rpc.status, ...(rpc.headers ? { headers: rpc.headers } : {}), body: rpc.body };
      } finally {
        secureZero(plain);
      }
    } finally {
      secureZero(resp.body);
    }
  } finally {
    secureZero(wrapped.envelope);
    wrapped.zeroize();
  }
}

export async function sendClientRequest(
  cfg: ClientNetConfig,
  method: 'GET' | 'POST',
  path: string,
  headers: Record<string, string>,
  body: Uint8Array,
  maxResponseBytes: number,
  signal: AbortSignal,
): Promise<RawClientResponse> {
  if (cfg.unixSocketPath) {
    await raceWithAbort(verifyOwnerOnlySocket(cfg.unixSocketPath), signal);
    const reqHeaders = safeHeaders({
      ...headers,
      ...(method === 'POST' ? { 'content-length': String(body.byteLength) } : {}),
    });
    return sendNodeHttpRequest(
      http,
      { socketPath: cfg.unixSocketPath, path, method, headers: reqHeaders, agent: false },
      method, body, maxResponseBytes, signal, 'Unix socket request timed out',
    );
  }
  if (cfg.relay) return sendViaRelay(cfg, method, path, headers, body, maxResponseBytes, signal);
  return sendFetch(cfg, new URL(path, cfg.baseUrl!), method, headers, body, maxResponseBytes, signal);
}
