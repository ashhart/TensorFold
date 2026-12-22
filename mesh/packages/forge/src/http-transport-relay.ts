import * as http from 'node:http';
import type * as net from 'node:net';
import {
  ZeroLogLogger,
  extractHostHeaderHostname,
  hasDuplicateHostHeader,
  isLoopbackHost,
  safeHeaders,
  type LookupFn,
} from '@tensorfold/core';
import {
  BoundedNonceCache,
  generateRelayKeyPair,
  openHop1Envelope,
  openHop2Envelope,
  sealRelayReply,
  type RelayKeyPair,
} from '@tensorfold/privacy';
import {
  FORGE_DEFAULT_HTTP_TIMEOUT_MS,
  FORGE_HTTP_MAX_BINARY_BYTES,
  FORGE_HTTP_MAX_JSON_BYTES,
  FORGE_RELAY_MAX_REPLY_BYTES,
  ForgeTransportError,
  decodeRelayRpcRequest,
  encodeRelayRpcResponse,
  isOctetStreamContentType,
  listenServer,
  mapErrorToHttpStatus,
  normalizeHostAllowlist,
  raceWithAbort,
  readIncomingBody,
  sanitizeTransportError,
  writeResponse,
} from './http-transport-io.js';
import { forwardUpstreamHttp } from './http-transport-relay-net.js';
import { secureZero } from './types.js';

export interface ForgeHop1RelayOptions {
  readonly keyPair?: RelayKeyPair;
  readonly host?: string;
  readonly port?: number;
  readonly allowLocalTargets?: boolean;
  readonly lookupFn?: LookupFn;
  readonly nonceCache?: BoundedNonceCache;
  readonly timeoutMs?: number;
  readonly allowedHosts?: readonly string[];
  readonly logger?: ZeroLogLogger;
}

export interface ForgeObliviousRelayOptions extends ForgeHop1RelayOptions {
  readonly hop?: 1 | 2;
}

export interface ForgeHop1RelayServer {
  readonly url: string;
  readonly publicKeyHex: string;
  start(): Promise<void>;
  stop(): Promise<void>;
}

export interface ForgeObliviousRelayServer extends ForgeHop1RelayServer {
  readonly hop: 1 | 2;
}

const JSON_CT = 'application/json; charset=utf-8';
const BIN_CT = 'application/octet-stream';
const UTF8_ENCODER = new TextEncoder();
const HOP2_FORWARD_HEADER_ALLOWLIST = new Set<string>([
  'content-type',
  'accept',
  'x-forge-lease-id',
  'x-forge-worker-id',
]);

function filterHop2ForwardHeaders(rawHeaders: Record<string, string>): Record<string, string> {
  const filtered = Object.create(null) as Record<string, string>;
  for (const [k, v] of Object.entries(rawHeaders)) {
    const lower = k.toLowerCase();
    if (!HOP2_FORWARD_HEADER_ALLOWLIST.has(lower)) continue;
    if (typeof v !== 'string' || /[\x00-\x1f\x7f]/.test(v)) continue;
    filtered[lower] = v;
  }
  return filtered;
}

export function createForgeObliviousRelayServer(options: ForgeObliviousRelayOptions = {}): ForgeObliviousRelayServer {
  const hop = options.hop ?? 1;
  if (hop !== 1 && hop !== 2) throw new ForgeTransportError('InvalidConfig', 'Relay hop must be 1 or 2');
  const timeoutMs = options.timeoutMs ?? FORGE_DEFAULT_HTTP_TIMEOUT_MS;
  if (typeof timeoutMs !== 'number' || !Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new ForgeTransportError('InvalidConfig', 'timeoutMs must be finite > 0');
  }
  const port = options.port ?? 0;
  if (typeof port !== 'number' || !Number.isSafeInteger(port) || port < 0 || port > 65_535) {
    throw new ForgeTransportError('InvalidConfig', 'port must be an integer in 0..65535');
  }
  const ownsKeyPair = options.keyPair === undefined;
  const keyPair = options.keyPair ?? generateRelayKeyPair();
  const host = options.host ?? '127.0.0.1';
  const allowLocalTargets = options.allowLocalTargets ?? false;
  const allowedHosts = options.allowedHosts !== undefined ? normalizeHostAllowlist(options.allowedHosts, 'allowedHosts') : undefined;
  const enforceLoopback = allowedHosts === undefined && isLoopbackHost(host);
  const isHostAllowed = (headers: Record<string, string>): boolean => {
    if (allowedHosts === undefined && !enforceLoopback) return true;
    const hostName = extractHostHeaderHostname(headers['host']);
    if (!hostName) return false;
    return allowedHosts !== undefined ? allowedHosts.has(hostName) : isLoopbackHost(hostName);
  };
  const nonceCache = options.nonceCache ?? new BoundedNonceCache();
  const logger = options.logger ?? new ZeroLogLogger({
    service: hop === 1 ? 'forge-relay-hop1' : 'forge-relay-hop2',
    minLevel: 'error',
    onForbiddenKey: 'throw',
    sink: () => {},
  });
  const sockets = new Set<net.Socket>();
  let server: http.Server | null = null;
  let boundUrl = '';
  let keysZeroized = false;
  const primaryPath = hop === 1 ? '/v1/forge/relay/hop1' : '/v1/forge/relay';

  const handleEnvelope = async (
    envelope: Uint8Array,
    signal: AbortSignal,
    isTimedOut: () => boolean,
    res: http.ServerResponse,
  ): Promise<void> => {
    if (hop === 1) {
      const opened = await raceWithAbort(
        openHop1Envelope(keyPair.privateKey, envelope, { allowLocalTargets, lookupFn: options.lookupFn, nonceCache }),
        signal,
      );
      let upstream: { status: number; contentType: string; body: Uint8Array };
      try {
        const lookup = opened.resolvedAddresses.length > 0 ? opened.pinnedLookup : undefined;
        upstream = await forwardUpstreamHttp({
          targetUrl: opened.hop2Target, method: 'POST', headers: { 'content-type': BIN_CT },
          body: opened.innerEnvelope, maxReplyBytes: FORGE_RELAY_MAX_REPLY_BYTES,
          lookup, signal, isTimedOut, label: 'Hop 2',
        });
      } finally {
        secureZero(opened.innerEnvelope);
      }
      const replyBytes = upstream.body.byteLength;
      writeResponse(res, upstream.status, BIN_CT, upstream.body, true);
      logger.info('relay_hop1_forwarded', { status: upstream.status, bytes: replyBytes });
      return;
    }
    const opened = await raceWithAbort(
      openHop2Envelope(keyPair.privateKey, envelope, { allowLocalTargets, lookupFn: options.lookupFn, nonceCache }),
      signal,
    );
    try {
      const rpc = decodeRelayRpcRequest(opened.payload);
      try {
        if (rpc.path !== '/v1/forge/submit' && rpc.body.byteLength > FORGE_HTTP_MAX_JSON_BYTES) {
          throw new ForgeTransportError('PayloadTooLarge', `Tunneled body exceeds ${FORGE_HTTP_MAX_JSON_BYTES} bytes`, 413);
        }
        const lookup = opened.resolvedAddresses.length > 0 ? opened.pinnedLookup : undefined;
        const upstream = await forwardUpstreamHttp({
          targetUrl: opened.workerTarget, method: rpc.method, pathOverride: rpc.path,
          headers: filterHop2ForwardHeaders(rpc.headers), body: rpc.body, maxReplyBytes: FORGE_HTTP_MAX_BINARY_BYTES,
          lookup, signal, isTimedOut, label: 'Hop 2 coordinator',
        });
        let framed: Uint8Array;
        try {
          framed = encodeRelayRpcResponse({ status: upstream.status, contentType: upstream.contentType, body: upstream.body });
        } finally {
          secureZero(upstream.body);
        }
        try {
          const sealed = sealRelayReply(opened.replyKey, 0, framed, true);
          writeResponse(res, 200, BIN_CT, sealed, true);
          logger.info('relay_hop2_forwarded', { status: upstream.status, bytes: sealed.byteLength });
        } finally {
          secureZero(framed);
        }
      } finally {
        secureZero(rpc.body);
      }
    } finally {
      secureZero(opened.payload);
      opened.zeroize();
    }
  };

  return {
    hop,
    get url(): string { return boundUrl; },
    get publicKeyHex(): string { return Buffer.from(keyPair.publicKey).toString('hex'); },
    async start(): Promise<void> {
      if (server !== null) throw new ForgeTransportError('InvalidConfig', `Forge Hop ${hop} relay server is already started`);
      if (keysZeroized) throw new ForgeTransportError('InvalidConfig', 'Cannot restart relay server after internal key pair zeroization');
      const nextServer = http.createServer((req, res) => {
        void (async () => {
          const controller = new AbortController();
          let timedOut = false;
          const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
          const onReqAborted = (): void => { controller.abort(); };
          const onReqClose = (): void => { if (!req.complete) controller.abort(); };
          const onResClose = (): void => { if (!res.writableEnded) controller.abort(); };
          req.on('aborted', onReqAborted);
          req.on('close', onReqClose);
          res.on('close', onResClose);
          try {
            if (hasDuplicateHostHeader(req)) {
              writeResponse(res, 403, JSON_CT, UTF8_ENCODER.encode('{"error":"Forbidden Host header"}'), true);
              return;
            }
            const method = (req.method ?? 'GET').toUpperCase();
            let path: string;
            try { path = new URL(req.url ?? '/', 'http://relay.local').pathname; }
            catch { throw new ForgeTransportError('HttpError', 'Malformed request URL', 400); }
            const headers = safeHeaders(req.headers);
            if (!isHostAllowed(headers)) { writeResponse(res, 403, JSON_CT, UTF8_ENCODER.encode('{"error":"Forbidden Host header"}'), true); return; }
            if (method !== 'POST' || (path !== primaryPath && path !== '/')) {
              writeResponse(res, 404, JSON_CT, UTF8_ENCODER.encode('{"error":"Not found"}'), true); return;
            }
            if (!isOctetStreamContentType(headers)) {
              writeResponse(res, 415, JSON_CT, UTF8_ENCODER.encode('{"error":"Content-Type must be application/octet-stream"}'), true); return;
            }
            const envelope = await readIncomingBody(req, FORGE_HTTP_MAX_BINARY_BYTES, controller.signal);
            try { await handleEnvelope(envelope, controller.signal, () => timedOut, res); }
            finally { secureZero(envelope); }
          } catch (err) {
            const status = timedOut ? 504 : mapErrorToHttpStatus(err);
            const message = timedOut ? `Hop ${hop} relay timed out` : sanitizeTransportError(err);
            writeResponse(res, status, JSON_CT, UTF8_ENCODER.encode(JSON.stringify({ error: message })), true);
          } finally {
            clearTimeout(timer);
            req.removeListener('aborted', onReqAborted);
            req.removeListener('close', onReqClose);
            res.removeListener('close', onResClose);
          }
        })();
      });
      nextServer.requestTimeout = timeoutMs + 5_000;
      nextServer.headersTimeout = Math.min(10_000, timeoutMs);
      nextServer.on('connection', (sock) => { sockets.add(sock); sock.once('close', () => sockets.delete(sock)); });
      try {
        await listenServer(nextServer, { host, port });
        server = nextServer;
        const addr = server.address();
        if (addr && typeof addr === 'object') {
          const hostFmt = addr.address.includes(':') ? `[${addr.address}]` : addr.address;
          boundUrl = `http://${hostFmt}:${addr.port}${primaryPath}`;
        }
      } catch (err) {
        for (const s of sockets) s.destroy();
        sockets.clear();
        if (nextServer.listening) await new Promise<void>((r) => nextServer.close(() => r()));
        throw err;
      }
    },
    async stop(): Promise<void> {
      if (!server) {
        if (ownsKeyPair && !keysZeroized) { keyPair.zeroize(); keysZeroized = true; }
        return;
      }
      for (const s of sockets) s.destroy();
      sockets.clear();
      const target = server;
      server = null;
      boundUrl = '';
      try { await new Promise<void>((resolve) => target.close(() => resolve())); }
      finally { if (ownsKeyPair && !keysZeroized) { keyPair.zeroize(); keysZeroized = true; } }
    },
  };
}

export function createForgeHop1RelayServer(options: ForgeHop1RelayOptions = {}): ForgeHop1RelayServer {
  return createForgeObliviousRelayServer({ ...options, hop: 1 });
}
