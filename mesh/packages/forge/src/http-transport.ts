import * as http from 'node:http';
import type * as net from 'node:net';
import {
  ZeroLogLogger, extractHostHeaderHostname, hasDuplicateHostHeader,
  isBlockedHost, isLoopbackHost, normalizeHost, safeHeaders, type LookupFn,
} from '@tensorfold/core';
import {
  BoundedNonceCache, openHop2Envelope, sealRelayReply, type RelayKeyPair,
} from '@tensorfold/privacy';
import type { ForgeCoordinator } from './coordinator.js';
import {
  BLOCKED_ORIGIN_MESSAGE, FORGE_HTTP_MAX_BINARY_BYTES, FORGE_HTTP_MAX_JSON_BYTES,
  ForgeTransportError, bindPrivateUnixSocket, decodeRelayRpcRequest, encodeRelayRpcResponse,
  isOctetStreamContentType, listenServer, mapErrorToHttpStatus, normalizeHostAllowlist,
  readIncomingBody, removeStaleSocket, sanitizeTransportError, writeResponse,
  type RelayRpcResponse,
} from './http-transport-io.js';
import { dispatchForgeRequest, jsonResp, sanitizeLoggedPath } from './http-transport-routes.js';
import { secureZero } from './types.js';

export {
  ForgeHttpClient,
  type ForgeHealthResponse,
  type ForgeHttpClientOptions,
  type ForgeObliviousRelayConfig,
} from './http-transport-client.js';
export {
  FORGE_DEFAULT_HTTP_TIMEOUT_MS,
  FORGE_HTTP_MAX_BINARY_BYTES,
  FORGE_HTTP_MAX_JSON_BYTES,
  FORGE_RELAY_MAX_REPLY_BYTES,
  ForgeTransportError,
  decodeRoundCheckpointFrame,
  encodeRoundCheckpointFrame,
  type ForgeTransportErrorCode,
} from './http-transport-io.js';
export {
  createForgeHop1RelayServer,
  createForgeObliviousRelayServer,
  type ForgeHop1RelayOptions,
  type ForgeHop1RelayServer,
  type ForgeObliviousRelayOptions,
  type ForgeObliviousRelayServer,
} from './http-transport-relay.js';

export interface ForgeHttpServerOptions {
  readonly coordinator: ForgeCoordinator;
  readonly host?: string;
  readonly port?: number;
  readonly unixSocketPath?: string;
  readonly relayKeyPair?: RelayKeyPair;
  readonly allowLocalRelayTargets?: boolean;
  readonly relayLookup?: LookupFn;
  readonly relayTargetHosts?: readonly string[];
  readonly relayNonceCache?: BoundedNonceCache;
  readonly requestTimeoutMs?: number;
  readonly maxHttpLeaseMs?: number;
  readonly allowedHosts?: readonly string[];
  readonly logger?: ZeroLogLogger;
}

const BIN_CT = 'application/octet-stream';
const DEFAULT_MAX_HTTP_LEASE_MS = 600_000;
const SYNTHETIC_PUBLIC_RELAY_IP = '93.184.216.34';

function trackSockets(server: http.Server, set: Set<net.Socket>): void {
  server.on('connection', (sock) => { set.add(sock); sock.once('close', () => set.delete(sock)); });
}

async function closeServerCleanly(server: http.Server | null, sockets: Set<net.Socket>): Promise<void> {
  if (!server) return;
  for (const s of sockets) s.destroy();
  sockets.clear();
  if (server.listening) {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

export class ForgeHttpServer {
  private readonly coordinator: ForgeCoordinator;
  private readonly host?: string;
  private readonly port?: number;
  private readonly unixSocketPath?: string;
  private readonly relayKeyPair?: RelayKeyPair;
  private readonly allowLocalRelayTargets: boolean;
  private readonly relayLookup?: LookupFn;
  private readonly relayTargetHosts?: ReadonlySet<string>;
  private readonly relayNonceCache: BoundedNonceCache;
  private readonly requestTimeoutMs: number;
  private readonly maxHttpLeaseMs: number;
  private readonly allowedHosts?: ReadonlySet<string>;
  private readonly logger: ZeroLogLogger;
  private tcpServer: http.Server | null = null;
  private unixServer: http.Server | null = null;
  private unixSocketBound = false;
  private readonly sockets = new Set<net.Socket>();
  private boundBaseUrl = '';

  constructor(options: ForgeHttpServerOptions) {
    this.coordinator = options.coordinator;
    const enableTcp = !options.unixSocketPath || options.host !== undefined || options.port !== undefined;
    this.host = options.host ?? (enableTcp ? '127.0.0.1' : undefined);
    this.port = options.port ?? (enableTcp ? 0 : undefined);
    if (this.port !== undefined && (!Number.isSafeInteger(this.port) || this.port < 0 || this.port > 65_535)) {
      throw new ForgeTransportError('InvalidConfig', 'port must be an integer in 0..65535');
    }
    const timeoutMs = options.requestTimeoutMs ?? 30_000;
    if (typeof timeoutMs !== 'number' || !Number.isFinite(timeoutMs) || timeoutMs <= 0) {
      throw new ForgeTransportError('InvalidConfig', 'requestTimeoutMs must be finite > 0');
    }
    const maxLease = options.maxHttpLeaseMs ?? DEFAULT_MAX_HTTP_LEASE_MS;
    if (typeof maxLease !== 'number' || !Number.isSafeInteger(maxLease) || maxLease < 1) {
      throw new ForgeTransportError('InvalidConfig', 'maxHttpLeaseMs must be a positive safe integer');
    }
    if (options.allowedHosts !== undefined) {
      this.allowedHosts = normalizeHostAllowlist(options.allowedHosts, 'allowedHosts');
    }
    if (options.relayTargetHosts !== undefined) {
      this.relayTargetHosts = normalizeHostAllowlist(options.relayTargetHosts, 'relayTargetHosts');
    }
    this.unixSocketPath = options.unixSocketPath;
    this.relayKeyPair = options.relayKeyPair;
    this.allowLocalRelayTargets = options.allowLocalRelayTargets ?? false;
    this.relayLookup = options.relayLookup;
    this.relayNonceCache = options.relayNonceCache ?? new BoundedNonceCache();
    this.requestTimeoutMs = timeoutMs;
    this.maxHttpLeaseMs = maxLease;
    this.logger = options.logger ?? new ZeroLogLogger({
      service: 'forge-http',
      minLevel: 'error',
      onForbiddenKey: 'throw',
      sink: () => {},
    });
  }

  get baseUrl(): string { return this.boundBaseUrl; }
  get socketPath(): string | undefined { return this.unixSocketPath; }
  get relayPubKeyHex(): string | undefined {
    return this.relayKeyPair ? Buffer.from(this.relayKeyPair.publicKey).toString('hex') : undefined;
  }

  async start(): Promise<void> {
    if (this.tcpServer !== null || this.unixServer !== null) {
      throw new ForgeTransportError('InvalidConfig', 'ForgeHttpServer is already started');
    }
    try {
      if (this.host !== undefined && this.port !== undefined) {
        this.tcpServer = http.createServer((req, res) => { void this.handleHttp(req, res); });
        this.tcpServer.requestTimeout = this.requestTimeoutMs;
        this.tcpServer.headersTimeout = Math.min(10_000, this.requestTimeoutMs);
        trackSockets(this.tcpServer, this.sockets);
        await listenServer(this.tcpServer, { host: this.host, port: this.port });
        const addr = this.tcpServer.address();
        if (addr && typeof addr === 'object') {
          const hostFmt = addr.address.includes(':') ? `[${addr.address}]` : addr.address;
          this.boundBaseUrl = `http://${hostFmt}:${addr.port}`;
        }
      }
      if (this.unixSocketPath) {
        this.unixServer = http.createServer((req, res) => { void this.handleHttp(req, res); });
        this.unixServer.requestTimeout = this.requestTimeoutMs;
        this.unixServer.headersTimeout = Math.min(10_000, this.requestTimeoutMs);
        trackSockets(this.unixServer, this.sockets);
        await bindPrivateUnixSocket(this.unixServer, this.unixSocketPath);
        this.unixSocketBound = true;
      }
    } catch (err) {
      await this.stop().catch(() => {});
      throw err;
    }
  }

  async stop(): Promise<void> {
    await closeServerCleanly(this.tcpServer, this.sockets);
    await closeServerCleanly(this.unixServer, this.sockets);
    this.tcpServer = null;
    this.unixServer = null;
    this.boundBaseUrl = '';
    if (this.unixSocketPath && this.unixSocketBound) {
      this.unixSocketBound = false;
      await removeStaleSocket(this.unixSocketPath).catch(() => {});
    }
  }

  private isHostAllowed(headers: Record<string, string>): boolean {
    const enforceLoopback = this.allowedHosts === undefined && (this.host === undefined || isLoopbackHost(this.host));
    if (this.allowedHosts === undefined && !enforceLoopback) return true;
    const hostName = extractHostHeaderHostname(headers['host']);
    if (!hostName) return false;
    if (this.allowedHosts !== undefined) return this.allowedHosts.has(hostName);
    return isLoopbackHost(hostName);
  }

  private createHop2Lookup(): LookupFn {
    if (this.relayLookup) return this.relayLookup;
    const allowLocal = this.allowLocalRelayTargets;
    const allowedTargets = this.relayTargetHosts ?? this.allowedHosts;
    const boundHost = this.host ? normalizeHost(this.host) : undefined;
    return async (hostname: string) => {
      const clean = normalizeHost(hostname);
      if (allowLocal && (clean === 'localhost' || clean === 'localhost.localdomain')) {
        return [{ address: '127.0.0.1', family: 4 }];
      }
      const isExplicitlyAllowed =
        (allowedTargets !== undefined && allowedTargets.has(clean)) ||
        (allowedTargets === undefined &&
          boundHost !== undefined &&
          boundHost !== '0.0.0.0' &&
          boundHost !== '::' &&
          !isLoopbackHost(boundHost) &&
          clean === boundHost);
      if (isExplicitlyAllowed) {
        if (allowLocal && isLoopbackHost(clean)) return [{ address: '127.0.0.1', family: 4 }];
        if (!isBlockedHost(clean)) return [{ address: SYNTHETIC_PUBLIC_RELAY_IP, family: 4 }];
      }
      throw new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403);
    };
  }

  private async handleHttp(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    try {
      if (hasDuplicateHostHeader(req)) {
        const out = jsonResp(403, { error: 'Forbidden Host header' });
        writeResponse(res, out.status, out.contentType, out.body, true);
        return;
      }
      const method = (req.method ?? 'GET').toUpperCase();
      let path: string;
      try {
        path = new URL(req.url ?? '/', 'http://forge.local').pathname;
      } catch {
        throw new ForgeTransportError('HttpError', 'Malformed request URL', 400);
      }
      const headers = safeHeaders(req.headers);
      if (!this.isHostAllowed(headers)) {
        const out = jsonResp(403, { error: 'Forbidden Host header' });
        writeResponse(res, out.status, out.contentType, out.body, true);
        return;
      }
      if (method === 'POST' && path === '/v1/forge/relay') {
        await this.handleRelayHop2(req, res, headers);
        return;
      }
      const maxBytes = path === '/v1/forge/submit' ? FORGE_HTTP_MAX_BINARY_BYTES : FORGE_HTTP_MAX_JSON_BYTES;
      const body = method === 'POST' ? await readIncomingBody(req, maxBytes) : new Uint8Array(0);
      const bodyBytes = body.byteLength;
      let out: RelayRpcResponse;
      try {
        out = await dispatchForgeRequest(
          { coordinator: this.coordinator, relayEnabled: this.relayKeyPair !== undefined, maxHttpLeaseMs: this.maxHttpLeaseMs },
          method, path, headers, body,
        );
      } finally {
        secureZero(body);
      }
      writeResponse(res, out.status, out.contentType, out.body, true, out.headers);
      this.logger.info('http_request', { method, path: sanitizeLoggedPath(path), status: out.status, bodyBytes });
    } catch (err) {
      const out = jsonResp(mapErrorToHttpStatus(err), { error: sanitizeTransportError(err) });
      writeResponse(res, out.status, out.contentType, out.body, true);
    }
  }

  private async handleRelayHop2(
    req: http.IncomingMessage,
    res: http.ServerResponse,
    headers: Record<string, string>,
  ): Promise<void> {
    if (!this.relayKeyPair) {
      const out = jsonResp(404, { error: 'Oblivious relay endpoint not enabled' });
      writeResponse(res, out.status, out.contentType, out.body, true);
      return;
    }
    if (!isOctetStreamContentType(headers)) {
      const out = jsonResp(415, { error: 'Content-Type must be application/octet-stream' });
      writeResponse(res, out.status, out.contentType, out.body, true);
      return;
    }
    const envelope = await readIncomingBody(req, FORGE_HTTP_MAX_BINARY_BYTES);
    let opened: Awaited<ReturnType<typeof openHop2Envelope>>;
    try {
      opened = await openHop2Envelope(this.relayKeyPair.privateKey, envelope, {
        allowLocalTargets: this.allowLocalRelayTargets,
        lookupFn: this.createHop2Lookup(),
        nonceCache: this.relayNonceCache,
      });
    } finally {
      secureZero(envelope);
    }
    try {
      if (this.relayTargetHosts !== undefined) {
        const targetHost = normalizeHost(new URL(opened.workerTarget).hostname);
        if (!this.relayTargetHosts.has(targetHost) && !(this.allowLocalRelayTargets && isLoopbackHost(targetHost))) {
          throw new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403);
        }
      }
      const rpc = decodeRelayRpcRequest(opened.payload);
      try {
        if (rpc.path !== '/v1/forge/submit' && rpc.body.byteLength > FORGE_HTTP_MAX_JSON_BYTES) {
          throw new ForgeTransportError('PayloadTooLarge', `Tunneled body exceeds ${FORGE_HTTP_MAX_JSON_BYTES} bytes`, 413);
        }
        const out = await dispatchForgeRequest(
          { coordinator: this.coordinator, relayEnabled: true, maxHttpLeaseMs: this.maxHttpLeaseMs },
          rpc.method, rpc.path, rpc.headers, rpc.body,
        );
        let framed: Uint8Array;
        try {
          framed = encodeRelayRpcResponse(out);
        } finally {
          secureZero(out.body);
        }
        try {
          const sealed = sealRelayReply(opened.replyKey, 0, framed, true);
          const sealedBytes = sealed.byteLength;
          writeResponse(res, 200, BIN_CT, sealed, true);
          this.logger.info('relay_hop2_handled', { status: out.status, bytes: sealedBytes });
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
  }
}
