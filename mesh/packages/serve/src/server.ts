import * as http from 'node:http';
import {
  ZeroLogLogger,
  normalizeHost,
  removeStaleSocket,
  type LookupFn,
} from '@tensorfold/core';
import { ServeAuthenticator } from './auth.js';
import { parseServeConfig, type ServeConfig } from './config.js';
import { BackendPool, type PoolSnapshot } from './pool.js';
import { evaluateOperatorPreflight, type OperatorPreflightReport } from './preflight.js';
import { writeJsonError } from './proxy-stream.js';
import {
  bindServeListeners,
  closeHttpServer,
  dispatchAdapterHandlers,
  isAllowedHostHeader,
} from './server-net.js';
import { dispatchBuiltinRoute, type RouteRuntime } from './server-routes.js';
import {
  ServeError,
  type ServeListenAddress,
  type ServeRouteHandler,
  type SwarmInferenceHandler,
  type TensorFoldServeOptions,
} from './types.js';

export { ServeError, type ServeErrorCode } from './types.js';
export type {
  InferenceEndpoint,
  ServeListenAddress,
  ServeRouteHandler,
  SwarmInferenceHandler,
  SwarmRouteContext,
  TensorFoldServeOptions,
} from './types.js';

export class TensorFoldServe {
  readonly config: ServeConfig;
  readonly pool: BackendPool;
  readonly authenticator: ServeAuthenticator;
  private readonly logger: ZeroLogLogger;
  private readonly lookup?: LookupFn;
  private readonly swarmHandler?: SwarmInferenceHandler;
  private readonly adapterHandlers: readonly ServeRouteHandler[];
  private readonly allowedHosts: ReadonlySet<string>;
  private readonly now: () => number;
  private readonly skipInitialProbe: boolean;
  private readonly activeRequests = new Set<Promise<void>>();
  private tcpServer: http.Server | null = null;
  private unixServer: http.Server | null = null;
  private unixSocketBound = false;
  private probeTimer: ReturnType<typeof setInterval> | null = null;
  private probeAbortController = new AbortController();
  private activeProbe: Promise<unknown> | null = null;
  private shuttingDown = false;
  private stopped = false;
  private startPromise: Promise<ServeListenAddress> | null = null;
  private stopPromise: Promise<void> | null = null;
  private hardAbortController = new AbortController();
  private listenAddress: ServeListenAddress | null = null;

  constructor(options: TensorFoldServeOptions) {
    this.config = parseServeConfig(options.config);
    this.now = options.now ?? Date.now;
    this.lookup = options.lookup;
    this.swarmHandler = options.swarmHandler;
    this.adapterHandlers = Object.freeze([...(options.adapterHandlers ?? [])]);
    const allowed = new Set<string>(this.config.allowedHosts ?? []);
    for (const h of options.allowedHosts ?? []) {
      const norm = normalizeHost(h);
      if (norm.length > 0) allowed.add(norm);
    }
    this.allowedHosts = allowed;
    this.skipInitialProbe = options.skipInitialProbe ?? false;
    this.logger = options.logger ?? new ZeroLogLogger({ service: 'tensorfold-serve', onForbiddenKey: 'redact' });
    this.authenticator = new ServeAuthenticator(this.config.auth, { now: this.now });
    this.pool = new BackendPool(this.config, { now: this.now, lookup: this.lookup, logger: this.logger });
  }

  getPreflightReport(): OperatorPreflightReport { return evaluateOperatorPreflight(this.config, new Date(this.now())); }
  address(): ServeListenAddress | null { return this.listenAddress; }

  getPoolSnapshot(): PoolSnapshot {
    const snap = this.pool.getSnapshot();
    if (!this.shuttingDown && !this.stopped) return snap;
    const stageState = this.stopped ? 'paused' : 'draining';
    const headerStageState = this.stopped ? 'STAGE_PAUSED' : 'STAGE_DRAINING';
    const backends = Object.freeze(
      snap.backends.map((b) => (b.stageState === 'active' ? Object.freeze({ ...b, stageState }) : b)),
    );
    return Object.freeze({ ...snap, stageState, headerStageState, activeBackends: 0, backends });
  }

  private createRouteRuntime(): RouteRuntime {
    return {
      config: this.config, pool: this.pool, authenticator: this.authenticator, logger: this.logger,
      lookup: this.lookup, swarmHandler: this.swarmHandler, isShuttingDown: () => this.shuttingDown,
      getPoolSnapshot: () => this.getPoolSnapshot(), hardAbortSignal: this.hardAbortController.signal,
    };
  }

  private async dispatch(req: http.IncomingMessage, res: http.ServerResponse, isTcp: boolean): Promise<void> {
    if (!isAllowedHostHeader(req, isTcp, this.config, this.allowedHosts)) {
      writeJsonError(res, 421, 'invalid_host', 'Host header rejected');
      return;
    }
    const method = (req.method ?? 'GET').toUpperCase();
    let url: URL;
    try { url = new URL(req.url ?? '/', 'http://tensorfold.local'); } catch {
      writeJsonError(res, 400, 'invalid_url', 'Malformed request target');
      return;
    }
    if (await dispatchBuiltinRoute(this.createRouteRuntime(), method, url.pathname, url, req, res)) return;
    if (await dispatchAdapterHandlers(this.adapterHandlers, req, res, this.logger)) return;
    writeJsonError(res, 404, 'not_found', 'Endpoint not found');
  }

  private makeHttpServer(isTcp: boolean): http.Server {
    const server = http.createServer((req, res) => {
      const task = this.dispatch(req, res, isTcp).catch(() => {
        if (!res.headersSent) writeJsonError(res, 500, 'internal_error', 'Internal server error');
      });
      this.activeRequests.add(task);
      void task.finally(() => { this.activeRequests.delete(task); });
    });
    server.requestTimeout = this.config.requestTimeoutMs + 5000;
    server.headersTimeout = Math.min(15_000, this.config.requestTimeoutMs);
    return server;
  }

  start(): Promise<ServeListenAddress> {
    if (this.shuttingDown || this.stopped || this.authenticator.isZeroized) {
      return Promise.reject(new ServeError('AlreadyStopped', 'TensorFoldServe cannot be started after stop()'));
    }
    if (this.tcpServer || this.unixServer) return Promise.resolve(this.listenAddress!);
    if (this.startPromise) return this.startPromise;
    const p = this.performStart().finally(() => { if (this.startPromise === p) this.startPromise = null; });
    this.startPromise = p;
    return p;
  }

  private async performStart(): Promise<ServeListenAddress> {
    this.hardAbortController = new AbortController();
    this.probeAbortController = new AbortController();
    if (!this.skipInitialProbe) {
      const p = this.pool.probeAll({ force: true, signal: this.probeAbortController.signal });
      this.activeProbe = p;
      try { await p; } finally { if (this.activeProbe === p) this.activeProbe = null; }
      if (this.shuttingDown || this.stopped) throw new ServeError('AlreadyStopped', 'Server stopped during startup');
    }
    const bound = await bindServeListeners(this.config, (isTcp) => this.makeHttpServer(isTcp));
    if (this.shuttingDown || this.stopped) {
      const boundServers = [bound.tcpServer, bound.unixServer].filter((s): s is http.Server => s !== null);
      await Promise.all(boundServers.map((s) => closeHttpServer(s, true, 0)));
      if (bound.unixSocketBound && this.config.unixSocketPath) {
        await removeStaleSocket(this.config.unixSocketPath).catch(() => {});
      }
      throw new ServeError('AlreadyStopped', 'Server stopped during startup');
    }
    this.tcpServer = bound.tcpServer;
    this.unixServer = bound.unixServer;
    this.unixSocketBound = bound.unixSocketBound;
    this.listenAddress = bound.listenAddress;
    this.probeTimer = setInterval(() => {
      if (this.shuttingDown || this.stopped || this.activeProbe) return;
      const p = this.pool.probeAll({ signal: this.probeAbortController.signal })
        .finally(() => { if (this.activeProbe === p) this.activeProbe = null; });
      this.activeProbe = p;
    }, this.config.probeIntervalMs);
    this.probeTimer.unref();
    const snap = this.getPoolSnapshot();
    this.logger.info('serve_started', { activeBackends: snap.activeBackends, totalBackends: snap.totalBackends, stageState: snap.headerStageState });
    return this.listenAddress;
  }

  private async waitForDrain(): Promise<boolean> {
    if (this.activeRequests.size === 0) return true;
    if (this.config.drainTimeoutMs === 0) { this.hardAbortController.abort(); return false; }
    let timer: ReturnType<typeof setTimeout> | undefined;
    const allDone = Promise.allSettled(Array.from(this.activeRequests)).then(() => true);
    const timedOut = new Promise<boolean>((resolve) => {
      timer = setTimeout(() => resolve(false), this.config.drainTimeoutMs);
      timer.unref();
    });
    const drained = await Promise.race([allDone, timedOut]);
    if (timer !== undefined) clearTimeout(timer);
    if (!drained) this.hardAbortController.abort();
    return drained;
  }

  stop(): Promise<void> {
    if (this.stopPromise) return this.stopPromise;
    if (this.stopped) return Promise.resolve();
    this.stopPromise = this.performStop().finally(() => { this.stopPromise = null; });
    return this.stopPromise;
  }

  private async performStop(): Promise<void> {
    this.shuttingDown = true;
    this.probeAbortController.abort();
    if (this.startPromise) await this.startPromise.catch(() => {});
    if (this.probeTimer) { clearInterval(this.probeTimer); this.probeTimer = null; }
    const servers = [this.tcpServer, this.unixServer].filter((s): s is http.Server => s !== null);
    if (servers.length === 0) {
      this.stopped = true;
      this.authenticator.zeroize();
      this.listenAddress = null;
      return;
    }
    this.logger.info('serve_draining', { activeRequests: this.activeRequests.size, stageState: 'STAGE_DRAINING' });
    const drained = await this.waitForDrain();
    if (this.activeProbe) {
      await Promise.race([this.activeProbe.catch(() => {}), new Promise<void>((r) => setTimeout(r, 100).unref())]);
    }
    this.tcpServer = null;
    this.unixServer = null;
    const graceMs = Math.min(250, Math.max(50, this.config.drainTimeoutMs));
    await Promise.all(servers.map((s) => closeHttpServer(s, !drained || this.hardAbortController.signal.aborted, graceMs)));
    if (this.unixSocketBound && this.config.unixSocketPath) {
      this.unixSocketBound = false;
      await removeStaleSocket(this.config.unixSocketPath);
    }
    this.stopped = true;
    this.authenticator.zeroize();
    this.listenAddress = null;
    this.logger.info('serve_stopped', { stageState: 'STAGE_PAUSED' });
  }
}
