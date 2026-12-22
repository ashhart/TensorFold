import type * as http from 'node:http';
import {
  bindPrivateUnixSocket,
  extractHostHeaderHostname,
  hasDuplicateHostHeader,
  isLoopbackHost,
  isLoopbackLocalAddr,
  normalizeHost,
  removeStaleSocket,
  sanitizeErrorMessage,
  type ZeroLogLogger,
} from '@tensorfold/core';
import { hasConfiguredAuth, isUnixSocketOnly, type ServeConfig } from './config.js';
import { writeJsonError } from './proxy-stream.js';
import type { ServeListenAddress, ServeRouteHandler } from './types.js';

export interface BoundListeners {
  readonly tcpServer: http.Server | null;
  readonly unixServer: http.Server | null;
  readonly unixSocketBound: boolean;
  readonly listenAddress: ServeListenAddress;
}

export async function bindServeListeners(
  config: ServeConfig,
  makeServer: (isTcp: boolean) => http.Server,
): Promise<BoundListeners> {
  let host: string | undefined;
  let port: number | undefined;
  let unixSocketPath: string | undefined;
  let tcpServer: http.Server | null = null;
  let unixServer: http.Server | null = null;
  let unixSocketBound = false;
  const createdServers: http.Server[] = [];
  try {
    if (!isUnixSocketOnly(config) && config.host.length > 0) {
      const server = makeServer(true);
      createdServers.push(server);
      await listenTcpAsync(server, config.port, config.host);
      const addr = server.address();
      if (addr && typeof addr === 'object') { host = addr.address; port = addr.port; }
      tcpServer = server;
    }
    if (config.unixSocketPath) {
      const server = makeServer(false);
      createdServers.push(server);
      await bindPrivateUnixSocket(server, config.unixSocketPath);
      unixSocketBound = true;
      unixSocketPath = config.unixSocketPath;
      unixServer = server;
    }
  } catch (err) {
    await Promise.all(createdServers.map((s) => (s.listening ? closeHttpServer(s, true, 0) : Promise.resolve())));
    if (unixSocketBound && config.unixSocketPath) {
      await removeStaleSocket(config.unixSocketPath).catch(() => {});
    }
    throw err;
  }
  const urlHost = host?.includes(':') ? `[${host}]` : host;
  const listenAddress = Object.freeze({
    host,
    port,
    unixSocketPath,
    url: urlHost !== undefined && port !== undefined ? `http://${urlHost}:${port}` : undefined,
  });
  return { tcpServer, unixServer, unixSocketBound, listenAddress };
}

export function listenTcpAsync(server: http.Server, port: number, host: string): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => { server.removeListener('error', reject); resolve(); });
  });
}

export function closeHttpServer(server: http.Server, forceImmediately: boolean, graceMs: number): Promise<void> {
  return new Promise<void>((resolve) => {
    let fallback: ReturnType<typeof setTimeout> | undefined;
    server.close(() => {
      if (fallback !== undefined) clearTimeout(fallback);
      resolve();
    });
    server.closeIdleConnections?.();
    if (forceImmediately) {
      server.closeAllConnections?.();
    } else {
      fallback = setTimeout(() => { server.closeAllConnections?.(); }, graceMs);
      fallback.unref();
    }
  });
}

export function isAllowedHostHeader(
  req: http.IncomingMessage,
  isTcp: boolean,
  config: ServeConfig,
  allowedHosts: ReadonlySet<string>,
): boolean {
  if (hasDuplicateHostHeader(req)) return false;
  if (!isTcp) return true;
  const enforceLoopback =
    isLoopbackHost(config.host) ||
    (req.socket.localAddress !== undefined && isLoopbackLocalAddr(req.socket.localAddress) && !hasConfiguredAuth(config.auth));
  if (!enforceLoopback && allowedHosts.size === 0) return true;
  const rawHost = req.headers.host;
  if (typeof rawHost !== 'string') return false;
  const hostname = extractHostHeaderHostname(rawHost);
  if (hostname === null) return false;
  if (allowedHosts.has(normalizeHost(hostname))) return true;
  return enforceLoopback && isLoopbackHost(hostname);
}

export async function dispatchAdapterHandlers(
  handlers: readonly ServeRouteHandler[],
  req: http.IncomingMessage,
  res: http.ServerResponse,
  logger: ZeroLogLogger,
): Promise<boolean> {
  for (const handler of handlers) {
    try {
      const handled = await handler.handleRequest(req, res);
      if (handled || res.headersSent || res.writableEnded) return true;
    } catch (err) {
      logger.error('adapter_handler_error', {
        handler: handler.name ?? 'anonymous',
        error: sanitizeErrorMessage(err),
      });
      if (!res.headersSent && !res.writableEnded) {
        writeJsonError(res, 500, 'adapter_handler_error', 'Adapter route handler failed');
      }
      return true;
    }
  }
  return false;
}
