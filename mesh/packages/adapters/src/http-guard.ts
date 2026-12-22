import type { IncomingMessage, ServerResponse } from 'node:http';
import {
  extractHostHeaderHostname,
  hasDuplicateHostHeader,
  isLoopbackHost,
  isLoopbackLocalAddr,
  normalizeHost,
  sanitizeErrorMessage,
  stripHostBrackets,
} from '@tensorfold/core';
import type { AdapterHttpHandler } from './adapter.js';
import {
  AdapterValidationError,
  parseAdapterRequest,
  writeAdapterJson,
} from './header-utils.js';

const FORBIDDEN_HOST_ENTRY_RE = /[\s\x00-\x1f\x7f/@\\?#%]/;

export interface AdapterHttpGuardOptions {
  readonly allowedHosts?: ReadonlySet<string>;
  readonly extraErrorFields?: Readonly<Record<string, unknown>>;
}

export interface GuardedRouteContext {
  readonly req: IncomingMessage;
  readonly res: ServerResponse;
  readonly method: string;
  readonly url: URL;
  readonly path: string;
}

export interface GuardedAdapterHandlerOptions extends AdapterHttpGuardOptions {
  readonly match: (method: string, path: string) => boolean;
  readonly handle: (ctx: GuardedRouteContext) => Promise<void> | void;
}

export function normalizeAllowedHosts(hosts: readonly string[]): ReadonlySet<string> {
  if (!Array.isArray(hosts) || hosts.length === 0) {
    throw new AdapterValidationError('InvalidAllowedHosts', 'allowedHosts must be a non-empty array');
  }
  const out = new Set<string>();
  for (const h of hosts) {
    if (typeof h !== 'string') {
      throw new AdapterValidationError('InvalidAllowedHosts', 'allowedHosts entries must be strings');
    }
    const trimmed = h.trim();
    if (trimmed.length === 0 || FORBIDDEN_HOST_ENTRY_RE.test(trimmed)) {
      throw new AdapterValidationError('InvalidAllowedHosts', 'Invalid allowedHosts entry');
    }
    const unbracketed = stripHostBrackets(trimmed);
    if (unbracketed.includes('[') || unbracketed.includes(']')) {
      throw new AdapterValidationError('InvalidAllowedHosts', 'Invalid allowedHosts entry');
    }
    const clean = normalizeHost(trimmed);
    if (clean.length === 0 || FORBIDDEN_HOST_ENTRY_RE.test(clean)) {
      throw new AdapterValidationError('InvalidAllowedHosts', 'Invalid allowedHosts entry');
    }
    out.add(clean);
  }
  return out;
}

export function isHostAllowedForRequest(
  req: IncomingMessage,
  allowedHosts?: ReadonlySet<string>,
): boolean {
  if (hasDuplicateHostHeader(req)) {
    return false;
  }
  const enforceLoopback =
    allowedHosts === undefined && isLoopbackLocalAddr(req.socket?.localAddress);
  if (allowedHosts === undefined && !enforceLoopback) {
    return true;
  }
  const rawHost = req.headers.host;
  if (typeof rawHost !== 'string') return false;
  const hostName = extractHostHeaderHostname(rawHost);
  if (hostName === null) return false;
  if (allowedHosts !== undefined) {
    return allowedHosts.has(hostName);
  }
  return isLoopbackHost(hostName);
}

export function enforceLoopbackHostGuard(
  req: IncomingMessage,
  res: ServerResponse,
  options: AdapterHttpGuardOptions = {},
): boolean {
  if (isHostAllowedForRequest(req, options.allowedHosts)) {
    return true;
  }
  writeAdapterJson(res, 421, {
    error: 'invalid_host',
    message: 'Disallowed Host header',
    ...(options.extraErrorFields ?? {}),
  });
  return false;
}

export function createGuardedAdapterHandler(
  options: GuardedAdapterHandlerOptions,
): AdapterHttpHandler {
  return async (req, res) => {
    const parsed = parseAdapterRequest(req);
    if (!parsed) return false;
    const path = parsed.url.pathname;
    if (!options.match(parsed.method, path)) return false;
    try {
      if (!enforceLoopbackHostGuard(req, res, options)) {
        return true;
      }
      await options.handle({
        req,
        res,
        method: parsed.method,
        url: parsed.url,
        path,
      });
      return true;
    } catch (err) {
      if (!res.headersSent) {
        writeAdapterJson(res, 500, {
          error: 'internal_error',
          message: sanitizeErrorMessage(err),
          ...(options.extraErrorFields ?? {}),
        });
      }
      return true;
    }
  };
}
