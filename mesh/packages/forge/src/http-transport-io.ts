import type * as http from 'node:http';
import type { LookupAddress } from 'node:dns';
import type { LookupFunction } from 'node:net';
import {
  UnixSocketError,
  bindPrivateUnixSocket as coreBindPrivateUnixSocket,
  createPinnedLookup,
  extractHostHeaderHostname,
  isLoopbackHost,
  isLoopbackLocalAddr,
  normalizeHost,
  removeStaleSocket,
  sanitizeErrorMessage,
  stripHostBrackets,
  type ResolvedAddress,
} from '@tensorfold/core';
import { ObliviousRelayError } from '@tensorfold/privacy';
import { ForgeCoordinatorError } from './coordinator.js';
import {
  FORGE_MAX_FRAME_BYTES,
  FORGE_MAX_HEADER_BYTES,
  FORGE_RELAY_RPC_OVERHEAD_BYTES,
  ForgeError,
  parseJsonStrict,
} from './types.js';

export {
  decodeRoundCheckpointFrame,
  encodeRoundCheckpointFrame,
} from './checkpoint-codec.js';
export {
  concatAndZeroizeChunks,
  listenServer,
  parseStrictContentLength,
  raceWithAbort,
  readFetchBodyBounded,
  readIncomingBody,
  writeResponse,
  zeroizeChunks,
} from './http-transport-body.js';
export {
  decodeRelayRpcRequest,
  decodeRelayRpcResponse,
  deserializeVoucherFromJson,
  encodeRelayRpcRequest,
  encodeRelayRpcResponse,
  serializeVoucherForJson,
  type RelayRpcRequest,
  type RelayRpcResponse,
} from './relay-rpc-codec.js';
export {
  extractHostHeaderHostname,
  isLoopbackHost,
  isLoopbackLocalAddr,
  normalizeHost,
  removeStaleSocket,
  stripHostBrackets,
};

export const FORGE_HTTP_MAX_JSON_BYTES = FORGE_MAX_HEADER_BYTES;
export const FORGE_HTTP_MAX_BINARY_BYTES = FORGE_MAX_FRAME_BYTES;
export const FORGE_RELAY_MAX_REPLY_BYTES = FORGE_MAX_FRAME_BYTES + FORGE_RELAY_RPC_OVERHEAD_BYTES;
export const FORGE_DEFAULT_HTTP_TIMEOUT_MS = 15_000;
export const BLOCKED_ORIGIN_MESSAGE = 'Origin address blocked by egress policy';

const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true });

export type ForgeTransportErrorCode =
  | 'InvalidConfig'
  | 'BlockedOrigin'
  | 'PayloadTooLarge'
  | 'Timeout'
  | 'HttpError'
  | 'InvalidResponse'
  | 'RelayError';

export class ForgeTransportError extends Error {
  readonly code: ForgeTransportErrorCode;
  readonly statusCode?: number;

  constructor(code: ForgeTransportErrorCode, message?: string, statusCode?: number) {
    super(message ?? `Forge transport error: ${code}`);
    this.name = 'ForgeTransportError';
    this.code = code;
    this.statusCode = statusCode;
  }
}

export function isJsonContentType(headers: Record<string, string>): boolean {
  const ct = (headers['content-type'] ?? '').split(';')[0]?.trim().toLowerCase();
  return ct === 'application/json';
}

export function isOctetStreamContentType(headers: Record<string, string>): boolean {
  const ct = (headers['content-type'] ?? '').split(';')[0]?.trim().toLowerCase();
  return ct === 'application/octet-stream';
}

export function normalizeHostAllowlist(hosts: readonly string[], label: string): ReadonlySet<string> {
  const normalized = new Set<string>();
  for (const h of hosts) {
    const clean = normalizeHost(String(h));
    if (clean.length === 0 || /[\s\x00-\x1f\x7f/@\\]/.test(clean)) {
      throw new ForgeTransportError('InvalidConfig', `Invalid ${label} entry`);
    }
    normalized.add(clean);
  }
  return normalized;
}

export function createPinnedHostLookup(
  resolved: readonly ResolvedAddress[],
  expectedHostname: string,
): LookupFunction {
  const inner = createPinnedLookup(expectedHostname, resolved);
  return (hostname, options, callback) => {
    inner(hostname, options, ((err: NodeJS.ErrnoException | null, addrOrList: string | LookupAddress[], family?: number) => {
      if (err) {
        callback(new ForgeTransportError('BlockedOrigin', BLOCKED_ORIGIN_MESSAGE, 403), '', 4);
        return;
      }
      if (Array.isArray(addrOrList)) {
        (callback as (e: NodeJS.ErrnoException | null, addresses: LookupAddress[]) => void)(null, addrOrList);
      } else {
        callback(null, addrOrList, family ?? 4);
      }
    }) as Parameters<LookupFunction>[2]);
  };
}

export function decodeUtf8Strict(bytes: Uint8Array): string {
  try {
    return UTF8_DECODER.decode(bytes);
  } catch {
    throw new ForgeError('InvalidInput', 'Payload is not valid UTF-8');
  }
}

export function parseJsonObjectStrict(bytes: Uint8Array): Record<string, unknown> {
  const parsed = parseJsonStrict(decodeUtf8Strict(bytes));
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new ForgeError('InvalidInput', 'JSON body must be an object');
  }
  return parsed as Record<string, unknown>;
}

export function mapErrorToHttpStatus(err: unknown): number {
  if (err instanceof ForgeTransportError) {
    if (err.statusCode !== undefined) return err.statusCode;
    if (err.code === 'PayloadTooLarge') return 413;
    if (err.code === 'Timeout') return 504;
    if (err.code === 'BlockedOrigin') return 403;
    return 400;
  }
  if (err instanceof ObliviousRelayError) {
    if (err.code === 'EnvelopeTooLarge') return 413;
    if (err.code === 'BlockedTarget' || err.code === 'ReplayDetected' || err.code === 'AuthenticationFailed') return 403;
    return 400;
  }
  if (err instanceof ForgeError) {
    if (err.code === 'FrameTooLarge' || err.code === 'HeaderTooLarge') return 413;
    if (err.code === 'CapacityExceeded') return 503;
    return 400;
  }
  if (err instanceof ForgeCoordinatorError) {
    if (err.code === 'JobNotFound' || err.code === 'LeaseNotFound' || err.code === 'PowNotEnabled' || err.code === 'CheckpointNotFound') return 404;
    if (err.code === 'WorkerChoked' || err.code === 'UnauthorizedWorker' || err.code === 'SybilCheckFailed' || err.code === 'PrivacyTierNotSatisfied') return 403;
    if (err.code === 'LeaseLimitReached') return 429;
    if (err.code === 'ReceiptStoreFull') return 503;
    if (err.code === 'JobAlreadyExists' || err.code === 'JobCompleted' || err.code === 'JobExpired' || err.code === 'LeaseExpired' || err.code === 'LeaseClosed' || err.code === 'DuplicateClaimRequest' || err.code === 'SubmissionInProgress') return 409;
    return 400;
  }
  return 500;
}

export function sanitizeTransportError(err: unknown): string {
  if (err instanceof ObliviousRelayError) {
    switch (err.code) {
      case 'BlockedTarget': return 'Relay target blocked by egress policy';
      case 'ReplayDetected': return 'Relay replay detected';
      case 'AuthenticationFailed': return 'Relay authentication failed';
      case 'EnvelopeTooLarge': return 'Relay envelope too large';
      case 'InvalidTarget': return 'Invalid relay target';
      default: return 'Invalid relay envelope';
    }
  }
  if (err instanceof ForgeTransportError && err.code === 'BlockedOrigin') {
    return BLOCKED_ORIGIN_MESSAGE;
  }
  return sanitizeErrorMessage(err);
}

export async function bindPrivateUnixSocket(server: http.Server, socketPath: string): Promise<void> {
  try {
    await coreBindPrivateUnixSocket(server, socketPath);
  } catch (err) {
    if (err instanceof UnixSocketError) {
      throw new ForgeTransportError('InvalidConfig', err.message);
    }
    throw err;
  }
}
