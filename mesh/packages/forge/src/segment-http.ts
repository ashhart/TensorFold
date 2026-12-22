import { createHash, timingSafeEqual } from 'node:crypto';
import { isIP, type LookupFunction } from 'node:net';
import {
  BlockedAddressError,
  assertPublicAddress,
  createPinnedLookup,
  isLowerHex,
  normalizeHost,
  sanitizeErrorMessage,
  stripHostBrackets,
  type LookupFn,
  type ResolvedAddress,
} from '@tensorfold/core';
import {
  BLOCKED_ORIGIN_MSG,
  fetchViaCustomFetch,
  fetchViaPinnedNodeHttp,
  raceSegmentWithAbort,
} from './segment-http-fetch.js';
import { ForgeError, secureZero } from './types.js';

export interface OriginRangeRequest {
  readonly originUrl: string;
  readonly start: number;
  readonly endInclusive: number;
  readonly totalBytes: number;
  readonly expectedHashHex: string;
  readonly timeoutMs: number;
  readonly allowPrivateAddresses: boolean;
  readonly lookup?: LookupFn;
  readonly fetchImpl?: typeof globalThis.fetch;
  readonly signal?: AbortSignal;
}

export const raceWithAbort = raceSegmentWithAbort;

export function verifySegmentBytes(data: Uint8Array, expectedHashHex: string, expectedLen: number): boolean {
  if (
    !(data instanceof Uint8Array) ||
    !Number.isSafeInteger(expectedLen) ||
    expectedLen < 0 ||
    data.byteLength !== expectedLen ||
    !isLowerHex(expectedHashHex, 64)
  ) {
    return false;
  }
  return timingSafeEqual(createHash('sha256').update(data).digest(), Buffer.from(expectedHashHex, 'hex'));
}

function validateOriginRangeRequest(req: OriginRangeRequest): { parsed: URL; expectedLen: number } {
  if (!Number.isSafeInteger(req.totalBytes) || req.totalBytes < 1) {
    throw new ForgeError('InvalidRange', 'totalBytes must be a positive safe integer');
  }
  if (
    !Number.isSafeInteger(req.start) ||
    !Number.isSafeInteger(req.endInclusive) ||
    req.start < 0 ||
    req.start > req.endInclusive ||
    req.endInclusive >= req.totalBytes
  ) {
    throw new ForgeError('InvalidRange', 'Invalid segment byte range');
  }
  if (typeof req.expectedHashHex !== 'string' || !isLowerHex(req.expectedHashHex, 64)) {
    throw new ForgeError('InvalidInput', 'expectedHashHex must be 64-char lowercase hex');
  }
  if (typeof req.timeoutMs !== 'number' || !Number.isFinite(req.timeoutMs) || req.timeoutMs <= 0) {
    throw new ForgeError('Timeout', 'timeoutMs must be finite > 0');
  }
  let parsed: URL;
  try { parsed = new URL(req.originUrl); } catch { throw new ForgeError('InvalidOriginUrl', 'Malformed originUrl'); }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.username || parsed.password) {
    throw new ForgeError('InvalidOriginUrl', 'originUrl must be http(s) without credentials');
  }
  if (parsed.port) {
    const p = Number(parsed.port);
    if (!Number.isInteger(p) || p < 1 || p > 65_535) throw new ForgeError('InvalidOriginUrl', 'Invalid port');
  }
  return { parsed, expectedLen: req.endInclusive - req.start + 1 };
}

export async function fetchOriginSegmentRange(req: OriginRangeRequest): Promise<Uint8Array> {
  const { parsed, expectedLen } = validateOriginRangeRequest(req);
  const controller = new AbortController();
  let timedOut = false;
  const onExternalAbort = (): void => controller.abort();
  if (req.signal) {
    if (req.signal.aborted) throw new ForgeError('Timeout', 'Segment fetch aborted');
    req.signal.addEventListener('abort', onExternalAbort, { once: true });
  }
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, req.timeoutMs);

  try {
    let pinnedLookup: LookupFunction | undefined;
    if (!req.allowPrivateAddresses) {
      let resolved: readonly ResolvedAddress[];
      try {
        resolved = await raceSegmentWithAbort(assertPublicAddress(parsed.hostname, req.lookup), controller.signal);
      } catch (err) {
        if (err instanceof ForgeError) throw err;
        if (err instanceof BlockedAddressError) throw new ForgeError('BlockedOrigin', BLOCKED_ORIGIN_MSG);
        throw new ForgeError('BlockedOrigin', BLOCKED_ORIGIN_MSG);
      }
      pinnedLookup = createPinnedLookup(parsed.hostname, resolved);
    } else if (req.lookup && !isIP(stripHostBrackets(parsed.hostname))) {
      const resolved = await raceSegmentWithAbort(req.lookup(normalizeHost(parsed.hostname)), controller.signal);
      if (resolved.length === 0) throw new ForgeError('SegmentFetchFailed', 'DNS lookup returned no addresses');
      pinnedLookup = createPinnedLookup(parsed.hostname, resolved);
    }

    const buf = req.fetchImpl
      ? await fetchViaCustomFetch(parsed, req, expectedLen, controller.signal, () => timedOut)
      : await fetchViaPinnedNodeHttp(parsed, req, expectedLen, pinnedLookup, controller.signal, () => timedOut);

    if (!verifySegmentBytes(buf, req.expectedHashHex, expectedLen)) {
      secureZero(buf);
      throw new ForgeError('SegmentVerificationFailed', 'Origin segment SHA-256 mismatch');
    }
    return buf;
  } catch (err) {
    if (err instanceof ForgeError) throw err;
    throw new ForgeError(timedOut || controller.signal.aborted ? 'Timeout' : 'SegmentFetchFailed', sanitizeErrorMessage(err));
  } finally {
    clearTimeout(timer);
    if (req.signal) req.signal.removeEventListener('abort', onExternalAbort);
  }
}
