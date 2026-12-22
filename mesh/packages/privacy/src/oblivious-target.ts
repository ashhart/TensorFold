import { lookup as dnsLookup } from 'node:dns/promises';
import type { LookupAddress } from 'node:dns';
import { isIP, type LookupFunction } from 'node:net';
import {
  assertPublicAddress,
  createPinnedLookup,
  isBlockedHost,
  normalizeHost,
  stripHostBrackets,
  type LookupFn,
  type ResolvedAddress,
} from '@tensorfold/core';
import { MAX_TARGET_URL_BYTES, ObliviousRelayError } from './oblivious-crypto.js';

export interface RelayTargetValidationOptions {
  readonly allowLocalTargets?: boolean;
  readonly requireHttps?: boolean;
  readonly lookupFn?: LookupFn;
}

export interface PinnedRelayRequestOptions {
  readonly lookup: LookupFunction;
  readonly agent: false;
}

export interface ValidatedRelayTarget {
  readonly url: string;
  readonly parsedUrl: URL;
  readonly resolvedAddresses: readonly ResolvedAddress[];
  readonly pinnedLookup: LookupFunction;
  readonly agent: false;
}

export function parseTargetSyntax(target: string, requireHttps = false): URL {
  if (typeof target !== 'string' || target.length === 0 || /[\x00-\x1f\x7f]/.test(target)) {
    throw new ObliviousRelayError('InvalidTarget', 'Target URL is empty or contains control characters');
  }
  if (Buffer.byteLength(target, 'utf8') > MAX_TARGET_URL_BYTES) {
    throw new ObliviousRelayError('InvalidTarget', 'Target URL exceeds maximum byte length');
  }
  let parsed: URL;
  try {
    parsed = new URL(target);
  } catch {
    throw new ObliviousRelayError('InvalidTarget', 'Malformed target URL');
  }
  const okProto = requireHttps ? parsed.protocol === 'https:' : parsed.protocol === 'https:' || parsed.protocol === 'http:';
  if (!okProto || parsed.username.length > 0 || parsed.password.length > 0) {
    throw new ObliviousRelayError('InvalidTarget', 'Disallowed protocol or embedded credentials in target URL');
  }
  return parsed;
}

export function createPinnedRelayLookup(
  resolvedAddresses: readonly ResolvedAddress[],
  expectedHostname?: string,
): LookupFunction {
  const fixed = expectedHostname !== undefined
    ? createPinnedLookup(expectedHostname, resolvedAddresses)
    : undefined;
  return (hostname, options, callback) => {
    const inner = fixed ?? createPinnedLookup(hostname, resolvedAddresses);
    inner(hostname, options, (err, address, family) => {
      if (err) {
        callback(new ObliviousRelayError('BlockedTarget', err.message, { cause: err }), '', 4);
        return;
      }
      if (Array.isArray(address)) {
        (callback as (e: NodeJS.ErrnoException | null, addresses: LookupAddress[]) => void)(null, address);
      } else {
        callback(null, address, family);
      }
    });
  };
}

export function createPinnedRelayRequestOptions(
  target: ValidatedRelayTarget | { readonly pinnedLookup: LookupFunction },
): PinnedRelayRequestOptions {
  if (!target || typeof target.pinnedLookup !== 'function') {
    throw new ObliviousRelayError('InvalidConfig', 'target.pinnedLookup must be a lookup function');
  }
  return { lookup: target.pinnedLookup, agent: false };
}

async function resolveLocalHost(cleanHost: string, lookupFn?: LookupFn): Promise<readonly ResolvedAddress[]> {
  const unbracketed = stripHostBrackets(cleanHost);
  const ipFamily = isIP(unbracketed);
  if (ipFamily === 4 || ipFamily === 6) {
    return [{ address: unbracketed, family: ipFamily }];
  }
  if (lookupFn) {
    return await lookupFn(unbracketed);
  }
  if (unbracketed === 'localhost') {
    return [
      { address: '127.0.0.1', family: 4 },
      { address: '::1', family: 6 },
    ];
  }
  const results = await dnsLookup(unbracketed, { all: true, verbatim: true });
  return results.map((r) => ({ address: r.address, family: r.family === 6 ? 6 : 4 }));
}

export async function validateRelayTarget(
  target: string,
  options: RelayTargetValidationOptions = {},
): Promise<ValidatedRelayTarget> {
  const parsed = parseTargetSyntax(target, options.requireHttps ?? false);
  let resolvedAddresses: readonly ResolvedAddress[];
  if (options.allowLocalTargets === true) {
    const clean = normalizeHost(parsed.hostname);
    try {
      resolvedAddresses = await resolveLocalHost(clean, options.lookupFn);
    } catch (err) {
      throw new ObliviousRelayError('BlockedTarget', `Local target resolution failed: ${parsed.hostname}`, { cause: err });
    }
    if (!Array.isArray(resolvedAddresses) || resolvedAddresses.length === 0) {
      throw new ObliviousRelayError('BlockedTarget', `Local target resolved to no addresses: ${parsed.hostname}`);
    }
  } else {
    if (isBlockedHost(parsed.hostname)) {
      throw new ObliviousRelayError('BlockedTarget', `Target host is blocked: ${parsed.hostname}`);
    }
    try {
      resolvedAddresses = await assertPublicAddress(parsed.hostname, options.lookupFn);
    } catch (err) {
      throw new ObliviousRelayError('BlockedTarget', `Target failed public address check: ${parsed.hostname}`, { cause: err });
    }
  }
  const pinnedLookup = createPinnedRelayLookup(resolvedAddresses, parsed.hostname);
  return { url: parsed.href, parsedUrl: parsed, resolvedAddresses, pinnedLookup, agent: false };
}
