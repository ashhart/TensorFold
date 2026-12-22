import { lookup as dnsLookup } from 'node:dns/promises';
import type { LookupAddress, LookupOptions } from 'node:dns';
import type { LookupFunction } from 'node:net';
import { parseIpv4Uint32, parseIpv6Groups, stripHostBrackets } from './net-utils.js';

export interface ResolvedAddress {
  readonly address: string;
  readonly family: 4 | 6;
}

export type LookupFn = (hostname: string) => Promise<readonly ResolvedAddress[]>;

export class BlockedAddressError extends Error {
  readonly target: string;
  readonly reason: string;
  constructor(target: string, reason: string) {
    super(`Blocked address "${target}": ${reason}`);
    this.name = 'BlockedAddressError';
    this.target = target;
    this.reason = reason;
  }
}

const NUMERIC_LITERAL_RE = /^(?:0x[0-9a-f]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-f]+|0[0-7]+|\d+)){0,3}$/i;

const BLOCKED_HOST_EXACT = new Set([
  'localhost',
  'localhost.localdomain',
  'ip6-localhost',
  'ip6-loopback',
  'metadata.google.internal',
  'metadata.goog',
  'instance-data',
]);

const BLOCKED_HOST_SUFFIXES = [
  '.localhost',
  '.local',
  '.internal',
  '.localdomain',
  '.home.arpa',
  '.lan',
  '.intranet',
  '.corp',
  '.home',
];

function isForbiddenIpv4Int(v4: number): boolean {
  const a = (v4 >>> 24) & 0xff;
  const b = (v4 >>> 16) & 0xff;
  const c = (v4 >>> 8) & 0xff;
  if (a === 0) return true; // 0.0.0.0/8
  if (a === 10) return true; // 10.0.0.0/8 RFC1918
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT
  if (a === 127) return true; // 127.0.0.0/8 loopback
  if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local / cloud metadata
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 RFC1918
  if (a === 192 && b === 0 && c === 0) return true; // 192.0.0.0/24 IETF protocol
  if (a === 192 && b === 0 && c === 2) return true; // 192.0.2.0/24 TEST-NET-1
  if (a === 192 && b === 88 && c === 99) return true; // 192.88.99.0/24 deprecated 6to4 anycast
  if (a === 192 && b === 168) return true; // 192.168.0.0/16 RFC1918
  if (a === 198 && (b === 18 || b === 19)) return true; // 198.18.0.0/15 benchmarking
  if (a === 198 && b === 51 && c === 100) return true; // 198.51.100.0/24 TEST-NET-2
  if (a === 203 && b === 0 && c === 113) return true; // 203.0.113.0/24 TEST-NET-3
  if (a >= 224) return true; // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved/broadcast
  return false;
}

function isForbiddenIpv6Groups(g: Uint16Array): boolean {
  const g0 = g[0]!, g1 = g[1]!, g2 = g[2]!, g3 = g[3]!, g4 = g[4]!, g5 = g[5]!, g6 = g[6]!, g7 = g[7]!;
  // ::/96 (covers ::, ::1, and IPv4-compatible ::w.x.y.z)
  if (g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0) return true;
  // ::ffff:0:0/96 (IPv4-mapped)
  if (g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0xffff) return true;
  // ::ffff:0:0:0/96 (IPv4-translated RFC 2765)
  if (g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0xffff && g5 === 0) return true;
  // 64:ff9b:1::/48 (entire RFC 8215 local-use NAT64 range)
  if (g0 === 0x0064 && g1 === 0xff9b && g2 === 0x0001) return true;
  // 64:ff9b::/96 (RFC 6052 well-known NAT64): block if embedded IPv4 is forbidden
  if (g0 === 0x0064 && g1 === 0xff9b && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0) {
    return isForbiddenIpv4Int(((g6 << 16) | g7) >>> 0);
  }
  if (g0 === 0x0100 && g1 === 0 && g2 === 0 && g3 === 0) return true; // 100::/64 discard-only
  if (g0 === 0x2001 && g1 === 0x0000) return true; // Teredo 2001::/32
  if (g0 === 0x2001 && g1 === 0x0002 && g2 === 0) return true; // 2001:2::/48 benchmarking
  if (g0 === 0x2001 && ((g1 & 0xfff0) === 0x0010 || (g1 & 0xfff0) === 0x0020)) return true; // ORCHID / ORCHIDv2 /28
  if (g0 === 0x2001 && g1 === 0x0db8) return true; // 2001:db8::/32 documentation
  if (g0 === 0x2002) return isForbiddenIpv4Int(((g1 << 16) | g2) >>> 0); // 6to4 embedded IPv4
  if (g0 === 0x3fff && (g1 & 0xf000) === 0) return true; // 3fff::/20 RFC 9637 documentation
  if (g0 === 0x5f00) return true; // 5f00::/16 RFC 9602 SRv6
  if ((g0 & 0xfe00) === 0xfc00) return true; // fc00::/7 ULA
  if ((g0 & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
  if ((g0 & 0xffc0) === 0xfec0) return true; // fec0::/10 site-local
  if ((g0 & 0xff00) === 0xff00) return true; // ff00::/8 multicast
  return false;
}

export function isForbiddenIp(ip: string): boolean {
  if (typeof ip !== 'string' || ip.length === 0 || /\s/.test(ip)) return true;
  const clean = stripHostBrackets(ip);
  if (clean.includes(':')) {
    const groups = parseIpv6Groups(clean);
    return groups === null ? true : isForbiddenIpv6Groups(groups);
  }
  const v4 = parseIpv4Uint32(clean);
  return v4 === null ? true : isForbiddenIpv4Int(v4);
}

export function isBlockedHost(host: string): boolean {
  if (typeof host !== 'string' || host.length === 0 || /[\s\x00-\x1f\x7f/]/.test(host)) return true;
  const unbracketed = stripHostBrackets(host).toLowerCase();
  if (unbracketed.length === 0) return true;
  if (unbracketed.includes(':')) return isForbiddenIp(unbracketed);
  const normalized = unbracketed.replace(/\.+$/, '');
  if (normalized.length === 0) return true;
  if (NUMERIC_LITERAL_RE.test(normalized)) return isForbiddenIp(normalized);
  if (BLOCKED_HOST_EXACT.has(normalized)) return true;
  for (const suffix of BLOCKED_HOST_SUFFIXES) {
    if (normalized.endsWith(suffix)) return true;
  }
  if (!normalized.includes('.')) return true;
  return false;
}

async function defaultLookup(hostname: string): Promise<readonly ResolvedAddress[]> {
  const results = await dnsLookup(hostname, { all: true, verbatim: true });
  return results.map((r) => ({ address: r.address, family: r.family === 6 ? 6 : 4 }));
}

export async function assertPublicAddress(
  host: string,
  lookupFn: LookupFn = defaultLookup,
): Promise<readonly ResolvedAddress[]> {
  if (isBlockedHost(host)) {
    throw new BlockedAddressError(host, 'Host or literal IP is forbidden');
  }
  const clean = stripHostBrackets(host).toLowerCase().replace(/\.+$/, '');
  if (clean.includes(':')) return [{ address: clean, family: 6 }];
  if (parseIpv4Uint32(clean) !== null) return [{ address: clean, family: 4 }];
  let resolved: readonly ResolvedAddress[];
  try {
    resolved = await lookupFn(clean);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'DNS lookup failed';
    throw new BlockedAddressError(host, msg);
  }
  if (!Array.isArray(resolved) || resolved.length === 0) {
    throw new BlockedAddressError(host, 'DNS resolution returned no addresses');
  }
  for (const entry of resolved) {
    if (isForbiddenIp(entry.address)) {
      throw new BlockedAddressError(host, `Resolved to forbidden address ${entry.address}`);
    }
  }
  return resolved;
}

export function createGuardedLookup(lookupFn: LookupFn = defaultLookup): LookupFunction {
  return (hostname, options, callback) => {
    const opts: LookupOptions = typeof options === 'number' ? { family: options } : (options ?? {});
    const requestedFamily = opts.family === 4 || opts.family === 6 ? opts.family : 0;
    assertPublicAddress(hostname, lookupFn).then(
      (addresses) => {
        const filtered = requestedFamily === 0
          ? addresses
          : addresses.filter((a) => a.family === requestedFamily);
        if (filtered.length === 0) {
          callback(new BlockedAddressError(hostname, 'No matching public address family'), '', 4);
          return;
        }
        if (opts.all) {
          const allAddrs: LookupAddress[] = filtered.map((a) => ({ address: a.address, family: a.family }));
          (callback as (err: NodeJS.ErrnoException | null, addresses: LookupAddress[]) => void)(null, allAddrs);
        } else {
          const first = filtered[0]!;
          callback(null, first.address, first.family);
        }
      },
      (err: unknown) => {
        const error = err instanceof Error ? err : new BlockedAddressError(hostname, 'Lookup blocked');
        callback(error, '', 4);
      },
    );
  };
}
