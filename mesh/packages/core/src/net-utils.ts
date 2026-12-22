import type { LookupAddress, LookupOptions } from 'node:dns';
import type { LookupFunction } from 'node:net';
import type { ResolvedAddress } from './address-guard.js';

const IPV4_PART_RE = /^(?:0|[1-9]\d{0,2})$/;
const HEX_GROUP_RE = /^[0-9a-fA-F]{1,4}$/;
const STRICT_PORT_RE = /^[1-9]\d{0,4}$/;

export function stripHostBrackets(host: string): string {
  return host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
}

export function normalizeHost(host: string): string {
  return stripHostBrackets(host.trim()).toLowerCase().replace(/\.+$/, '');
}

export function parseIpv4Uint32(ip: string): number | null {
  const parts = ip.split('.');
  if (parts.length !== 4) return null;
  let n = 0;
  for (let i = 0; i < 4; i++) {
    const p = parts[i]!;
    if (!IPV4_PART_RE.test(p)) return null;
    const oct = Number(p);
    if (oct < 0 || oct > 255) return null;
    n = ((n << 8) | oct) >>> 0;
  }
  return n;
}

export function parseIpv6Groups(raw: string): Uint16Array | null {
  if (raw.length === 0 || raw.includes('%')) return null;
  let input = raw;
  const lastColon = input.lastIndexOf(':');
  let embeddedV4: [number, number] | null = null;
  if (input.includes('.')) {
    if (lastColon === -1) return null;
    const v4 = parseIpv4Uint32(input.slice(lastColon + 1));
    if (v4 === null) return null;
    embeddedV4 = [(v4 >>> 16) & 0xffff, v4 & 0xffff];
    input = input.slice(0, lastColon);
    if (input.endsWith(':')) input += ':';
  }
  const halves = input.split('::');
  if (halves.length > 2) return null;
  const parseSide = (s: string): number[] | null => {
    if (s.length === 0) return [];
    const tokens = s.split(':');
    const nums: number[] = [];
    for (const t of tokens) {
      if (!HEX_GROUP_RE.test(t)) return null;
      nums.push(Number.parseInt(t, 16));
    }
    return nums;
  };
  const left = parseSide(halves[0]!);
  if (left === null) return null;
  const targetGroups = embeddedV4 ? 6 : 8;
  const groups = new Uint16Array(8);
  if (halves.length === 1) {
    if (left.length !== targetGroups) return null;
    for (let i = 0; i < left.length; i++) groups[i] = left[i]!;
  } else {
    const right = parseSide(halves[1]!);
    if (right === null) return null;
    const fill = targetGroups - left.length - right.length;
    if (fill < 1) return null;
    for (let i = 0; i < left.length; i++) groups[i] = left[i]!;
    for (let i = 0; i < right.length; i++) groups[left.length + fill + i] = right[i]!;
  }
  if (embeddedV4) {
    groups[6] = embeddedV4[0];
    groups[7] = embeddedV4[1];
  }
  return groups;
}

function isLoopbackIpString(clean: string): boolean {
  if (clean.length === 0 || /[\s\x00-\x1f\x7f]/.test(clean)) return false;
  if (clean.includes(':')) {
    const g = parseIpv6Groups(clean);
    if (g === null) return false;
    const prefixZero = g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0;
    if (!prefixZero) return false;
    if (g[5] === 0 && g[6] === 0 && g[7] === 1) return true;
    return g[5] === 0xffff && ((g[6]! >>> 8) === 127);
  }
  const v4 = parseIpv4Uint32(clean);
  return v4 !== null && ((v4 >>> 24) & 0xff) === 127;
}

export function isLoopbackHost(host: string | undefined): boolean {
  if (typeof host !== 'string') return false;
  const trimmed = host.trim();
  if (trimmed.length === 0 || /[\s\x00-\x1f\x7f]/.test(trimmed)) return false;
  const unbracketed = stripHostBrackets(trimmed).toLowerCase();
  if (unbracketed === 'localhost' || unbracketed === 'localhost.') return true;
  return isLoopbackIpString(unbracketed);
}

export function isLoopbackLocalAddr(addr: string | undefined): boolean {
  if (!addr) return true;
  return isLoopbackIpString(stripHostBrackets(addr.trim()).toLowerCase());
}

export function hasDuplicateHostHeader(req: {
  readonly rawHeaders?: readonly string[];
  readonly headers?: { readonly host?: string | readonly string[] };
}): boolean {
  if (Array.isArray(req.headers?.host)) return true;
  const raw = req.rawHeaders;
  if (!Array.isArray(raw)) return false;
  let hostCount = 0;
  for (let i = 0; i < raw.length; i += 2) {
    const name = raw[i];
    if (typeof name === 'string' && name.toLowerCase() === 'host') {
      hostCount += 1;
      if (hostCount > 1) return true;
    }
  }
  return false;
}

export function extractHostHeaderHostname(rawHost: string | undefined): string | null {
  if (typeof rawHost !== 'string' || /[\x00-\x1f\x7f]/.test(rawHost)) return null;
  const trimmed = rawHost.trim();
  if (trimmed.length === 0 || /[\s/@\\?#%]/.test(trimmed)) return null;
  if (trimmed.startsWith('[')) {
    const match = /^\[([^\]]+)\](?::(\d+))?$/.exec(trimmed);
    if (!match) return null;
    if (match[2] !== undefined) {
      if (!STRICT_PORT_RE.test(match[2])) return null;
      const port = Number(match[2]);
      if (!Number.isInteger(port) || port < 1 || port > 65_535) return null;
    }
    const inner = match[1]!;
    if (!inner.includes(':') || parseIpv6Groups(inner) === null) return null;
    return inner.toLowerCase();
  }
  if (trimmed.includes('[') || trimmed.includes(']')) return null;
  const colonIdx = trimmed.indexOf(':');
  if (colonIdx !== -1) {
    if (trimmed.indexOf(':', colonIdx + 1) !== -1) return null;
    const hostPart = trimmed.slice(0, colonIdx);
    const portStr = trimmed.slice(colonIdx + 1);
    if (hostPart.length === 0 || !STRICT_PORT_RE.test(portStr)) return null;
    const port = Number(portStr);
    if (!Number.isInteger(port) || port < 1 || port > 65_535) return null;
    const normalized = hostPart.toLowerCase().replace(/\.+$/, '');
    return normalized.length > 0 ? normalized : null;
  }
  const normalized = trimmed.toLowerCase().replace(/\.+$/, '');
  return normalized.length > 0 ? normalized : null;
}

export function createPinnedLookup(
  expectedHost: string,
  pinned: readonly ResolvedAddress[],
): LookupFunction {
  const expected = normalizeHost(expectedHost);
  const addrs = pinned.map((a) => ({ address: a.address, family: a.family }));
  return (hostname, options, callback) => {
    const rejectHost = (msg: string): void => {
      const err: NodeJS.ErrnoException = new Error(msg);
      err.code = 'ERR_PINNED_LOOKUP_REJECTED';
      callback(err, '', 4);
    };
    if (expected.length === 0 || normalizeHost(hostname) !== expected) {
      rejectHost('Pinned lookup rejected unexpected hostname');
      return;
    }
    const opts: LookupOptions = typeof options === 'number' ? { family: options } : (options ?? {});
    const family = opts.family === 4 || opts.family === 6 ? opts.family : 0;
    const filtered = family === 0 ? addrs : addrs.filter((a) => a.family === family);
    if (filtered.length === 0) {
      rejectHost('No pinned address matches requested family');
      return;
    }
    if (opts.all) {
      const allAddrs: LookupAddress[] = filtered.map((a) => ({ address: a.address, family: a.family }));
      (callback as (err: NodeJS.ErrnoException | null, addresses: LookupAddress[]) => void)(null, allAddrs);
    } else {
      callback(null, filtered[0]!.address, filtered[0]!.family);
    }
  };
}
