import { chmodSync, closeSync, constants, fchmodSync, fstatSync, lstatSync, openSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { cloneLeaseReceipt } from './coordinator-receipt-store.js';
import type { ForgeLeaseReceiptRecord } from './coordinator-types.js';
import { ForgeError, isForbiddenKey, parseJsonStrict } from './types.js';

const SIBLING_SUFFIXES = ['-journal', '-wal', '-shm'] as const;
const BIGINT_DEC_RE = /^-?\d+$/;

export const currentProcessUid = (): number | undefined =>
  typeof process.getuid === 'function' ? process.getuid() : undefined;

export function assertPositiveSafeInt(val: number, name: string): number {
  if (!Number.isSafeInteger(val) || val < 1) {
    throw new ForgeError('InvalidInput', `${name} must be a positive safe integer`);
  }
  return val;
}

export function assertSafeSqliteSiblings(absPath: string, uid: number | undefined): void {
  for (const suffix of SIBLING_SUFFIXES) {
    const p = `${absPath}${suffix}`;
    try {
      const st = lstatSync(p);
      if (st.isSymbolicLink() || !st.isFile() || (uid !== undefined && st.uid !== uid)) {
        throw new ForgeError('InvalidInput', `Unsafe SQLite sibling file: ${suffix}`);
      }
      chmodSync(p, 0o600);
    } catch (err) {
      if (err instanceof ForgeError) throw err;
      if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err;
    }
  }
}

export function validateAndSecureSqlitePath(rawPath: string): string {
  if (
    typeof rawPath !== 'string' ||
    rawPath.length === 0 ||
    rawPath.includes('\0') ||
    rawPath === ':memory:' ||
    rawPath.startsWith('file:')
  ) {
    throw new ForgeError('InvalidInput', 'Receipt database path must be a valid local filesystem path');
  }
  const absPath = resolve(rawPath);
  const uid = currentProcessUid();
  let parentStat;
  try {
    parentStat = lstatSync(dirname(absPath));
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') {
      throw new ForgeError('InvalidInput', 'Receipt database parent directory does not exist');
    }
    throw err;
  }
  if (parentStat.isSymbolicLink() || !parentStat.isDirectory()) {
    throw new ForgeError('InvalidInput', 'Receipt database parent must be a real directory (symlinks forbidden)');
  }
  if ((parentStat.mode & 0o022) !== 0 || (uid !== undefined && parentStat.uid !== uid)) {
    throw new ForgeError('InvalidInput', 'Receipt database parent directory must be owner-owned and not group/world writable');
  }
  assertSafeSqliteSiblings(absPath, uid);
  let fd: number;
  try {
    fd = openSync(absPath, constants.O_CREAT | constants.O_RDWR | constants.O_NOFOLLOW, 0o600);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ELOOP') {
      throw new ForgeError('InvalidInput', 'Receipt database path must not be a symlink');
    }
    throw err;
  }
  try {
    const st = fstatSync(fd);
    if (!st.isFile() || (uid !== undefined && st.uid !== uid)) {
      throw new ForgeError('InvalidInput', 'Receipt database path must be a regular file owned by current user');
    }
    fchmodSync(fd, 0o600);
    if (uid !== undefined && (fstatSync(fd).mode & 0o777) !== 0o600) {
      throw new ForgeError('InvalidInput', 'Receipt database file failed 0600 permission check');
    }
  } finally {
    closeSync(fd);
  }
  return absPath;
}

function reviveCanonicalValue(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map(reviveCanonicalValue);
  const src = value as Record<string, unknown>;
  const keys = Object.keys(src);
  if (keys.length === 1 && keys[0] === '$bigint' && typeof src.$bigint === 'string' && BIGINT_DEC_RE.test(src.$bigint)) {
    return BigInt(src.$bigint);
  }
  const out: Record<string, unknown> = {};
  for (const k of keys) {
    if (isForbiddenKey(k)) throw new ForgeError('PrototypePollution', `Forbidden key in receipt record: ${k}`);
    out[k] = reviveCanonicalValue(src[k]);
  }
  return out;
}

export function deserializeReceiptJson(rawJson: string): ForgeLeaseReceiptRecord {
  const parsed = reviveCanonicalValue(parseJsonStrict(rawJson));
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new ForgeError('InvalidInput', 'Corrupt receipt JSON payload');
  }
  return cloneLeaseReceipt(parsed as ForgeLeaseReceiptRecord);
}
