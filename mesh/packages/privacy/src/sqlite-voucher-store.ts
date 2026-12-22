import {
  chmodSync, closeSync, constants, fchmodSync, fstatSync, lstatSync, openSync,
} from 'node:fs';
import { dirname, resolve } from 'node:path';
import { DatabaseSync, type StatementSync } from 'node:sqlite';
import {
  DEFAULT_MAX_SPENT_ENTRIES, VoucherError, assertEpochInt, assertNullifier,
  type SpentVoucherStoreLike,
} from './voucher-store.js';

export interface SqliteSpentVoucherStoreOptions {
  readonly path: string;
  readonly maxEntries?: number;
}

const SIBLING_SUFFIXES = ['-journal', '-wal', '-shm'] as const;
const currentUid = (): number | undefined => (typeof process.getuid === 'function' ? process.getuid() : undefined);

function assertSafeSiblings(absPath: string, uid: number | undefined): void {
  for (const suffix of SIBLING_SUFFIXES) {
    const p = `${absPath}${suffix}`;
    try {
      const st = lstatSync(p);
      if (st.isSymbolicLink() || !st.isFile() || (uid !== undefined && st.uid !== uid)) {
        throw new VoucherError('InvalidConfig', `Unsafe SQLite sibling file: ${suffix}`);
      }
      chmodSync(p, 0o600);
    } catch (err) {
      if (err instanceof VoucherError) throw err;
      if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err;
    }
  }
}

function validateAndSecurePath(rawPath: string): string {
  if (typeof rawPath !== 'string' || rawPath.length === 0 || rawPath.includes('\0') || rawPath === ':memory:' || rawPath.startsWith('file:')) {
    throw new VoucherError('InvalidConfig', 'Database path must be a valid local filesystem path');
  }
  const absPath = resolve(rawPath);
  const uid = currentUid();
  let parentStat;
  try {
    parentStat = lstatSync(dirname(absPath));
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') throw new VoucherError('InvalidConfig', 'Database parent directory does not exist');
    throw err;
  }
  if (parentStat.isSymbolicLink() || !parentStat.isDirectory()) {
    throw new VoucherError('InvalidConfig', 'Database parent must be a real directory (symlinks forbidden)');
  }
  if ((parentStat.mode & 0o022) !== 0 || (uid !== undefined && parentStat.uid !== uid)) {
    throw new VoucherError('InvalidConfig', 'Database parent directory must be owner-owned and not group/world writable');
  }
  assertSafeSiblings(absPath, uid);
  let fd: number;
  try {
    fd = openSync(absPath, constants.O_CREAT | constants.O_RDWR | constants.O_NOFOLLOW, 0o600);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ELOOP') throw new VoucherError('InvalidConfig', 'Database file path must not be a symlink');
    throw err;
  }
  try {
    const st = fstatSync(fd);
    if (!st.isFile() || (uid !== undefined && st.uid !== uid)) {
      throw new VoucherError('InvalidConfig', 'Database path must be a regular file owned by current user');
    }
    fchmodSync(fd, 0o600);
    if (uid !== undefined && (fstatSync(fd).mode & 0o777) !== 0o600) {
      throw new VoucherError('InvalidConfig', 'Database file failed 0600 permission check');
    }
  } finally {
    closeSync(fd);
  }
  return absPath;
}

export class SqliteSpentVoucherStore implements SpentVoucherStoreLike {
  readonly path: string;
  readonly maxEntries: number;
  private readonly db: DatabaseSync;
  private readonly stmtHas: StatementSync;
  private readonly stmtCount: StatementSync;
  private readonly stmtInsert: StatementSync;
  private readonly stmtPrune: StatementSync;
  private readonly stmtClear: StatementSync;
  private closed = false;

  constructor(options: SqliteSpentVoucherStoreOptions) {
    if (!options || typeof options !== 'object') throw new VoucherError('InvalidConfig', 'SqliteSpentVoucherStore options are required');
    const maxEntries = options.maxEntries ?? DEFAULT_MAX_SPENT_ENTRIES;
    if (!Number.isSafeInteger(maxEntries) || maxEntries <= 0) {
      throw new VoucherError('InvalidConfig', 'maxEntries must be a positive safe integer');
    }
    this.maxEntries = maxEntries;
    this.path = validateAndSecurePath(options.path);
    const db = new DatabaseSync(this.path);
    try {
      db.exec(
        'PRAGMA busy_timeout = 5000; PRAGMA journal_mode = DELETE; PRAGMA synchronous = FULL;' +
        'CREATE TABLE IF NOT EXISTS spent_vouchers (nullifier TEXT PRIMARY KEY NOT NULL, epoch INTEGER NOT NULL);' +
        'CREATE INDEX IF NOT EXISTS idx_spent_vouchers_epoch ON spent_vouchers(epoch);',
      );
      chmodSync(this.path, 0o600);
      assertSafeSiblings(this.path, currentUid());
      this.db = db;
      this.stmtHas = db.prepare('SELECT 1 AS hit FROM spent_vouchers WHERE nullifier = ?');
      this.stmtCount = db.prepare('SELECT COUNT(*) AS count FROM spent_vouchers');
      this.stmtInsert = db.prepare('INSERT OR IGNORE INTO spent_vouchers (nullifier, epoch) VALUES (?, ?)');
      this.stmtPrune = db.prepare('DELETE FROM spent_vouchers WHERE epoch < ?');
      this.stmtClear = db.prepare('DELETE FROM spent_vouchers');
    } catch (err) {
      db.close();
      throw err;
    }
  }

  get isClosed(): boolean { return this.closed; }

  get size(): number {
    this.assertOpen();
    return Number((this.stmtCount.get() as { count?: number | bigint } | undefined)?.count ?? 0);
  }

  private assertOpen(): void {
    if (this.closed) throw new VoucherError('InvalidConfig', 'SqliteSpentVoucherStore is closed');
  }

  has(nullifier: string): boolean {
    this.assertOpen();
    assertNullifier(nullifier);
    return this.stmtHas.get(nullifier) !== undefined;
  }

  record(nullifier: string, epoch: number, minEpoch?: number): boolean {
    this.assertOpen();
    assertNullifier(nullifier);
    assertEpochInt(epoch);
    if (minEpoch !== undefined) assertEpochInt(minEpoch, 'minEpoch');
    this.db.exec('BEGIN IMMEDIATE');
    try {
      if (this.stmtHas.get(nullifier) !== undefined) {
        this.db.exec('COMMIT');
        return false;
      }
      let currentSize = Number((this.stmtCount.get() as { count?: number | bigint } | undefined)?.count ?? 0);
      if (currentSize >= this.maxEntries && minEpoch !== undefined) {
        this.stmtPrune.run(minEpoch);
        currentSize = Number((this.stmtCount.get() as { count?: number | bigint } | undefined)?.count ?? 0);
      }
      if (currentSize >= this.maxEntries) {
        throw new VoucherError('StoreFull', 'SqliteSpentVoucherStore reached maxEntries limit');
      }
      const res = this.stmtInsert.run(nullifier, epoch);
      this.db.exec('COMMIT');
      return Number(res.changes) > 0;
    } catch (err) {
      try { this.db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }
  }

  pruneBeforeEpoch(minEpoch: number): number {
    this.assertOpen();
    assertEpochInt(minEpoch, 'minEpoch');
    return Number(this.stmtPrune.run(minEpoch).changes);
  }

  pruneEpochsBefore(minEpoch: number): number { return this.pruneBeforeEpoch(minEpoch); }

  clear(): void {
    this.assertOpen();
    this.stmtClear.run();
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.db.close();
  }
}
