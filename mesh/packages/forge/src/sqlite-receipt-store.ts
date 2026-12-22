import { chmodSync } from 'node:fs';
import { DatabaseSync, type StatementSync } from 'node:sqlite';
import {
  DEFAULT_MAX_NON_ATTESTED_RECEIPTS,
  DEFAULT_MAX_PENDING_RECEIPTS,
  DEFAULT_MAX_PROTECTED_ATTESTED_RECEIPTS,
  cloneLeaseReceipt,
} from './coordinator-receipt-store.js';
import type {
  ForgeLeaseReceiptRecord,
  ForgeReceiptStore,
  ForgeReceiptStoreCapacity,
} from './coordinator-types.js';
import {
  assertPositiveSafeInt,
  assertSafeSqliteSiblings,
  currentProcessUid,
  deserializeReceiptJson,
  validateAndSecureSqlitePath,
} from './sqlite-receipt-io.js';
import { ForgeError, canonicalJson } from './types.js';

export interface SqliteForgeReceiptStoreOptions {
  readonly path: string;
  readonly maxNonAttestedReceipts?: number;
  readonly maxProtectedAttestedReceipts?: number;
  readonly maxPendingReceipts?: number;
}

type ReceiptBucket = 'attested' | 'pending' | 'ephemeral';

function assertValidNowUnix(nowUnix: number): number {
  if (typeof nowUnix !== 'number' || !Number.isSafeInteger(nowUnix) || nowUnix < 0) {
    throw new ForgeError('InvalidInput', 'nowUnix must be a non-negative safe integer');
  }
  return nowUnix;
}

export class SqliteForgeReceiptStore implements ForgeReceiptStore {
  readonly path: string;
  private readonly maxNonAttested: number;
  private readonly maxProtected: number;
  private readonly maxPending: number;
  private readonly db: DatabaseSync;
  private readonly stmtGet: StatementSync;
  private readonly stmtGetBucket: StatementSync;
  private readonly stmtCountAll: StatementSync;
  private readonly stmtCountBucket: StatementSync;
  private readonly stmtUpsert: StatementSync;
  private readonly stmtDelete: StatementSync;
  private readonly stmtDeleteOldest: StatementSync;
  private readonly stmtSweepBucket: StatementSync;
  private readonly stmtPruneAll: StatementSync;
  private readonly stmtListByJob: StatementSync;
  private readonly stmtListByWorker: StatementSync;
  private readonly stmtAllEntries: StatementSync;
  private readonly stmtClear: StatementSync;
  private closed = false;

  constructor(options: SqliteForgeReceiptStoreOptions) {
    if (!options || typeof options !== 'object') {
      throw new ForgeError('InvalidInput', 'SqliteForgeReceiptStore options are required');
    }
    this.maxNonAttested = assertPositiveSafeInt(options.maxNonAttestedReceipts ?? DEFAULT_MAX_NON_ATTESTED_RECEIPTS, 'maxNonAttestedReceipts');
    this.maxProtected = assertPositiveSafeInt(options.maxProtectedAttestedReceipts ?? DEFAULT_MAX_PROTECTED_ATTESTED_RECEIPTS, 'maxProtectedAttestedReceipts');
    this.maxPending = assertPositiveSafeInt(options.maxPendingReceipts ?? DEFAULT_MAX_PENDING_RECEIPTS, 'maxPendingReceipts');
    this.path = validateAndSecureSqlitePath(options.path);
    const db = new DatabaseSync(this.path);
    try {
      db.exec(
        'PRAGMA busy_timeout = 5000; PRAGMA journal_mode = DELETE; PRAGMA synchronous = FULL;' +
        'CREATE TABLE IF NOT EXISTS forge_receipts (' +
          'lease_id TEXT PRIMARY KEY NOT NULL, job_hash TEXT NOT NULL, worker_anon_id TEXT NOT NULL, ' +
          "bucket TEXT NOT NULL CHECK (bucket IN ('attested', 'pending', 'ephemeral')), " +
          'expires_at_unix INTEGER, seq INTEGER NOT NULL, payload_json TEXT NOT NULL);' +
        'CREATE INDEX IF NOT EXISTS idx_forge_receipts_bucket_seq ON forge_receipts(bucket, seq);' +
        'CREATE INDEX IF NOT EXISTS idx_forge_receipts_bucket_exp ON forge_receipts(bucket, expires_at_unix);' +
        'CREATE INDEX IF NOT EXISTS idx_forge_receipts_job ON forge_receipts(job_hash, seq);' +
        'CREATE INDEX IF NOT EXISTS idx_forge_receipts_worker ON forge_receipts(worker_anon_id, seq);' +
        'CREATE INDEX IF NOT EXISTS idx_forge_receipts_seq ON forge_receipts(seq);',
      );
      chmodSync(this.path, 0o600);
      assertSafeSqliteSiblings(this.path, currentProcessUid());
      this.db = db;
      this.stmtGet = db.prepare('SELECT payload_json FROM forge_receipts WHERE lease_id = ?');
      this.stmtGetBucket = db.prepare('SELECT bucket FROM forge_receipts WHERE lease_id = ?');
      this.stmtCountAll = db.prepare('SELECT COUNT(*) AS count FROM forge_receipts');
      this.stmtCountBucket = db.prepare('SELECT COUNT(*) AS count FROM forge_receipts WHERE bucket = ?');
      this.stmtUpsert = db.prepare(
        'INSERT OR REPLACE INTO forge_receipts (lease_id, job_hash, worker_anon_id, bucket, expires_at_unix, seq, payload_json) ' +
        'VALUES (?, ?, ?, ?, ?, COALESCE((SELECT MAX(seq) FROM forge_receipts), 0) + 1, ?)',
      );
      this.stmtDelete = db.prepare('DELETE FROM forge_receipts WHERE lease_id = ?');
      this.stmtDeleteOldest = db.prepare(
        'DELETE FROM forge_receipts WHERE lease_id = (SELECT lease_id FROM forge_receipts WHERE bucket = ? ORDER BY seq ASC LIMIT 1)',
      );
      this.stmtSweepBucket = db.prepare(
        'DELETE FROM forge_receipts WHERE bucket = ? AND expires_at_unix IS NOT NULL AND expires_at_unix < ?',
      );
      this.stmtPruneAll = db.prepare(
        'DELETE FROM forge_receipts WHERE expires_at_unix IS NOT NULL AND expires_at_unix < ?',
      );
      this.stmtListByJob = db.prepare('SELECT payload_json FROM forge_receipts WHERE job_hash = ? ORDER BY seq ASC');
      this.stmtListByWorker = db.prepare('SELECT payload_json FROM forge_receipts WHERE worker_anon_id = ? ORDER BY seq ASC');
      this.stmtAllEntries = db.prepare(
        "SELECT lease_id, payload_json FROM forge_receipts ORDER BY CASE bucket WHEN 'attested' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END, seq ASC",
      );
      this.stmtClear = db.prepare('DELETE FROM forge_receipts');
    } catch (err) {
      db.close();
      throw err;
    }
  }

  get isClosed(): boolean { return this.closed; }

  get size(): number {
    this.assertOpen();
    return Number((this.stmtCountAll.get() as { count?: number | bigint } | undefined)?.count ?? 0);
  }

  private assertOpen(): void {
    if (this.closed) throw new ForgeError('InvalidInput', 'SqliteForgeReceiptStore is closed');
  }

  private bucketCount(bucket: ReceiptBucket): number {
    return Number((this.stmtCountBucket.get(bucket) as { count?: number | bigint } | undefined)?.count ?? 0);
  }

  getProtectedCapacity(nowUnix: number = Math.floor(Date.now() / 1000)): ForgeReceiptStoreCapacity {
    this.assertOpen();
    const validNow = assertValidNowUnix(nowUnix);
    this.sweepExpiredProtected(validNow);
    const used = this.bucketCount('attested');
    return { used, max: this.maxProtected, available: Math.max(0, this.maxProtected - used) };
  }

  get(leaseId: string): ForgeLeaseReceiptRecord | undefined {
    this.assertOpen();
    const row = this.stmtGet.get(leaseId) as { payload_json?: string } | undefined;
    return row?.payload_json !== undefined ? deserializeReceiptJson(row.payload_json) : undefined;
  }

  put(leaseId: string, record: ForgeLeaseReceiptRecord, nowUnix?: number): void {
    if (nowUnix !== undefined) assertValidNowUnix(nowUnix);
    this.set(leaseId, record, nowUnix);
  }

  set(leaseId: string, record: ForgeLeaseReceiptRecord, nowUnix: number = Math.floor(Date.now() / 1000)): void {
    this.assertOpen();
    const validNow = assertValidNowUnix(nowUnix);
    if (typeof leaseId !== 'string' || leaseId.length === 0) throw new ForgeError('InvalidInput', 'leaseId must be non-empty');
    const clean = cloneLeaseReceipt(record);
    const payloadJson = canonicalJson(clean);
    const isExpired = clean.expiresAtUnix !== undefined && validNow > clean.expiresAtUnix;
    const bucket: ReceiptBucket =
      clean.status === 'attested' && !isExpired ? 'attested'
        : clean.status === 'pending' && !isExpired ? 'pending'
          : 'ephemeral';

    this.db.exec('BEGIN IMMEDIATE');
    try {
      const existing = this.stmtGetBucket.get(leaseId) as { bucket?: string } | undefined;
      if (existing?.bucket !== bucket) {
        if (bucket === 'attested') {
          if (this.bucketCount('attested') >= this.maxProtected) this.stmtSweepBucket.run('attested', validNow);
          if (this.bucketCount('attested') >= this.maxProtected) {
            throw new ForgeError(
              'CapacityExceeded',
              `Protected receipt store reached maxProtectedAttestedReceipts (${this.maxProtected}) with unexpired receipts`,
            );
          }
        } else if (bucket === 'pending') {
          if (this.bucketCount('pending') >= this.maxPending) this.stmtSweepBucket.run('pending', validNow);
          if (this.bucketCount('pending') >= this.maxPending) this.stmtDeleteOldest.run('pending');
        } else if (this.bucketCount('ephemeral') >= this.maxNonAttested) {
          this.stmtDeleteOldest.run('ephemeral');
        }
      }
      this.stmtUpsert.run(leaseId, clean.jobHash, clean.workerAnonId, bucket, clean.expiresAtUnix ?? null, payloadJson);
      this.db.exec('COMMIT');
    } catch (err) {
      try { this.db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }
  }

  delete(leaseId: string): boolean {
    this.assertOpen();
    return Number(this.stmtDelete.run(leaseId).changes) > 0;
  }

  listByJob(jobHash: string): ForgeLeaseReceiptRecord[] {
    this.assertOpen();
    return (this.stmtListByJob.all(jobHash) as Array<{ payload_json: string }>).map((r) => deserializeReceiptJson(r.payload_json));
  }

  listByWorker(workerAnonId: string): ForgeLeaseReceiptRecord[] {
    this.assertOpen();
    return (this.stmtListByWorker.all(workerAnonId) as Array<{ payload_json: string }>).map((r) => deserializeReceiptJson(r.payload_json));
  }

  *entries(): IterableIterator<[string, ForgeLeaseReceiptRecord]> {
    this.assertOpen();
    for (const row of this.stmtAllEntries.all() as Array<{ lease_id: string; payload_json: string }>) {
      yield [row.lease_id, deserializeReceiptJson(row.payload_json)];
    }
  }

  sweepExpiredProtected(nowUnix: number = Math.floor(Date.now() / 1000)): number {
    this.assertOpen();
    return Number(this.stmtSweepBucket.run('attested', assertValidNowUnix(nowUnix)).changes);
  }

  sweepExpiredPending(nowUnix: number = Math.floor(Date.now() / 1000)): number {
    this.assertOpen();
    return Number(this.stmtSweepBucket.run('pending', assertValidNowUnix(nowUnix)).changes);
  }

  pruneExpired(nowUnix: number = Math.floor(Date.now() / 1000)): number {
    this.assertOpen();
    return Number(this.stmtPruneAll.run(assertValidNowUnix(nowUnix)).changes);
  }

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
