import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  chmodSync, mkdtempSync, readdirSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Worker } from 'node:worker_threads';
import {
  SqliteSpentVoucherStore,
  VoucherAlreadySpentError,
  VoucherError,
  createBlindedVoucherRequest,
  generateVoucherIssuerKeys,
  signBlindedVoucher,
  unblindVoucherSignature,
  verifyVoucher,
} from '../src/index.js';

function makePrivateTempDir(): string {
  const dir = mkdtempSync(join(realpathSync(tmpdir()), 'tf-sqlite-voucher-'));
  chmodSync(dir, 0o700);
  return dir;
}

describe('SqliteSpentVoucherStore (zero-dep node:sqlite)', () => {
  it('persists spent vouchers across close/reopen restarts and rejects replays via verifyVoucher', () => {
    const dir = makePrivateTempDir();
    try {
      const dbPath = join(dir, 'spent.db');
      const issuer = generateVoucherIssuerKeys(2048);
      const req = createBlindedVoucherRequest(issuer.publicKey, 'tier-pro', 50);
      const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
      req.state.zeroize();

      const store1 = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 100 });
      assert.equal(store1.size, 0);
      assert.equal(store1.record('nullifier-a', 50), true);
      assert.equal(store1.record('nullifier-a', 50), false);
      assert.equal(store1.has('nullifier-a'), true);

      const verified = verifyVoucher({
        voucher, issuerPub: issuer.publicKey, spentStore: store1, expectedTierId: 'tier-pro', currentEpoch: 50,
      });
      assert.equal(verified.valid, true);
      assert.equal(store1.size, 2);

      // Verify 0600 permissions and no lingering -wal/-shm sibling files
      assert.equal(statSync(dbPath).mode & 0o777, 0o600);
      assert.deepEqual(readdirSync(dir), ['spent.db']);
      store1.close();
      assert.equal(store1.isClosed, true);

      // Operations after close fail closed
      assert.throws(() => store1.has('nullifier-a'), (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig');
      assert.throws(() => store1.record('nullifier-b', 50), (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig');

      // Reopen fresh instance (simulating process restart)
      const store2 = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 100 });
      assert.equal(store2.size, 2);
      assert.equal(store2.has('nullifier-a'), true);
      assert.equal(store2.record('nullifier-a', 50), false);

      assert.throws(
        () => verifyVoucher({
          voucher, issuerPub: issuer.publicKey, spentStore: store2, expectedTierId: 'tier-pro', currentEpoch: 50,
        }),
        (err: unknown) => err instanceof VoucherAlreadySpentError && err.nullifier === verified.nullifier,
      );
      store2.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('prunes old epochs explicitly and automatically when at maxEntries capacity', () => {
    const dir = makePrivateTempDir();
    try {
      const dbPath = join(dir, 'bounded.db');
      const store = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 2 });

      assert.equal(store.record('n1', 10), true);
      assert.equal(store.record('n2', 10), true);
      assert.equal(store.size, 2);

      // Duplicate still returns false even at capacity
      assert.equal(store.record('n1', 10, 10), false);

      // New entry in same active epoch fails closed with StoreFull
      assert.throws(
        () => store.record('n3', 10, 10),
        (err: unknown) => err instanceof VoucherError && err.code === 'StoreFull',
      );

      // New entry with minEpoch=11 auto-prunes expired epoch 10 entries
      assert.equal(store.record('n3', 11, 11), true);
      assert.equal(store.size, 1);
      assert.equal(store.has('n1'), false);
      assert.equal(store.has('n3'), true);

      // Explicit pruneBeforeEpoch persists across reopen
      assert.equal(store.record('n4', 12), true);
      assert.equal(store.pruneBeforeEpoch(12), 1);
      assert.equal(store.size, 1);
      store.close();

      const reopened = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 2 });
      assert.equal(reopened.size, 1);
      assert.equal(reopened.has('n3'), false);
      assert.equal(reopened.has('n4'), true);
      reopened.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('tightens existing file permissions to 0600 and rejects symlinks, world-writable dirs, and invalid paths', () => {
    const dir = makePrivateTempDir();
    try {
      // Existing 0644 file is tightened to 0600
      const looseFile = join(dir, 'loose.db');
      writeFileSync(looseFile, '');
      chmodSync(looseFile, 0o644);
      const tightened = new SqliteSpentVoucherStore({ path: looseFile });
      assert.equal(statSync(looseFile).mode & 0o777, 0o600);
      tightened.close();

      // Symlink DB path rejected
      const realTarget = join(dir, 'real.db');
      writeFileSync(realTarget, '');
      const symDb = join(dir, 'link.db');
      symlinkSync(realTarget, symDb);
      assert.throws(
        () => new SqliteSpentVoucherStore({ path: symDb }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
      );

      // Dangling symlink DB path rejected
      const dangling = join(dir, 'dangling.db');
      symlinkSync(join(dir, 'nonexistent.db'), dangling);
      assert.throws(
        () => new SqliteSpentVoucherStore({ path: dangling }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
      );

      // Symlink parent directory rejected
      const symDir = join(dir, 'sym-parent');
      symlinkSync(dir, symDir);
      assert.throws(
        () => new SqliteSpentVoucherStore({ path: join(symDir, 'db.sqlite') }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
      );

      // Symlink sibling (-wal) rejected
      const walTarget = join(dir, 'poison.db');
      symlinkSync(realTarget, `${walTarget}-wal`);
      assert.throws(
        () => new SqliteSpentVoucherStore({ path: walTarget }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
      );

      // World-writable parent directory rejected
      const worldDir = mkdtempSync(join(realpathSync(tmpdir()), 'tf-world-'));
      try {
        chmodSync(worldDir, 0o777);
        assert.throws(
          () => new SqliteSpentVoucherStore({ path: join(worldDir, 'db.sqlite') }),
          (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
        );
      } finally {
        rmSync(worldDir, { recursive: true, force: true });
      }

      // Invalid special paths rejected
      for (const badPath of ['', ':memory:', 'file:test.db', `${dir}/bad\0.db`, join(dir, 'missing-sub', 'db.sqlite')]) {
        assert.throws(
          () => new SqliteSpentVoucherStore({ path: badPath }),
          (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
        );
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('sets PRAGMA busy_timeout before journal_mode = DELETE so concurrent locked opens wait cleanly', async () => {
    const dir = makePrivateTempDir();
    try {
      const dbPath = join(dir, 'concurrent.db');
      const initial = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 100 });
      assert.equal(initial.record('pre-existing', 5), true);
      initial.close();

      const workerScript = `
        const { parentPort, workerData } = require('node:worker_threads');
        const { DatabaseSync } = require('node:sqlite');
        const db = new DatabaseSync(workerData.dbPath);
        db.exec('BEGIN EXCLUSIVE');
        db.prepare('INSERT INTO spent_vouchers (nullifier, epoch) VALUES (?, ?)').run('from-worker', 5);
        parentPort.postMessage('locked');
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 200);
        db.exec('COMMIT');
        db.close();
      `;

      const worker = new Worker(workerScript, { eval: true, workerData: { dbPath } });
      try {
        await new Promise<void>((resolve, reject) => {
          worker.once('error', reject);
          worker.on('message', (msg: unknown) => {
            if (msg === 'locked') resolve();
          });
        });

        // Must wait on busy_timeout before PRAGMA journal_mode = DELETE instead of throwing database is locked
        const store = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 100 });
        try {
          assert.equal(store.size, 2);
          assert.equal(store.has('pre-existing'), true);
          assert.equal(store.has('from-worker'), true);
          assert.equal(store.record('after-open', 6), true);
          assert.deepEqual(readdirSync(dir), ['concurrent.db']);
        } finally {
          store.close();
        }

        await new Promise<void>((resolve, reject) => {
          worker.once('error', reject);
          worker.once('exit', (code) => {
            if (code === 0) resolve();
            else reject(new Error(`Worker exited with code ${code}`));
          });
        });
      } finally {
        await worker.terminate();
      }

      // Also verify clean WAL -> DELETE transition removes -wal/-shm siblings
      const walDbPath = join(dir, 'wal-migrate.db');
      const walDb = new DatabaseSync(walDbPath);
      walDb.exec(
        'PRAGMA journal_mode = WAL;' +
        'CREATE TABLE IF NOT EXISTS spent_vouchers (nullifier TEXT PRIMARY KEY NOT NULL, epoch INTEGER NOT NULL);' +
        "INSERT INTO spent_vouchers (nullifier, epoch) VALUES ('from-wal', 7);",
      );
      walDb.close();
      chmodSync(walDbPath, 0o600);
      const migrated = new SqliteSpentVoucherStore({ path: walDbPath, maxEntries: 100 });
      try {
        assert.equal(migrated.has('from-wal'), true);
        assert.equal(migrated.size, 1);
      } finally {
        migrated.close();
      }
      assert.deepEqual(readdirSync(dir).sort(), ['concurrent.db', 'wal-migrate.db']);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
