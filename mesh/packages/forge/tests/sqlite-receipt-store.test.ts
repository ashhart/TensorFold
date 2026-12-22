import * as assert from 'node:assert/strict';
import { chmodSync, mkdirSync, mkdtempSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import { Worker } from 'node:worker_threads';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  FORGE_CLAIM_GRACE_PERIOD_SEC,
  ForgeCoordinator,
  ForgeCoordinatorError,
  ForgeError,
  InMemoryForgeReceiptStore,
  SqliteForgeReceiptStore,
  computeSlotHash,
  deriveEvmAddressFromSecp256k1PrivateKey,
  mergeQuorumAttestations,
  signEvmDigestSecp256k1,
  signForgeManifest,
  signPayoutAttestation,
  verifyPayoutAttestation,
  type ForgeEip712Domain,
  type ForgeJobManifest,
  type ForgeLeaseReceiptRecord,
  type ForgePayoutAttestation,
} from '../src/index.js';

const NOW_UNIX = 1_760_000_000;
const NOW_MS = NOW_UNIX * 1000;
const ESCROW_ADDR = '0x1111111111111111111111111111111111111111';
const RECIPIENT_ADDR = '0x2222222222222222222222222222222222222222';
const SPONSOR_ADDR = '0x3333333333333333333333333333333333333333';
const PK_1 = '0x0000000000000000000000000000000000000000000000000000000000000001';
const PK_2 = '0x0000000000000000000000000000000000000000000000000000000000000002';

function makePrivateDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'tf-forge-sqlite-rcpt-'));
  chmodSync(dir, 0o700);
  return dir;
}

async function makeSignedQuorumAttestation(slotIndex: number, expiry = NOW_UNIX + 3_600): Promise<ForgePayoutAttestation> {
  const v1 = generateWitnessKeyPair();
  const v2 = generateWitnessKeyPair();
  const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: ESCROW_ADDR };
  const receipt = {
    jobId: `0x${'aa'.repeat(32)}`,
    slotHash: computeSlotHash('b'.repeat(64), 0, slotIndex),
    artifactHash: `0x${'cc'.repeat(32)}`,
    payoutRecipient: RECIPIENT_ADDR,
    amountUsdc: 2_500_000_000_000n,
    expiry,
  };
  const a1 = await signPayoutAttestation({
    domain,
    receipt,
    signer: v1,
    evmSigner: async (d) => signEvmDigestSecp256k1(d, PK_1),
    evmSignerAddress: deriveEvmAddressFromSecp256k1PrivateKey(PK_1),
  });
  const a2 = await signPayoutAttestation({
    domain,
    receipt,
    signer: v2,
    evmSigner: async (d) => signEvmDigestSecp256k1(d, PK_2),
    evmSignerAddress: deriveEvmAddressFromSecp256k1PrivateKey(PK_2),
  });
  return mergeQuorumAttestations([a1, a2], 2).attestation;
}

function makeSignedManifest(slotCount = 2): ForgeJobManifest {
  const kp = generateWitnessKeyPair();
  return signForgeManifest(
    {
      version: 1,
      jobId: `sqlite-rcpt-job-${slotCount}`,
      modelId: 'org/model',
      modelCommitSha: 'a'.repeat(40),
      weightsMerkleRoot: 'b'.repeat(64),
      workloadKind: 'quant_slice',
      slotCount,
      slotSpec: { layerStart: 0, layerEnd: 1, expertsPerLayer: 2, targetBitWidths: [4] },
      bountyPerSlotUsdc: 5_000_000n,
      escrowContract: ESCROW_ADDR,
      escrowSponsorAddress: SPONSOR_ADDR,
      escrowSaltHex: `0x${'12'.repeat(32)}`,
      chainId: 8453,
      maxLeaseMs: 60_000,
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: false,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
      allowedBackends: ['cuda', 'mlx_tf'],
      minFreeMemMib: 4096,
      sponsorPubKeyHex: kp.publicKeyHex,
      createdAtUnix: NOW_UNIX - 60,
      expiresAtUnix: NOW_UNIX + 3_600,
    },
    kp,
  );
}

describe('SqliteForgeReceiptStore', () => {
  it('persists attested, pending, and ephemeral receipts across close/reopen with exact BigInt round-trip fidelity', async () => {
    const dir = makePrivateDir();
    const dbPath = join(dir, 'receipts.sqlite');
    try {
      const att = await makeSignedQuorumAttestation(0, NOW_UNIX + 7_200);
      const jobHashA = 'a'.repeat(64);
      const jobHashB = 'b'.repeat(64);
      const recAttested: ForgeLeaseReceiptRecord = {
        leaseId: '1'.repeat(32),
        jobHash: jobHashA,
        slotIndex: 0,
        roundIndex: 0,
        workerAnonId: 'worker-alpha',
        status: 'attested',
        payoutReady: true,
        attestation: att,
        expiresAtUnix: NOW_UNIX + 7_200,
      };
      const recPending: ForgeLeaseReceiptRecord = {
        leaseId: '2'.repeat(32),
        jobHash: jobHashA,
        slotIndex: 1,
        roundIndex: 0,
        workerAnonId: 'worker-beta',
        status: 'pending',
        payoutReady: false,
        expiresAtUnix: NOW_UNIX + 3_600,
      };
      const recRejected: ForgeLeaseReceiptRecord = {
        leaseId: '3'.repeat(32),
        jobHash: jobHashB,
        slotIndex: 0,
        roundIndex: 1,
        workerAnonId: 'worker-alpha',
        status: 'rejected',
        payoutReady: false,
        reason: 'gate3 mismatch',
        expiresAtUnix: NOW_UNIX + 1_800,
      };

      const store1 = new SqliteForgeReceiptStore({ path: dbPath });
      assert.equal(statSync(dbPath).mode & 0o777, 0o600);
      store1.set(recAttested.leaseId, recAttested, NOW_UNIX);
      store1.put(recPending.leaseId, recPending, NOW_UNIX);
      store1.set(recRejected.leaseId, recRejected, NOW_UNIX);
      assert.equal(store1.size, 3);
      assert.equal(store1.listByJob(jobHashA).length, 2);
      assert.equal(store1.listByWorker('worker-alpha').length, 2);
      store1.close();
      assert.equal(store1.isClosed, true);
      assert.throws(() => store1.get(recAttested.leaseId), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');

      // Reopen fresh instance and verify durability + BigInt fidelity + EIP-712 verification
      const store2 = new SqliteForgeReceiptStore({ path: dbPath });
      assert.equal(store2.size, 3);
      const loadedAtt = store2.get(recAttested.leaseId);
      assert.ok(loadedAtt);
      assert.equal(loadedAtt.status, 'attested');
      assert.equal(loadedAtt.payoutReady, true);
      const loadedPayload = loadedAtt.attestation as ForgePayoutAttestation;
      assert.equal(typeof loadedPayload.amountUsdc, 'bigint');
      assert.equal(loadedPayload.amountUsdc, 2_500_000_000_000n);
      assert.equal(verifyPayoutAttestation(loadedPayload), true);
      assert.deepEqual(store2.get(recPending.leaseId), recPending);
      assert.deepEqual(store2.get(recRejected.leaseId), recRejected);
      assert.deepEqual(
        store2.listByJob(jobHashA).map((r) => r.leaseId),
        [recAttested.leaseId, recPending.leaseId],
      );
      assert.deepEqual(
        store2.listByWorker('worker-alpha').map((r) => r.leaseId),
        [recAttested.leaseId, recRejected.leaseId],
      );
      assert.equal(Array.from(store2.entries()).length, 3);
      assert.equal(store2.delete(recRejected.leaseId), true);
      assert.equal(store2.delete(recRejected.leaseId), false);
      assert.equal(store2.size, 2);
      store2.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('never evicts unexpired attested receipts, throws CapacityExceeded when full, and prunes only after expiry', async () => {
    const dir = makePrivateDir();
    const dbPath = join(dir, 'bounded.sqlite');
    try {
      const store = new SqliteForgeReceiptStore({
        path: dbPath,
        maxProtectedAttestedReceipts: 2,
        maxPendingReceipts: 2,
        maxNonAttestedReceipts: 2,
      });
      const att0 = await makeSignedQuorumAttestation(0, NOW_UNIX + 100);
      const att1 = await makeSignedQuorumAttestation(1, NOW_UNIX + 200);
      const att2 = await makeSignedQuorumAttestation(2, NOW_UNIX + 300);

      store.set('a'.repeat(32), {
        leaseId: 'a'.repeat(32), jobHash: '1'.repeat(64), slotIndex: 0, roundIndex: 0,
        workerAnonId: 'w-0', status: 'attested', payoutReady: true, attestation: att0, expiresAtUnix: NOW_UNIX + 100,
      }, NOW_UNIX);
      store.set('b'.repeat(32), {
        leaseId: 'b'.repeat(32), jobHash: '1'.repeat(64), slotIndex: 1, roundIndex: 0,
        workerAnonId: 'w-1', status: 'attested', payoutReady: true, attestation: att1, expiresAtUnix: NOW_UNIX + 200,
      }, NOW_UNIX);

      // Flood ephemeral and pending buckets: protected attested receipts MUST remain untouched
      for (let i = 0; i < 6; i++) {
        store.set(`e${String(i).padStart(31, '0')}`, {
          leaseId: `e${String(i).padStart(31, '0')}`, jobHash: '2'.repeat(64), slotIndex: i, roundIndex: 0,
          workerAnonId: 'w-noise', status: 'rejected', payoutReady: false, expiresAtUnix: NOW_UNIX + 100,
        }, NOW_UNIX);
        store.set(`p${String(i).padStart(31, '0')}`, {
          leaseId: `p${String(i).padStart(31, '0')}`, jobHash: '2'.repeat(64), slotIndex: i, roundIndex: 0,
          workerAnonId: 'w-pending', status: 'pending', payoutReady: false, expiresAtUnix: NOW_UNIX + 100,
        }, NOW_UNIX);
      }
      assert.deepEqual(store.getProtectedCapacity(NOW_UNIX), { used: 2, max: 2, available: 0 });
      assert.ok(store.get('a'.repeat(32)));
      assert.ok(store.get('b'.repeat(32)));

      // At exact expiry boundary (now === expiresAtUnix), receipt is STILL unexpired -> MUST throw CapacityExceeded
      assert.throws(
        () => store.set('c'.repeat(32), {
          leaseId: 'c'.repeat(32), jobHash: '1'.repeat(64), slotIndex: 2, roundIndex: 0,
          workerAnonId: 'w-2', status: 'attested', payoutReady: true, attestation: att2, expiresAtUnix: NOW_UNIX + 300,
        }, NOW_UNIX + 100),
        (e: unknown) => e instanceof ForgeError && e.code === 'CapacityExceeded',
      );
      assert.ok(store.get('a'.repeat(32)));
      assert.ok(store.get('b'.repeat(32)));
      assert.equal(store.get('c'.repeat(32)), undefined);

      // One second past att0's expiry: sweep frees slot 0 and allows inserting att2 while preserving att1
      store.set('c'.repeat(32), {
        leaseId: 'c'.repeat(32), jobHash: '1'.repeat(64), slotIndex: 2, roundIndex: 0,
        workerAnonId: 'w-2', status: 'attested', payoutReady: true, attestation: att2, expiresAtUnix: NOW_UNIX + 300,
      }, NOW_UNIX + 101);
      assert.equal(store.get('a'.repeat(32)), undefined);
      assert.ok(store.get('b'.repeat(32)));
      assert.ok(store.get('c'.repeat(32)));

      // pruneExpired removes all receipts with expiresAtUnix < nowUnix
      const pruned = store.pruneExpired(NOW_UNIX + 201);
      assert.ok(pruned >= 1);
      assert.equal(store.get('b'.repeat(32)), undefined);
      assert.ok(store.get('c'.repeat(32)));
      store.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects symlink paths, symlink parent dirs, symlink siblings, group/world-writable dirs, and non-file URIs', () => {
    const dir = makePrivateDir();
    try {
      for (const badPath of ['', ':memory:', 'file:receipts.db', 'bad\0path.db', join(dir, 'missing-dir', 'r.db')]) {
        assert.throws(
          () => new SqliteForgeReceiptStore({ path: badPath }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
      }

      // Symlink DB path rejected via O_NOFOLLOW
      const realDb = join(dir, 'real.sqlite');
      writeFileSync(realDb, '', { mode: 0o600 });
      const symDb = join(dir, 'sym.sqlite');
      symlinkSync(realDb, symDb);
      assert.throws(
        () => new SqliteForgeReceiptStore({ path: symDb }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );

      // Symlink parent directory rejected
      const realSub = join(dir, 'sub');
      mkdirSync(realSub, { mode: 0o700 });
      const symParent = join(dir, 'sym-parent');
      symlinkSync(realSub, symParent);
      assert.throws(
        () => new SqliteForgeReceiptStore({ path: join(symParent, 'r.sqlite') }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );

      // Group/world-writable parent directory rejected
      const unsafeDir = join(dir, 'world-writable');
      mkdirSync(unsafeDir, { mode: 0o700 });
      chmodSync(unsafeDir, 0o777);
      assert.throws(
        () => new SqliteForgeReceiptStore({ path: join(unsafeDir, 'r.sqlite') }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );

      // Symlink SQLite sibling (-journal / -wal / -shm) rejected
      for (const suffix of ['-journal', '-wal', '-shm']) {
        const siblingTarget = join(dir, `sib-target${suffix}`);
        writeFileSync(siblingTarget, '', { mode: 0o600 });
        const candidateDb = join(dir, `cand-${suffix.slice(1)}.sqlite`);
        symlinkSync(siblingTarget, `${candidateDb}${suffix}`);
        assert.throws(
          () => new SqliteForgeReceiptStore({ path: candidateDb }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('integrates with ForgeCoordinator directly and as InMemoryForgeReceiptStore overflowStore across restarts', async () => {
    const dir = makePrivateDir();
    const directPath = join(dir, 'coord-direct.sqlite');
    const overflowPath = join(dir, 'coord-overflow.sqlite');
    try {
      const manifest = makeSignedManifest(2);
      const att0 = await makeSignedQuorumAttestation(0, manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC);
      const att1 = await makeSignedQuorumAttestation(1, manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC);

      // 1. Direct SqliteForgeReceiptStore backing ForgeCoordinator with bounded capacity = 1
      const store1 = new SqliteForgeReceiptStore({ path: directPath, maxProtectedAttestedReceipts: 1 });
      const coord1 = new ForgeCoordinator({
        now: () => NOW_MS,
        receiptStore: store1,
        onEvaluateSubmission: () => ({ accepted: true, payoutReady: true, attestation: att0 }),
      });
      const { jobHash } = coord1.registerJob(manifest, NOW_UNIX);
      const l0 = coord1.claimSlot({ jobHash, workerAnonId: 'w-sql-0', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'sq-0' })!;
      const out0 = await coord1.submitArtifact({ leaseId: l0.leaseId, workerAnonId: 'w-sql-0', artifactBytes: new Uint8Array([1, 2]), nowMs: NOW_MS });
      assert.equal(out0.accepted, true);
      assert.equal(out0.payoutReady, true);

      // Capacity = 1 is now full of unexpired receipt -> next claimSlot fails closed with ReceiptStoreFull
      assert.throws(
        () => coord1.claimSlot({ jobHash, workerAnonId: 'w-sql-1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'sq-1' }),
        (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'ReceiptStoreFull',
      );
      coord1.destroy();
      store1.close();

      // Reopen on fresh coordinator instance and verify receipt survived restart
      const store2 = new SqliteForgeReceiptStore({ path: directPath, maxProtectedAttestedReceipts: 1 });
      const coord2 = new ForgeCoordinator({ now: () => NOW_MS, receiptStore: store2 });
      const recovered = coord2.getLeaseReceipt(l0.leaseId, 'w-sql-0', NOW_MS);
      assert.equal(recovered.status, 'attested');
      assert.equal(recovered.payoutReady, true);
      assert.equal((recovered.attestation as ForgePayoutAttestation).amountUsdc, 2_500_000_000_000n);
      assert.equal(verifyPayoutAttestation(recovered.attestation as ForgePayoutAttestation), true);
      coord2.destroy();
      store2.close();

      // 2. SqliteForgeReceiptStore as overflowStore behind InMemoryForgeReceiptStore
      const cold1 = new SqliteForgeReceiptStore({ path: overflowPath, maxProtectedAttestedReceipts: 4 });
      const tiered1 = new InMemoryForgeReceiptStore({ maxProtectedAttestedReceipts: 1, overflowStore: cold1 });
      let call = 0;
      const coordTiered = new ForgeCoordinator({
        now: () => NOW_MS,
        receiptStore: tiered1,
        onEvaluateSubmission: () => ({ accepted: true, payoutReady: true, attestation: call++ === 0 ? att0 : att1 }),
      });
      const { jobHash: h2 } = coordTiered.registerJob(manifest, NOW_UNIX);
      const t0 = coordTiered.claimSlot({ jobHash: h2, workerAnonId: 'w-ov-0', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'ov-0' })!;
      await coordTiered.submitArtifact({ leaseId: t0.leaseId, workerAnonId: 'w-ov-0', artifactBytes: new Uint8Array([1]), nowMs: NOW_MS });
      const t1 = coordTiered.claimSlot({ jobHash: h2, workerAnonId: 'w-ov-1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'ov-1' })!;
      await coordTiered.submitArtifact({ leaseId: t1.leaseId, workerAnonId: 'w-ov-1', artifactBytes: new Uint8Array([2]), nowMs: NOW_MS });
      assert.equal(coordTiered.getLeaseReceipt(t0.leaseId, 'w-ov-0', NOW_MS).status, 'attested');
      assert.equal(coordTiered.getLeaseReceipt(t1.leaseId, 'w-ov-1', NOW_MS).status, 'attested');
      coordTiered.destroy();
      cold1.close();

      // Spilled receipt t0 persists in SQLite after restart
      const cold2 = new SqliteForgeReceiptStore({ path: overflowPath, maxProtectedAttestedReceipts: 4 });
      const spilled = cold2.get(t0.leaseId);
      assert.ok(spilled);
      assert.equal(spilled.status, 'attested');
      assert.equal((spilled.attestation as ForgePayoutAttestation).amountUsdc, 2_500_000_000_000n);
      cold2.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('preserves exact global FIFO ordering across multiple connections and rejects non-finite/negative nowUnix', () => {
    const dir = makePrivateDir();
    const dbPath = join(dir, 'multi-conn.sqlite');
    try {
      const connA = new SqliteForgeReceiptStore({ path: dbPath, maxNonAttestedReceipts: 3 });
      const connB = new SqliteForgeReceiptStore({ path: dbPath, maxNonAttestedReceipts: 3 });
      const jobHash = 'c'.repeat(64);
      const makeRec = (id: string, slot: number): ForgeLeaseReceiptRecord => ({
        leaseId: id,
        jobHash,
        slotIndex: slot,
        roundIndex: 0,
        workerAnonId: 'w-fifo',
        status: 'rejected',
        payoutReady: false,
        expiresAtUnix: NOW_UNIX + 600,
      });

      const id1 = '1'.repeat(32);
      const id2 = '2'.repeat(32);
      const id3 = '3'.repeat(32);
      const id4 = '4'.repeat(32);
      const id5 = '5'.repeat(32);

      // Interleave writes across two open connections; atomic SQL MAX(seq)+1 must preserve global FIFO
      connA.set(id1, makeRec(id1, 1), NOW_UNIX);
      connB.set(id2, makeRec(id2, 2), NOW_UNIX);
      connA.set(id3, makeRec(id3, 3), NOW_UNIX);
      connB.set(id4, makeRec(id4, 4), NOW_UNIX); // evicts id1 (oldest globally)
      connA.set(id5, makeRec(id5, 5), NOW_UNIX); // evicts id2 (next oldest globally)

      assert.equal(connA.get(id1), undefined);
      assert.equal(connB.get(id2), undefined);
      assert.deepEqual(
        connA.listByJob(jobHash).map((r) => r.leaseId),
        [id3, id4, id5],
      );
      assert.deepEqual(
        connB.listByJob(jobHash).map((r) => r.leaseId),
        [id3, id4, id5],
      );

      // Reject non-finite / negative / fractional nowUnix across every method accepting nowUnix
      const badTimes = [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN, -1, 1.5];
      for (const bad of badTimes) {
        assert.throws(() => connA.set(id3, makeRec(id3, 3), bad), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
        assert.throws(() => connA.put(id3, makeRec(id3, 3), bad), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
        assert.throws(() => connA.getProtectedCapacity(bad), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
        assert.throws(() => connA.sweepExpiredProtected(bad), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
        assert.throws(() => connA.sweepExpiredPending(bad), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
        assert.throws(() => connA.pruneExpired(bad), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
      }
      connA.close();
      connB.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('sets PRAGMA busy_timeout before journal_mode so concurrent opening waits instead of failing SQLITE_BUSY', async () => {
    const dir = makePrivateDir();
    const dbPath = join(dir, 'busy-open.sqlite');
    try {
      const seed = new SqliteForgeReceiptStore({ path: dbPath });
      seed.close();

      let lockReady!: () => void;
      const readyPromise = new Promise<void>((resolve) => { lockReady = resolve; });
      const holder = new Worker(
        `
        const { parentPort, workerData } = require('node:worker_threads');
        const { DatabaseSync } = require('node:sqlite');
        const db = new DatabaseSync(workerData.dbPath);
        db.exec('BEGIN EXCLUSIVE');
        parentPort.postMessage('locked');
        setTimeout(() => {
          db.exec('COMMIT');
          db.close();
          parentPort.postMessage('released');
        }, 200);
        `,
        { eval: true, workerData: { dbPath } },
      );
      const donePromise = new Promise<void>((resolve, reject) => {
        holder.on('message', (msg) => {
          if (msg === 'locked') lockReady();
          if (msg === 'released') resolve();
        });
        holder.on('error', reject);
      });
      await readyPromise;

      const store = new SqliteForgeReceiptStore({ path: dbPath });
      assert.equal(store.size, 0);
      store.close();
      await donePromise;
      await holder.terminate();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
