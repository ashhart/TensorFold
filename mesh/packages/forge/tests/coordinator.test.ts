import * as assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { describe, it } from 'node:test';
import { ZeroLogLogger, generateWitnessKeyPair } from '@tensorfold/core';
import {
  SpentVoucherStore,
  createBlindedVoucherRequest,
  generateVoucherIssuerKeys,
  signBlindedVoucher,
  solveChallenge,
  unblindVoucherSignature,
} from '@tensorfold/privacy';
import { StreamingDiLoCoAggregator, computeCheckpointSha256 } from '../src/aggregator.js';
import { packForgeArtifact } from '../src/artifact-format.js';
import {
  ForgeCoordinator,
  ForgeCoordinatorError,
  ForgeSybilGuard,
  InMemoryForgeReceiptStore,
  type ForgeLeaseReceiptRecord,
  type ForgeReceiptStore,
} from '../src/coordinator.js';
import {
  deriveEvmAddressFromSecp256k1PrivateKey,
  signEvmDigestSecp256k1,
} from '../src/eip712.js';
import { TF_GRAD_MODE, encodePseudoGradient } from '../src/grad-codec.js';
import {
  signForgeManifest,
  type ForgeJobManifest,
} from '../src/manifest.js';
import { STAGE_ACTIVE, STAGE_DRAINING, STAGE_PAUSED, type ForgeStageState } from '../src/preemption.js';
import { createForgeSubmissionEvaluator } from '../src/runtime.js';
import { FORGE_CLAIM_GRACE_PERIOD_SEC, ForgeError, FORGE_MAX_CHECKPOINT_PARAMS } from '../src/types.js';
import { decodeRoundCheckpointFrame } from '../src/http-transport-io.js';
import { ForgeVerifier, normalizeModelWitnessSegment, signAndPackForgeArtifact } from '../src/verifier.js';
import { deriveWorkerAnonId } from '../src/worker.js';

const NOW_MS = 1_700_000_000_000;
const NOW_UNIX = Math.floor(NOW_MS / 1000);
const ESCROW = '0x1111111111111111111111111111111111111111';
const PAYOUT = '0x2222222222222222222222222222222222222222';

function makeSignedManifest(overrides: Partial<ForgeJobManifest> = {}): ForgeJobManifest {
  const sponsor = generateWitnessKeyPair();
  const base: ForgeJobManifest = {
    version: 1,
    jobId: 'coord-job-1',
    modelId: 'Qwen/Qwen3-30B-A3B',
    modelCommitSha: 'a'.repeat(40),
    weightsMerkleRoot: 'b'.repeat(64),
    workloadKind: 'quant_slice',
    slotCount: 3,
    slotSpec: {
      kind: 'quant_slice',
      layerStart: 0,
      layerEnd: 3,
      expertsPerLayer: 4,
      targetBitWidths: [4],
    },
    bountyPerSlotUsdc: 1_000_000n,
    escrowContract: ESCROW,
    chainId: 8453,
    maxLeaseMs: 120_000,
    verificationPolicy: {
      maxProxyErr: 0.05,
      requireHeldoutChallenge: false,
      requireWitness: true,
      requireConfidential: false,
      minQuorumVerifiers: 1,
    },
    allowedBackends: ['mlx_tf', 'cuda'],
    minFreeMemMib: 8192,
    sponsorPubKeyHex: sponsor.publicKeyHex,
    createdAtUnix: NOW_UNIX - 60,
    expiresAtUnix: NOW_UNIX + 3600,
    ...overrides,
  };
  return signForgeManifest(base, sponsor);
}

function makeArtifactBytes(jobHash: string, slotIndex: number, roundIndex: number, workerAnonId: string, workloadKind: ForgeJobManifest['workloadKind']): Uint8Array {
  const kp = generateWitnessKeyPair();
  return packForgeArtifact({
    jobHash,
    slotIndex,
    roundIndex,
    workloadKind,
    workerAnonId,
    workerPayoutAddress: PAYOUT,
    backend: 'mlx_tf',
    nonceHex: randomBytes(16).toString('hex'),
    timestampMs: NOW_MS,
    witnessPath: 'qwen3-30b/mlx_tf/tp1/q4_0/text',
    witnessDigestHex: 'c'.repeat(64),
    witnessSigningPubKeyHex: kp.publicKeyHex,
    witnessReceiptSigHex: 'd'.repeat(128),
    witnessInstanceHex: 'e'.repeat(32),
    witnessEpoch: 1,
    promptTokens: 16,
    completionTokens: 8,
    topkLogitSha256: 'f'.repeat(64),
    tensors: [{ name: 'w.q', dtype: 'u8', shape: [4], data: new Uint8Array([1, 2, 3, 4]) }],
    metrics: { proxy_err: 0.01 },
  });
}

describe('ForgeCoordinator', () => {
  it('verifies manifest signature before storing and rejects tampered or expired manifests', () => {
    const logs: string[] = [];
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      logger: new ZeroLogLogger({ service: 'coord-test', onForbiddenKey: 'throw', sink: (l) => logs.push(l) }),
    });
    const signed = makeSignedManifest();
    const unsigned: ForgeJobManifest = { ...signed, signatureHex: undefined };
    assert.throws(() => coord.registerJob(unsigned), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature');
    assert.equal(coord.listManifests().length, 0);

    const tampered: ForgeJobManifest = { ...signed, slotCount: 99 };
    assert.throws(() => coord.registerJob(tampered), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature');
    assert.equal(coord.listManifests().length, 0);

    const expired = makeSignedManifest({ createdAtUnix: NOW_UNIX - 1000, expiresAtUnix: NOW_UNIX - 1 });
    assert.throws(() => coord.registerJob(expired), (e: unknown) => e instanceof ForgeError && e.code === 'ExpiredManifest');

    const reg = coord.registerJob(signed);
    assert.equal(reg.slotCount, 3);
    assert.equal(coord.listManifests().length, 1);
    assert.throws(() => coord.registerJob(signed), (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'JobAlreadyExists');
    assert.ok(logs.length >= 1);
  });

  it('enforces stateless Hashcash PoW without IP tracking and blocks PoW replay', () => {
    const powSecret = randomBytes(32);
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      powSecret,
      powDifficultyBits: 4,
      powTtlMs: 60_000,
    });
    const { jobHash } = coord.registerJob(makeSignedManifest());

    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-1', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'req-0' }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'SybilCheckFailed',
    );

    const challenge = coord.issuePowChallenge(NOW_MS);
    const sol = solveChallenge(challenge);
    const lease = coord.claimSlot({
      jobHash, workerAnonId: 'w-1', backend: 'mlx_tf', freeMemMib: 16384,
      claimRequestId: 'req-1', pow: { challenge, counter: sol.counter },
    });
    assert.ok(lease);
    assert.equal(lease.slotIndex, 0);

    // Idempotent retry returns identical active lease without failing PoW replay
    const retry = coord.claimSlot({
      jobHash, workerAnonId: 'w-1', backend: 'mlx_tf', freeMemMib: 16384,
      claimRequestId: 'req-1', pow: { challenge, counter: sol.counter },
    });
    assert.equal(retry?.leaseId, lease.leaseId);

    // Replaying same PoW on a new claimRequestId fails closed
    assert.throws(
      () => coord.claimSlot({
        jobHash, workerAnonId: 'w-1', backend: 'mlx_tf', freeMemMib: 16384,
        claimRequestId: 'req-2', pow: { challenge, counter: sol.counter },
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'SybilCheckFailed',
    );
  });

  it('enforces RSA-2048 blind vouchers and rejects double-spend without burning vouchers on empty queues', () => {
    const issuer = generateVoucherIssuerKeys(2048);
    const spentStore = new SpentVoucherStore();
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      voucherIssuerPubKey: issuer.publicKey,
      spentVoucherStore: spentStore,
      voucherExpectedTierId: 'forge-worker',
      voucherCurrentEpoch: 7,
    });
    const { jobHash } = coord.registerJob(makeSignedManifest({ slotCount: 1 }));

    const req1 = createBlindedVoucherRequest(issuer.publicKey, 'forge-worker', 7);
    const blindSig1 = signBlindedVoucher(issuer.privateKey, req1.blinded);
    const voucher1 = unblindVoucherSignature(req1.state, blindSig1);
    req1.state.zeroize();

    const lease = coord.claimSlot({
      jobHash, workerAnonId: 'w-v1', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'v-1', voucher: voucher1,
    });
    assert.ok(lease);

    // Queue is now empty: voucher2 must NOT be burned when claimSlot returns null
    const req2 = createBlindedVoucherRequest(issuer.publicKey, 'forge-worker', 7);
    const voucher2 = unblindVoucherSignature(req2.state, signBlindedVoucher(issuer.privateKey, req2.blinded));
    req2.state.zeroize();

    const empty = coord.claimSlot({
      jobHash, workerAnonId: 'w-v2', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'v-2', voucher: voucher2,
    });
    assert.equal(empty, null);

    // Release slot 0, verify voucher1 double-spend is rejected, and voucher2 succeeds
    assert.equal(coord.releaseLease(lease.leaseId, 'w-v1'), true);
    assert.throws(
      () => coord.claimSlot({
        jobHash, workerAnonId: 'w-v2', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'v-replay', voucher: voucher1,
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'SybilCheckFailed',
    );
    const lease2 = coord.claimSlot({
      jobHash, workerAnonId: 'w-v2', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'v-3', voucher: voucher2,
    });
    assert.ok(lease2);
    assert.equal(lease2.slotIndex, 0);
  });

  it('caps heartbeats at maxDeadlineMs, reclaims expired leases, and releases immediately on preemption', () => {
    let clock = NOW_MS;
    const coord = new ForgeCoordinator({ now: () => clock, defaultLeaseMs: 30_000, maxConcurrentLeasesPerWorker: 1 });
    const { jobHash } = coord.registerJob(makeSignedManifest({ slotCount: 2, maxLeaseMs: 50_000 }));

    // Rejects disallowed backend and insufficient RAM
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'vulkan_tf', freeMemMib: 16384, claimRequestId: 'c1' }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'IncompatibleWorker',
    );
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'mlx_tf', freeMemMib: 4096, claimRequestId: 'c2' }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'IncompatibleWorker',
    );

    const l1 = coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'c3' })!;
    assert.equal(l1.expiresAtMs, NOW_MS + 30_000);
    assert.equal(l1.maxDeadlineMs, NOW_MS + 50_000);

    // Enforces maxConcurrentLeasesPerWorker = 1
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'c4' }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseLimitReached',
    );

    // Wrong worker cannot heartbeat or release
    assert.throws(
      () => coord.heartbeatLease(l1.leaseId, 'w-evil', clock + 10_000),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );
    assert.throws(
      () => coord.releaseLease(l1.leaseId, 'w-evil'),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );

    // Heartbeat extends expiresAtMs strictly capped at maxDeadlineMs
    clock = NOW_MS + 25_000;
    const hb = coord.heartbeatLease(l1.leaseId, 'w-a', clock, 60_000);
    assert.equal(hb.expiresAtMs, NOW_MS + 50_000);

    // Advance past maxDeadlineMs -> lease expires and slot returns to open
    clock = NOW_MS + 50_000;
    assert.throws(
      () => coord.heartbeatLease(l1.leaseId, 'w-a', clock),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseExpired',
    );
    const progAfterExpire = coord.getJobProgress(jobHash, clock);
    assert.equal(progAfterExpire.open, 2);
    assert.equal(progAfterExpire.leased, 0);

    // Instant release returns slot immediately to open
    const l2 = coord.claimSlot({ jobHash, workerAnonId: 'w-b', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'c5' })!;
    assert.equal(coord.getJobProgress(jobHash, clock).leased, 1);
    assert.equal(coord.releaseLease(l2.leaseId, 'w-b'), true);
    assert.equal(coord.releaseLease(l2.leaseId, 'w-b'), false);
    assert.equal(coord.getJobProgress(jobHash, clock).open, 2);
  });

  it('closes overcommitted disagg_train rounds at targetQuorum, releases stragglers, and opens nextRound', async () => {
    const coord = new ForgeCoordinator({ now: () => NOW_MS, maxConcurrentLeasesPerWorker: 1, allowSchedulingOnlyMode: true });
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-1',
      workloadKind: 'disagg_train',
      slotCount: 3,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 256,
        innerSteps: 4,
        targetQuorum: 2,
        overcommitExtra: 1,
        outerLr: 0.5,
        outerMomentum: 0.9,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });
    const { jobHash, slotCount } = coord.registerJob(trainManifest);
    assert.equal(slotCount, 3);

    const l0 = coord.claimSlot({ jobHash, workerAnonId: 'w-0', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'r0-0' })!;
    const l1 = coord.claimSlot({ jobHash, workerAnonId: 'w-1', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'r0-1' })!;
    const l2 = coord.claimSlot({ jobHash, workerAnonId: 'w-2', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'r0-2' })!;

    const out0 = await coord.submitArtifact({
      leaseId: l0.leaseId, workerAnonId: 'w-0',
      artifactBytes: makeArtifactBytes(jobHash, l0.slotIndex, 0, 'w-0', 'disagg_train'),
    });
    assert.equal(out0.accepted, true);
    assert.equal(out0.roundClosed, undefined);

    const out1 = await coord.submitArtifact({
      leaseId: l1.leaseId, workerAnonId: 'w-1',
      artifactBytes: makeArtifactBytes(jobHash, l1.slotIndex, 0, 'w-1', 'disagg_train'),
    });
    assert.equal(out1.accepted, true);
    assert.equal(out1.roundClosed, true);
    assert.equal(out1.nextRound, 1);

    const prog = coord.getJobProgress(jobHash);
    assert.equal(prog.currentRound, 1);
    assert.equal(prog.completedRounds, 1);
    assert.equal(prog.open, 3);
    assert.equal(prog.leased, 0);

    // Straggler w-2's round-0 lease is cancelled, and w-2 can immediately claim in round 1
    await assert.rejects(
      () => coord.submitArtifact({
        leaseId: l2.leaseId, workerAnonId: 'w-2',
        artifactBytes: makeArtifactBytes(jobHash, l2.slotIndex, 0, 'w-2', 'disagg_train'),
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseClosed',
    );
    const r1Lease = coord.claimSlot({ jobHash, workerAnonId: 'w-2', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'r1-2' });
    assert.ok(r1Lease);
    assert.equal(r1Lease.roundIndex, 1);
  });

  it('permanently chokes Byzantine workers, re-opens slots, and never exposes PII in progress', async () => {
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      maxConcurrentLeasesPerWorker: 2,
      maxWorkerFailures: 2,
      onEvaluateSubmission: async (ctx) => {
        if (ctx.lease.workerAnonId === 'w-byz') return { accepted: false, byzantine: true, reason: 'Poisoned gradient' };
        if (ctx.lease.workerAnonId === 'w-flaky') return { accepted: false, reason: 'Transient error' };
        return { accepted: true, rejectedByzantineWorkers: ['w-flagged-later'] };
      },
    });
    const { jobHash } = coord.registerJob(makeSignedManifest({ slotCount: 3 }));

    // Byzantine worker holds 2 leases; failing 1 chokes immediately and frees BOTH slots
    const b0 = coord.claimSlot({ jobHash, workerAnonId: 'w-byz', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'b0' })!;
    coord.claimSlot({ jobHash, workerAnonId: 'w-byz', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'b1' });
    const badRes = await coord.submitArtifact({
      leaseId: b0.leaseId, workerAnonId: 'w-byz', artifactBytes: new Uint8Array([1, 2, 3]),
    });
    assert.equal(badRes.accepted, false);
    assert.equal(coord.isWorkerChoked('w-byz'), true);
    assert.equal(coord.getJobProgress(jobHash).open, 3);
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-byz', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'b2' }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'WorkerChoked',
    );

    // Flaky worker choked after maxWorkerFailures = 2 strikes
    for (let i = 0; i < 2; i++) {
      const fl = coord.claimSlot({ jobHash, workerAnonId: 'w-flaky', backend: 'cuda', freeMemMib: 16384, claimRequestId: `f-${i}` })!;
      await coord.submitArtifact({ leaseId: fl.leaseId, workerAnonId: 'w-flaky', artifactBytes: new Uint8Array([9]) });
    }
    assert.equal(coord.isWorkerChoked('w-flaky'), true);

    // Honest worker triggers rejectedByzantineWorkers choke and earns positive rep
    const h0 = coord.claimSlot({ jobHash, workerAnonId: 'w-honest', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'h0' })!;
    const ok = await coord.submitArtifact({ leaseId: h0.leaseId, workerAnonId: 'w-honest', artifactBytes: new Uint8Array([7]) });
    assert.equal(ok.accepted, true);
    assert.equal(coord.isWorkerChoked('w-flagged-later'), true);
    assert.equal(coord.getWorkerReputation('w-honest').acceptedCount, 1);

    const prog = coord.getJobProgress(jobHash);
    assert.equal(prog.chokedWorkersCount, 3);
    assert.doesNotMatch(JSON.stringify(prog), /\bip\b|address|secret|payoutAddress|workerPayout|0x/i);
  });

  it('gates claimSlot on stageState, enforces per-round worker uniqueness in disagg_train, and cancels/reclaims verifying leases', async () => {
    let clock = NOW_MS;
    const coord = new ForgeCoordinator({
      now: () => clock,
      defaultLeaseMs: 10_000,
      verifyGraceMs: 5_000,
      maxConcurrentLeasesPerWorker: 4,
      allowSchedulingOnlyMode: true,
    });
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-hardened',
      workloadKind: 'disagg_train',
      slotCount: 3,
      maxLeaseMs: 20_000,
      slotSpec: {
        kind: 'disagg_train', totalParams: 64, innerSteps: 2, targetQuorum: 2, overcommitExtra: 1,
        outerLr: 0.5, outerMomentum: 0.5, maxRounds: 2, byzantineMode: 'trimmed_mean', maxByzantineFraction: 0.25,
      },
    });
    const { jobHash } = coord.registerJob(trainManifest);

    // Stage state validation & claim gating
    assert.throws(
      () => coord.setStageState('INVALID_STAGE' as unknown as ForgeStageState),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest',
    );
    coord.setStageState(STAGE_DRAINING);
    assert.equal(
      coord.claimSlot({ jobHash, workerAnonId: 'w-drain', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'dr-1' }),
      null,
    );
    coord.setStageState(STAGE_PAUSED);
    assert.equal(
      coord.claimSlot({ jobHash, workerAnonId: 'w-pause', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'pa-1' }),
      null,
    );
    coord.setStageState(STAGE_ACTIVE);

    // Same worker CANNOT claim a second slot in the same disagg_train round
    const lA = coord.claimSlot({ jobHash, workerAnonId: 'w-same', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 's-1' })!;
    assert.ok(lA);
    assert.equal(
      coord.claimSlot({ jobHash, workerAnonId: 'w-same', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 's-2' }),
      null,
    );
    // Released Eco worker CAN re-enter the same round
    assert.equal(coord.releaseLease(lA.leaseId, 'w-same'), true);
    const lA2 = coord.claimSlot({ jobHash, workerAnonId: 'w-same', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 's-3' })!;
    assert.ok(lA2);
    // After submitting 1 accepted slot, w-same STILL cannot claim a 2nd slot in round 0
    await coord.submitArtifact({
      leaseId: lA2.leaseId, workerAnonId: 'w-same',
      artifactBytes: makeArtifactBytes(jobHash, lA2.slotIndex, 0, 'w-same', 'disagg_train'),
    });
    assert.equal(
      coord.claimSlot({ jobHash, workerAnonId: 'w-same', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 's-4' }),
      null,
    );

    // Concurrent verifying straggler is cancelled when quorum closes, and hung verifying lease is reclaimed
    let releaseStraggler!: () => void;
    const stragglerGate = new Promise<void>((r) => { releaseStraggler = r; });
    const raceCoord = new ForgeCoordinator({
      now: () => clock,
      defaultLeaseMs: 10_000,
      verifyGraceMs: 5_000,
      maxConcurrentLeasesPerWorker: 1,
      onEvaluateSubmission: async (ctx) => {
        if (ctx.lease.workerAnonId === 'w-slow') {
          await stragglerGate;
          return { accepted: true };
        }
        return { accepted: true };
      },
    });
    const { jobHash: rHash } = raceCoord.registerJob(trainManifest);
    const r0 = raceCoord.claimSlot({ jobHash: rHash, workerAnonId: 'w-fast-0', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rf-0' })!;
    const r1 = raceCoord.claimSlot({ jobHash: rHash, workerAnonId: 'w-fast-1', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rf-1' })!;
    const rSlow = raceCoord.claimSlot({ jobHash: rHash, workerAnonId: 'w-slow', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rf-slow' })!;

    const slowPromise = raceCoord.submitArtifact({ leaseId: rSlow.leaseId, workerAnonId: 'w-slow', artifactBytes: new Uint8Array([1]) });
    await raceCoord.submitArtifact({ leaseId: r0.leaseId, workerAnonId: 'w-fast-0', artifactBytes: new Uint8Array([1]) });
    const closeOut = await raceCoord.submitArtifact({ leaseId: r1.leaseId, workerAnonId: 'w-fast-1', artifactBytes: new Uint8Array([1]) });
    assert.equal(closeOut.roundClosed, true);
    releaseStraggler();
    const slowOut = await slowPromise;
    assert.equal(slowOut.accepted, false);
    assert.match(slowOut.reason ?? '', /cancelled/i);
    // Straggler's active lease was detached so it can claim in round 1 immediately
    assert.ok(raceCoord.claimSlot({ jobHash: rHash, workerAnonId: 'w-slow', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rf-r1' }));

    // Hung verifying lease past maxDeadlineMs + verifyGraceMs is reclaimed cleanly
    let releaseHung!: () => void;
    const hungGate = new Promise<void>((r) => { releaseHung = r; });
    const hungCoord = new ForgeCoordinator({
      now: () => clock,
      verifyGraceMs: 5_000,
      onEvaluateSubmission: async () => { await hungGate; return { accepted: true }; },
    });
    const { jobHash: hHash } = hungCoord.registerJob(makeSignedManifest({ jobId: 'hung-job', slotCount: 1, maxLeaseMs: 10_000 }));
    const hLease = hungCoord.claimSlot({ jobHash: hHash, workerAnonId: 'w-hung', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'h-1' })!;
    const hungSub = hungCoord.submitArtifact({ leaseId: hLease.leaseId, workerAnonId: 'w-hung', artifactBytes: new Uint8Array([1]) });
    assert.equal(hungCoord.reclaimExpiredLeases(clock + 14_999), 0);
    assert.equal(hungCoord.reclaimExpiredLeases(clock + 15_000), 1);
    assert.equal(hungCoord.getJobProgress(hHash, clock + 15_000).open, 1);
    releaseHung();
    assert.equal((await hungSub).accepted, false);

    // Invalid nowMs rejected across coordinator methods + eager SybilGuard validation + destroy()
    for (const badNow of [-1, Number.NaN, Number.POSITIVE_INFINITY, 1.5]) {
      assert.throws(() => coord.reclaimExpiredLeases(badNow), (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest');
      assert.throws(() => coord.getJobProgress(jobHash, badNow), (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest');
      assert.throws(() => coord.registerJob(makeSignedManifest({ jobId: 'bad-ts' }), badNow), (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest');
      assert.throws(
        () => coord.claimSlot({ jobHash, workerAnonId: 'w-t', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 't-1', nowMs: badNow }),
        (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest',
      );
    }

    assert.throws(() => new ForgeCoordinator({ powSecret: new Uint8Array(8) }), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    assert.throws(() => new ForgeCoordinator({ powDifficultyBits: 0 }), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    assert.throws(() => new ForgeCoordinator({ powTtlMs: 0 }), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');

    const powCoord = new ForgeCoordinator({ now: () => NOW_MS, powSecret: randomBytes(32), powDifficultyBits: 4 });
    assert.equal(powCoord.hasPowEnabled, true);
    powCoord.destroy();
    assert.equal(powCoord.hasPowEnabled, false);
    assert.throws(() => powCoord.issuePowChallenge(NOW_MS), (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'PowNotEnabled');

    // listManifests() filters completed/expired jobs by default while includeInactive=true returns all
    const listCoord = new ForgeCoordinator({ now: () => clock });
    const singleJob = makeSignedManifest({ jobId: 'single-list', slotCount: 1 });
    const { jobHash: sHash } = listCoord.registerJob(singleJob);
    assert.equal(listCoord.listManifests().length, 1);
    const sLease = listCoord.claimSlot({ jobHash: sHash, workerAnonId: 'w-s', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'sl-1' })!;
    await listCoord.submitArtifact({
      leaseId: sLease.leaseId, workerAnonId: 'w-s',
      artifactBytes: makeArtifactBytes(sHash, 0, 0, 'w-s', 'quant_slice'),
    });
    assert.equal(listCoord.listManifests().length, 0);
    assert.equal(listCoord.listManifests(true).length, 1);
  });

  it('prevents async verification TOCTOU commit after lease expiry and never penalizes innocent submitters on roundAborted', async () => {
    // 1. P1-5: Async verification TOCTOU race — Worker A awaiting disaggTrainLossProbe while its lease expires
    //    MUST NOT mutate StreamingDiLoCoAggregator weights/roundIndex or fire onSlotAttested/onRoundCompleted!
    let clock = NOW_MS;
    const verifierKp = generateWitnessKeyPair();
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-toctou-race',
      workloadKind: 'disagg_train',
      slotCount: 1,
      maxLeaseMs: 10_000,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 1,
        overcommitExtra: 0,
        outerLr: 0.25,
        outerMomentum: 0.5,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.1,
        maxGradL2Norm: 100,
        requireHeldoutChallenge: true,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const initialWeights = new Float32Array([2, -2, 2, -2, 2, -2, 2, -2]);
    const agg = new StreamingDiLoCoAggregator({ manifest: trainManifest, initialWeights });
    const ver = new ForgeVerifier({
      manifest: trainManifest,
      verifierSigner: verifierKp,
      escrowJobIdBytes32: `0x${'11'.repeat(32)}`,
    });

    let pauseProbe = true;
    let releaseWorkerA!: () => void;
    const workerAGate = new Promise<void>((r) => { releaseWorkerA = r; });
    const attestedWorkers: string[] = [];
    let completedRoundsFired = 0;

    const evaluator = createForgeSubmissionEvaluator([{
      manifest: trainManifest,
      verifier: ver,
      aggregator: agg,
      disaggProbeStepSize: 0.2,
      disaggMaxAllowedLossDelta: 0,
      disaggTrainLossProbe: async (w) => {
        if (pauseProbe) await workerAGate;
        return 0.5 * w.reduce((acc, v) => acc + v * v, 0);
      },
      onSlotAttested: (_att, meta) => { attestedWorkers.push(meta.workerAnonId); },
      onRoundCompleted: () => { completedRoundsFired++; },
    }]);

    const coord = new ForgeCoordinator({
      now: () => clock,
      defaultLeaseMs: 5_000,
      verifyGraceMs: 5_000,
      onEvaluateSubmission: evaluator.evaluate,
    });
    const { jobHash } = coord.registerJob(trainManifest, Math.floor(clock / 1000));

    const makeSignedGradArtifact = (kp: ReturnType<typeof generateWitnessKeyPair>, slotIndex: number, nonceHex: string, tsMs: number): Uint8Array => {
      const gf = encodePseudoGradient({
        values: initialWeights,
        mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
        stepIndex: 0,
        innerSteps: 2,
      });
      const modelSeg = normalizeModelWitnessSegment(trainManifest.modelId);
      return signAndPackForgeArtifact({
        jobHash,
        slotIndex,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes),
        workerPayoutAddress: PAYOUT,
        backend: 'mlx_tf',
        nonceHex,
        timestampMs: tsMs,
        witnessPath: `${modelSeg}/mlx_tf/tp1/int8_blk64/text`,
        witnessDigestHex: 'c'.repeat(64),
        witnessSigningPubKeyHex: kp.publicKeyHex,
        witnessInstanceHex: 'e'.repeat(32),
        witnessEpoch: 1,
        promptTokens: 16,
        completionTokens: 8,
        topkLogitSha256: 'f'.repeat(64),
        tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [gf.byteLength], data: gf }],
      }, kp);
    };

    const kpA = generateWitnessKeyPair();
    const idA = deriveWorkerAnonId(kpA.publicKeyBytes);
    const leaseA = coord.claimSlot({ jobHash, workerAnonId: idA, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'race-a' })!;
    const artA = makeSignedGradArtifact(kpA, leaseA.slotIndex, 'a000000000000001a000000000000001', clock);

    // Start Worker A's async verification (pauses inside disaggTrainLossProbe)
    const subA = coord.submitArtifact({ leaseId: leaseA.leaseId, workerAnonId: idA, artifactBytes: artA, nowMs: clock });
    await new Promise((r) => setTimeout(r, 15));

    // Expire Worker A's verifying lease while disaggTrainLossProbe is in flight!
    clock += 15_000;
    assert.equal(coord.reclaimExpiredLeases(clock), 1);

    // Release Worker A's probe: runtime MUST see !isLeaseActiveForCommit() and abort BEFORE mutating aggregator!
    releaseWorkerA();
    const outA = await subA;
    assert.equal(outA.accepted, false);
    assert.equal(agg.roundIndex, 0, 'Aggregator roundIndex MUST NOT advance from expired verifying lease');
    assert.deepEqual(Array.from(agg.getWeightsSnapshot()), Array.from(initialWeights), 'Weights MUST NOT mutate');
    assert.deepEqual(attestedWorkers, [], 'onSlotAttested MUST NOT fire for expired lease');
    assert.equal(completedRoundsFired, 0, 'onRoundCompleted MUST NOT fire for expired lease');
    assert.equal(evaluator.getAcceptedAttestations(jobHash).length, 0);

    // Honest Worker B claims the reopened slot and completes the job cleanly!
    pauseProbe = false;
    const kpB = generateWitnessKeyPair();
    const idB = deriveWorkerAnonId(kpB.publicKeyBytes);
    const leaseB = coord.claimSlot({ jobHash, workerAnonId: idB, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'race-b' })!;
    const artB = makeSignedGradArtifact(kpB, leaseB.slotIndex, 'b000000000000002b000000000000002', clock);
    const outB = await coord.submitArtifact({ leaseId: leaseB.leaseId, workerAnonId: idB, artifactBytes: artB, nowMs: clock });
    assert.equal(outB.accepted, true);
    assert.equal(agg.roundIndex, 1);
    assert.equal(coord.getJobProgress(jobHash, clock).jobCompleted, true);
    assert.deepEqual(attestedWorkers, [idB]);
    assert.equal(completedRoundsFired, 1);

    // 2. P2-6: Innocent submitter triggering roundAborted (byzantine !== true) MUST NOT be penalized or choked!
    const abortCoord = new ForgeCoordinator({
      now: () => NOW_MS,
      maxWorkerFailures: 1, // Strict 1-strike policy: any penalty would choke immediately!
      onEvaluateSubmission: async (ctx) => {
        if (ctx.lease.workerAnonId === 'w-innocent') {
          return {
            accepted: false,
            roundAborted: true,
            rejectedByzantineWorkers: ['w-byz-1', 'w-byz-2'],
            reason: 'Round aborted: insufficient honest quorum',
          };
        }
        return { accepted: true };
      },
    });
    const abortManifest = makeSignedManifest({
      jobId: 'diloco-abort-innocent',
      workloadKind: 'disagg_train',
      slotCount: 3,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 16,
        innerSteps: 2,
        targetQuorum: 3,
        overcommitExtra: 0,
        outerLr: 0.2,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });
    const { jobHash: abortHash } = abortCoord.registerJob(abortManifest, NOW_UNIX);
    const lInn = abortCoord.claimSlot({ jobHash: abortHash, workerAnonId: 'w-innocent', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'inn-1' })!;
    const abortOut = await abortCoord.submitArtifact({
      leaseId: lInn.leaseId, workerAnonId: 'w-innocent', artifactBytes: new Uint8Array([1, 2, 3]), nowMs: NOW_MS,
    });
    assert.equal(abortOut.accepted, false);
    assert.equal(abortOut.roundAborted, true);
    assert.equal(abortCoord.isWorkerChoked('w-byz-1'), true);
    assert.equal(abortCoord.isWorkerChoked('w-byz-2'), true);
    const innRep = abortCoord.getWorkerReputation('w-innocent');
    assert.equal(innRep.rejectedCount, 0);
    assert.equal(innRep.consecutiveFailures, 0);
    assert.equal(innRep.choked, false);
    // Innocent worker can immediately re-claim in the reopened round
    assert.ok(abortCoord.claimSlot({ jobHash: abortHash, workerAnonId: 'w-innocent', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'inn-2' }));
  });

  it('commits round state atomically before postCommitNotify, stores/evicts/zeroizes checkpoints, tracks receipts/payoutReady, and omits nextRound on final round', async () => {
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-atomic-ckpt',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 4,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });

    const w0 = new Float32Array([1, 2, 3, 4]);
    const w1 = new Float32Array([1.5, 2.5, 3.5, 4.5]);
    const w2 = new Float32Array([2, 3, 4, 5]);
    const sha0 = computeCheckpointSha256(0, w0);
    const sha1 = computeCheckpointSha256(1, w1);
    const sha2 = computeCheckpointSha256(2, w2);

    const pendingLeases = new Map<number, Array<{ leaseId: string; workerAnonId: string; slotIndex: number }>>();
    const observerSnapshots: Array<{ currentRound: number; completedRounds: number; jobCompleted: boolean; ckptSha?: string }> = [];
    const publishedBuffers: Float32Array[] = [];

    let coord!: ForgeCoordinator;
    coord = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: (ctx) => {
        const list = pendingLeases.get(ctx.lease.roundIndex) ?? [];
        list.push({ leaseId: ctx.lease.leaseId, workerAnonId: ctx.lease.workerAnonId, slotIndex: ctx.lease.slotIndex });
        pendingLeases.set(ctx.lease.roundIndex, list);
        if (list.length < 2) {
          return { accepted: true, roundClosed: false, payoutReady: false };
        }
        const nextIdx = ctx.lease.roundIndex + 1;
        const pubWeights = new Float32Array(nextIdx === 1 ? w1 : w2);
        publishedBuffers.push(pubWeights);
        const pubSha = nextIdx === 1 ? sha1 : sha2;
        return {
          accepted: true,
          roundClosed: true,
          // Deliberately pass stale nextRound: 2 even on final round to assert coordinator omits it!
          nextRound: nextIdx,
          payoutReady: true,
          attestation: { amountUsdc: 1_000_000n, worker: ctx.lease.workerAnonId },
          roundReceipts: list.map((p) => ({
            leaseId: p.leaseId,
            workerAnonId: p.workerAnonId,
            slotIndex: p.slotIndex,
            roundIndex: ctx.lease.roundIndex,
            accepted: true,
            payoutReady: true,
            attestation: { amountUsdc: 1_000_000n, worker: p.workerAnonId },
          })),
          publishedCheckpoint: {
            jobHash: ctx.lease.jobHash,
            roundIndex: nextIdx,
            checkpointSha256: pubSha,
            totalParams: pubWeights.length,
            weights: pubWeights,
          },
          postCommitNotify: () => {
            const p = coord.getJobProgress(ctx.lease.jobHash);
            observerSnapshots.push({
              currentRound: p.currentRound,
              completedRounds: p.completedRounds,
              jobCompleted: p.jobCompleted,
              ckptSha: p.currentCheckpointSha256,
            });
            // Throw on round 0 to prove postCommitNotify errors are isolated from coordinator commit!
            if (ctx.lease.roundIndex === 0) throw new Error('observer boom');
          },
        };
      },
    });

    const { jobHash } = coord.registerJob(trainManifest, NOW_UNIX);

    // Mismatched checkpointSha256 is rejected; valid round-0 checkpoint populates lease & progress
    assert.throws(
      () => coord.setRoundCheckpoint(jobHash, 0, w0, 'f'.repeat(64)),
      (e: unknown) => e instanceof ForgeError && e.code === 'ChecksumMismatch',
    );
    const stored0 = coord.setRoundCheckpoint(jobHash, 0, w0);
    assert.equal(stored0.checkpointSha256, sha0);
    assert.equal(coord.getJobProgress(jobHash).currentCheckpointSha256, sha0);

    // Round 0: worker A submits mid-round -> pending receipt; worker B closes round -> nextRound: 1, checkpoint 1 stored
    const r0a = coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'r0-a' })!;
    assert.equal(r0a.checkpointSha256, sha0);
    const r0b = coord.claimSlot({ jobHash, workerAnonId: 'w-b', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'r0-b' })!;
    assert.equal(r0b.checkpointSha256, sha0);

    const out0a = await coord.submitArtifact({ leaseId: r0a.leaseId, workerAnonId: 'w-a', artifactBytes: new Uint8Array([1]) });
    assert.equal(out0a.accepted, true);
    assert.equal(out0a.roundClosed, false);
    assert.equal('nextRound' in out0a, false);
    assert.equal(coord.getLeaseReceipt(r0a.leaseId, 'w-a').status, 'pending');
    assert.throws(
      () => coord.getLeaseReceipt(r0a.leaseId, 'w-b'),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );

    const out0b = await coord.submitArtifact({ leaseId: r0b.leaseId, workerAnonId: 'w-b', artifactBytes: new Uint8Array([2]) });
    assert.equal(out0b.accepted, true);
    assert.equal(out0b.roundClosed, true);
    assert.equal(out0b.nextRound, 1);
    assert.equal('roundReceipts' in out0b, false);
    assert.equal('publishedCheckpoint' in out0b, false);
    assert.equal('postCommitNotify' in out0b, false);
    assert.equal(publishedBuffers[0]!.every((v) => v === 0), true, 'publishedCheckpoint.weights must be zeroized in finally');

    // postCommitNotify ran AFTER commit (saw currentRound === 1 and checkpoint 1!) despite throwing
    assert.equal(observerSnapshots.length, 1);
    assert.deepEqual(observerSnapshots[0], { currentRound: 1, completedRounds: 1, jobCompleted: false, ckptSha: sha1 });
    assert.equal(coord.getLeaseReceipt(r0a.leaseId, 'w-a').status, 'attested');
    assert.equal(coord.getLeaseReceipt(r0a.leaseId, 'w-a').payoutReady, true);
    assert.equal(coord.getRoundCheckpoint(jobHash, 1).checkpointSha256, sha1);

    // Round 1 (FINAL round): nextRound MUST be completely omitted (!('nextRound' in outcome)), jobCompleted & payoutReady true!
    const r1a = coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'r1-a' })!;
    const r1b = coord.claimSlot({ jobHash, workerAnonId: 'w-b', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'r1-b' })!;
    assert.equal(r1a.checkpointSha256, sha1);
    await coord.submitArtifact({ leaseId: r1a.leaseId, workerAnonId: 'w-a', artifactBytes: new Uint8Array([3]) });
    const out1b = await coord.submitArtifact({ leaseId: r1b.leaseId, workerAnonId: 'w-b', artifactBytes: new Uint8Array([4]) });
    assert.equal(out1b.accepted, true);
    assert.equal(out1b.roundClosed, true);
    assert.equal('nextRound' in out1b, false, 'Final round MUST omit nextRound');
    assert.equal(publishedBuffers[1]!.every((v) => v === 0), true, 'Final round publishedCheckpoint.weights must be zeroized');

    const finalProg = coord.getJobProgress(jobHash);
    assert.equal(finalProg.jobCompleted, true);
    assert.equal(finalProg.completedRounds, 2);
    assert.equal(finalProg.payoutReadySlots, 4);
    assert.equal(finalProg.payoutReady, true);
    assert.equal(observerSnapshots[1]!.jobCompleted, true);
    // Final round does NOT store round-2 checkpoint
    assert.throws(
      () => coord.getRoundCheckpoint(jobHash, 2),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'CheckpointNotFound',
    );

    // P3 validation on setRoundCheckpoint: completed job rejected with JobCompleted
    const w3 = new Float32Array([9, 8, 7, 6]);
    assert.throws(
      () => coord.setRoundCheckpoint(jobHash, 0, w3),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'JobCompleted',
    );

    // Bounded checkpoint retention (max 2 rounds) + eviction & destroy zeroization + P3 bounds validation on active maxRounds=4 job
    const multiRoundManifest = makeSignedManifest({
      jobId: 'diloco-ckpt-retention-4r',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 4,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 4,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });
    const { jobHash: retHash } = coord.registerJob(multiRoundManifest, NOW_UNIX);
    // roundIndex >= maxRounds rejected with InvalidRequest
    assert.throws(
      () => coord.setRoundCheckpoint(retHash, 4, w3),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest',
    );
    // Mismatched disagg_train totalParams rejected with InvalidRequest
    assert.throws(
      () => coord.setRoundCheckpoint(retHash, 0, new Float32Array([1, 2, 3])),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest',
    );
    // Non-disagg_train job still enforces FORGE_MAX_CHECKPOINT_PARAMS ceiling
    const quantJob = coord.registerJob(makeSignedManifest({ jobId: 'quant-ckpt-cap', slotCount: 1 }), NOW_UNIX);
    assert.throws(
      () => coord.setRoundCheckpoint(quantJob.jobHash, 0, new Float32Array(FORGE_MAX_CHECKPOINT_PARAMS + 1)),
      (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
    );

    coord.setRoundCheckpoint(retHash, 0, w0);
    coord.setRoundCheckpoint(retHash, 1, w1);
    coord.setRoundCheckpoint(retHash, 3, w3);
    assert.throws(
      () => coord.getRoundCheckpoint(retHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'CheckpointNotFound',
    );
    assert.equal(coord.getRoundCheckpoint(retHash, 1).checkpointSha256, sha1);
    assert.equal(coord.getRoundCheckpoint(retHash, 3).checkpointSha256, computeCheckpointSha256(3, w3));
    coord.destroy();
    assert.throws(
      () => coord.getRoundCheckpoint(retHash, 3),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'CheckpointNotFound',
    );
  });

  it('integrates real createForgeSubmissionEvaluator + StreamingDiLoCoAggregator + ForgeCoordinator across 2 rounds with automatic checkpoint publication and post-commit hooks', async () => {
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-real-runtime-2r',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.25,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.05,
        maxGradL2Norm: 100,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const initWeights = new Float32Array([1, -1, 1, -1, 1, -1, 1, -1]);
    const agg = new StreamingDiLoCoAggregator({ manifest: trainManifest, initialWeights: initWeights });
    const ver = new ForgeVerifier({
      manifest: trainManifest,
      verifierSigner: generateWitnessKeyPair(),
      escrowJobIdBytes32: `0x${'33'.repeat(32)}`,
    });

    const roundCompletedSeenProgress: Array<{ roundIndex: number; coordCurrentRound: number; coordCompleted: boolean; hasRound1Ckpt: boolean }> = [];
    let coord!: ForgeCoordinator;
    const evaluator = createForgeSubmissionEvaluator([{
      manifest: trainManifest,
      verifier: ver,
      aggregator: agg,
      onRoundCompleted: (round) => {
        const prog = coord.getJobProgress(agg.manifestHash);
        let hasRound1Ckpt = false;
        try {
          coord.getRoundCheckpoint(agg.manifestHash, 1);
          hasRound1Ckpt = true;
        } catch {
          hasRound1Ckpt = false;
        }
        roundCompletedSeenProgress.push({
          roundIndex: round.roundIndex,
          coordCurrentRound: prog.currentRound,
          coordCompleted: prog.jobCompleted,
          hasRound1Ckpt,
        });
      },
    }]);

    coord = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: evaluator.evaluate,
    });
    const { jobHash } = coord.registerJob(trainManifest, NOW_UNIX);
    const initCkpt = evaluator.getInitialRoundCheckpoint(jobHash)!;
    assert.ok(initCkpt);
    coord.setRoundCheckpoint(jobHash, initCkpt.roundIndex, initCkpt.weights, initCkpt.checkpointSha256);

    const makeGradArt = (kp: ReturnType<typeof generateWitnessKeyPair>, slotIndex: number, roundIndex: number, nonceHex: string): Uint8Array => {
      const gf = encodePseudoGradient({
        values: new Float32Array([0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]),
        mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
        stepIndex: roundIndex,
        innerSteps: 2,
      });
      const modelSeg = normalizeModelWitnessSegment(trainManifest.modelId);
      return signAndPackForgeArtifact({
        jobHash,
        slotIndex,
        roundIndex,
        workloadKind: 'disagg_train',
        workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes),
        workerPayoutAddress: PAYOUT,
        backend: 'mlx_tf',
        nonceHex,
        timestampMs: NOW_MS,
        witnessPath: `${modelSeg}/mlx_tf/tp1/int8_blk64/text`,
        witnessDigestHex: 'c'.repeat(64),
        witnessSigningPubKeyHex: kp.publicKeyHex,
        witnessInstanceHex: 'e'.repeat(32),
        witnessEpoch: 1,
        promptTokens: 16,
        completionTokens: 8,
        topkLogitSha256: 'f'.repeat(64),
        tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [gf.byteLength], data: gf }],
      }, kp);
    };

    const kp0 = generateWitnessKeyPair();
    const kp1 = generateWitnessKeyPair();
    const id0 = deriveWorkerAnonId(kp0.publicKeyBytes);
    const id1 = deriveWorkerAnonId(kp1.publicKeyBytes);

    // Round 0
    const l00 = coord.claimSlot({ jobHash, workerAnonId: id0, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rt-00' })!;
    const l01 = coord.claimSlot({ jobHash, workerAnonId: id1, backend: 'cuda', freeMemMib: 16384, claimRequestId: 'rt-01' })!;
    assert.equal(l00.checkpointSha256, initCkpt.checkpointSha256);

    const s00 = await coord.submitArtifact({ leaseId: l00.leaseId, workerAnonId: id0, artifactBytes: makeGradArt(kp0, l00.slotIndex, 0, '10'.repeat(16)), nowMs: NOW_MS });
    assert.equal(s00.accepted, true);
    assert.equal(s00.roundClosed, false);
    assert.equal(coord.getLeaseReceipt(l00.leaseId, id0).status, 'pending');

    const s01 = await coord.submitArtifact({ leaseId: l01.leaseId, workerAnonId: id1, artifactBytes: makeGradArt(kp1, l01.slotIndex, 0, '11'.repeat(16)), nowMs: NOW_MS });
    assert.equal(s01.accepted, true);
    assert.equal(s01.roundClosed, true);
    assert.equal(s01.nextRound, 1);
    assert.equal(coord.getLeaseReceipt(l00.leaseId, id0).status, 'attested');
    assert.equal(coord.getRoundCheckpoint(jobHash, 1).checkpointSha256, agg.checkpointSha256);
    assert.deepEqual(roundCompletedSeenProgress[0], { roundIndex: 0, coordCurrentRound: 1, coordCompleted: false, hasRound1Ckpt: true });

    // Round 1 (final round)
    const l10 = coord.claimSlot({ jobHash, workerAnonId: id0, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rt-10' })!;
    const l11 = coord.claimSlot({ jobHash, workerAnonId: id1, backend: 'cuda', freeMemMib: 16384, claimRequestId: 'rt-11' })!;
    assert.equal(l10.checkpointSha256, agg.checkpointSha256);

    await coord.submitArtifact({ leaseId: l10.leaseId, workerAnonId: id0, artifactBytes: makeGradArt(kp0, l10.slotIndex, 1, '20'.repeat(16)), nowMs: NOW_MS });
    const s11 = await coord.submitArtifact({ leaseId: l11.leaseId, workerAnonId: id1, artifactBytes: makeGradArt(kp1, l11.slotIndex, 1, '21'.repeat(16)), nowMs: NOW_MS });
    assert.equal(s11.accepted, true);
    assert.equal(s11.roundClosed, true);
    assert.equal('nextRound' in s11, false);
    assert.equal(coord.getJobProgress(jobHash).jobCompleted, true);
    assert.equal(roundCompletedSeenProgress[1]?.coordCompleted, true);
  });

  it('enforces lease-authenticated checkpoint downloads, cached TFCP frame parity, and deep-cloned attestation arrays in lease receipts', async () => {
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-ckpt-lease-auth',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 4,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });
    const otherManifest = makeSignedManifest({ jobId: 'other-job-ckpt', slotCount: 1 });

    const originalAttestation = {
      amountUsdc: 1_000_000n,
      evmSignatures: ['0x' + 'aa'.repeat(65)],
      evmSigners: ['0x' + '11'.repeat(20)],
      verifierAttestations: [{ verifierPubKeyHex: '22'.repeat(32), verifierSigHex: '33'.repeat(64) }],
    };

    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      maxWorkerFailures: 1,
      onEvaluateSubmission: (ctx) => {
        if (ctx.lease.workerAnonId === 'w-choke-me') {
          return { accepted: false, byzantine: true, reason: 'bad' };
        }
        return { accepted: true, payoutReady: true, attestation: originalAttestation };
      },
    });
    const { jobHash } = coord.registerJob(trainManifest, NOW_UNIX);
    const { jobHash: otherJobHash } = coord.registerJob(otherManifest, NOW_UNIX);
    const w0 = new Float32Array([1.25, -2.5, 3.75, 0.5]);
    const w1 = new Float32Array([0.5, -1.5, 2.5, 1.5]);
    const sha0 = computeCheckpointSha256(0, w0);
    coord.setRoundCheckpoint(jobHash, 0, w0, sha0);
    coord.setRoundCheckpoint(jobHash, 1, w1);

    const leaseA = coord.claimSlot({ jobHash, workerAnonId: 'w-a', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'ca-1' })!;
    const leaseChoke = coord.claimSlot({ jobHash, workerAnonId: 'w-choke-me', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'cc-1' })!;

    // Owner with active round-0 lease succeeds and cached TFCP frame decodes identically
    const ckptA = coord.getRoundCheckpointForLease(leaseA.leaseId, 'w-a', jobHash, 0);
    assert.equal(ckptA.checkpointSha256, sha0);
    assert.deepEqual(Array.from(ckptA.weights), Array.from(w0));
    const frameA = coord.getRoundCheckpointFrameForLease(leaseA.leaseId, 'w-a', jobHash);
    const decodedFrame = decodeRoundCheckpointFrame(jobHash, frameA);
    assert.equal(decodedFrame.checkpointSha256, sha0);
    assert.deepEqual(Array.from(decodedFrame.weights), Array.from(w0));

    // Mutating returned frame or weights does not corrupt cached checkpoint
    frameA.fill(0);
    ckptA.weights.fill(999);
    const freshFrame = coord.getRoundCheckpointFrameForLease(leaseA.leaseId, 'w-a', jobHash, 0);
    assert.deepEqual(Array.from(decodeRoundCheckpointFrame(jobHash, freshFrame).weights), Array.from(w0));

    // Invalid params -> InvalidRequest; wrong worker/job/round/unknown lease -> UnauthorizedWorker
    assert.throws(
      () => coord.getRoundCheckpointForLease('not-hex', 'w-a', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidRequest',
    );
    assert.throws(
      () => coord.getRoundCheckpointForLease('f'.repeat(32), 'w-a', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );
    assert.throws(
      () => coord.getRoundCheckpointForLease(leaseA.leaseId, 'w-other', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );
    assert.throws(
      () => coord.getRoundCheckpointForLease(leaseA.leaseId, 'w-a', otherJobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );
    assert.throws(
      () => coord.getRoundCheckpointForLease(leaseA.leaseId, 'w-a', jobHash, 1),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );

    // Released lease -> LeaseClosed
    assert.equal(coord.releaseLease(leaseA.leaseId, 'w-a'), true);
    assert.throws(
      () => coord.getRoundCheckpointForLease(leaseA.leaseId, 'w-a', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseClosed',
    );

    // Choked worker -> WorkerChoked
    await coord.submitArtifact({ leaseId: leaseChoke.leaseId, workerAnonId: 'w-choke-me', artifactBytes: new Uint8Array([1]) });
    assert.equal(coord.isWorkerChoked('w-choke-me'), true);
    assert.throws(
      () => coord.getRoundCheckpointForLease(leaseChoke.leaseId, 'w-choke-me', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'WorkerChoked',
    );

    // P2-5: cloneLeaseReceipt deep-clones evmSignatures, evmSigners, and verifierAttestations
    const otherLease = coord.claimSlot({ jobHash: otherJobHash, workerAnonId: 'w-rec', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'rec-1' })!;
    await coord.submitArtifact({ leaseId: otherLease.leaseId, workerAnonId: 'w-rec', artifactBytes: new Uint8Array([1]) });
    const rec1 = coord.getLeaseReceipt(otherLease.leaseId, 'w-rec');
    const att1 = rec1.attestation as {
      evmSignatures: string[];
      evmSigners: string[];
      verifierAttestations: Array<{ verifierPubKeyHex: string; verifierSigHex: string }>;
    };
    att1.evmSignatures.push('0xbad');
    att1.evmSigners[0] = '0x0000000000000000000000000000000000000000';
    att1.verifierAttestations[0]!.verifierSigHex = 'tampered';

    const rec2 = coord.getLeaseReceipt(otherLease.leaseId, 'w-rec');
    const att2 = rec2.attestation as typeof att1;
    assert.deepEqual(att2.evmSignatures, ['0x' + 'aa'.repeat(65)]);
    assert.deepEqual(att2.evmSigners, ['0x' + '11'.repeat(20)]);
    assert.deepEqual(att2.verifierAttestations, [{ verifierPubKeyHex: '22'.repeat(32), verifierSigHex: '33'.repeat(64) }]);
    coord.destroy();
  });

  it('eliminates async commit microtask races via deferCommit: Repro A (concurrent Byzantine abort + honest submitter) and Repro B (multi-lease worker choke)', async () => {
    // Repro A: Concurrent Byzantine roundAborted + honest submitter resolving in the SAME microtask tick
    // MUST NOT leak any phantom gradient into StreamingDiLoCoAggregator and MUST let honest worker re-enter Round 0!
    const verifierKp = generateWitnessKeyPair();
    const reproAManifest = makeSignedManifest({
      jobId: 'diloco-p1-5-repro-a',
      workloadKind: 'disagg_train',
      slotCount: 3,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 1,
        outerLr: 0.25,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.1,
        maxGradL2Norm: 100,
        requireHeldoutChallenge: true,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const initWeightsA = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1]);
    const aggA = new StreamingDiLoCoAggregator({ manifest: reproAManifest, initialWeights: initWeightsA });
    const verA = new ForgeVerifier({
      manifest: reproAManifest,
      verifierSigner: verifierKp,
      escrowJobIdBytes32: `0x${'44'.repeat(32)}`,
    });

    let gateActiveA = false;
    let enteredCountA = 0;
    let releaseBothA!: () => void;
    let bothEnteredResolveA!: () => void;
    const gateA = new Promise<void>((r) => { releaseBothA = r; });
    const bothEnteredA = new Promise<void>((r) => { bothEnteredResolveA = r; });

    const evalA = createForgeSubmissionEvaluator([{
      manifest: reproAManifest,
      verifier: verA,
      aggregator: aggA,
      disaggProbeStepSize: 0.1,
      disaggMaxAllowedLossDelta: 0.0,
      disaggTrainLossProbe: async (w) => {
        // Pause on the candidateWeights evaluation (the final await inside verifyArtifact) so both resolve in the same microtask tick.
        if (gateActiveA && w[0] !== initWeightsA[0]) {
          enteredCountA++;
          if (enteredCountA === 2) bothEnteredResolveA();
          await gateA;
        }
        return 1.0;
      },
    }]);

    const coordA = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: evalA.evaluate,
    });
    const { jobHash: hashA } = coordA.registerJob(reproAManifest, NOW_UNIX);

    const makeGradArtA = (kp: ReturnType<typeof generateWitnessKeyPair>, slotIndex: number, values: Float32Array, nonceHex: string): Uint8Array => {
      const gf = encodePseudoGradient({
        values,
        mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
        stepIndex: 0,
        innerSteps: 2,
      });
      const modelSeg = normalizeModelWitnessSegment(reproAManifest.modelId);
      return signAndPackForgeArtifact({
        jobHash: hashA,
        slotIndex,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes),
        workerPayoutAddress: PAYOUT,
        backend: 'mlx_tf',
        nonceHex,
        timestampMs: NOW_MS,
        witnessPath: `${modelSeg}/mlx_tf/tp1/int8_blk64/text`,
        witnessDigestHex: 'c'.repeat(64),
        witnessSigningPubKeyHex: kp.publicKeyHex,
        witnessInstanceHex: 'e'.repeat(32),
        witnessEpoch: 1,
        promptTokens: 16,
        completionTokens: 8,
        topkLogitSha256: 'f'.repeat(64),
        tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [gf.byteLength], data: gf }],
      }, kp);
    };

    const kpByz1 = generateWitnessKeyPair();
    const kpByz2 = generateWitnessKeyPair();
    const kpHonest = generateWitnessKeyPair();
    const idByz1 = deriveWorkerAnonId(kpByz1.publicKeyBytes);
    const idByz2 = deriveWorkerAnonId(kpByz2.publicKeyBytes);
    const idHonest = deriveWorkerAnonId(kpHonest.publicKeyBytes);

    const lByz1 = coordA.claimSlot({ jobHash: hashA, workerAnonId: idByz1, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'ra-1' })!;
    const lByz2 = coordA.claimSlot({ jobHash: hashA, workerAnonId: idByz2, backend: 'cuda', freeMemMib: 16384, claimRequestId: 'ra-2' })!;
    const lHonest = coordA.claimSlot({ jobHash: hashA, workerAnonId: idHonest, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'ra-3' })!;

    // Submit Byz1 (+1.0) first -> buffered (1/2)
    const outByz1 = await coordA.submitArtifact({
      leaseId: lByz1.leaseId,
      workerAnonId: idByz1,
      artifactBytes: makeGradArtA(kpByz1, lByz1.slotIndex, new Float32Array(8).fill(1.0), 'a1'.repeat(16)),
      nowMs: NOW_MS,
    });
    assert.equal(outByz1.accepted, true);
    assert.equal('commit' in outByz1, false);
    assert.equal(aggA.pendingSubmissions, 1);

    // Now submit Byz2 (-1.05, causing trimmed_mean roundAborted with Byz1+Byz2 rejected) and Honest concurrently in the SAME tick!
    gateActiveA = true;
    const subByz2 = coordA.submitArtifact({
      leaseId: lByz2.leaseId,
      workerAnonId: idByz2,
      artifactBytes: makeGradArtA(kpByz2, lByz2.slotIndex, new Float32Array(8).fill(-1.05), 'a2'.repeat(16)),
      nowMs: NOW_MS,
    });
    const subHonest = coordA.submitArtifact({
      leaseId: lHonest.leaseId,
      workerAnonId: idHonest,
      artifactBytes: makeGradArtA(kpHonest, lHonest.slotIndex, new Float32Array(8).fill(0.5), 'a3'.repeat(16)),
      nowMs: NOW_MS,
    });

    await bothEnteredA;
    releaseBothA();
    const [outByz2, outHonest] = await Promise.all([subByz2, subHonest]);

    assert.equal(outByz2.accepted, false);
    assert.equal(outByz2.roundAborted, true);
    assert.equal(coordA.isWorkerChoked(idByz1), true);
    assert.equal(coordA.isWorkerChoked(idByz2), true);
    assert.equal(outHonest.accepted, false);
    assert.equal(aggA.roundIndex, 0);
    assert.equal(aggA.pendingSubmissions, 0, 'Phantom gradient MUST NOT leak into reopened Round 0');
    assert.equal(coordA.isWorkerChoked(idHonest), false);

    // Honest worker cleanly re-enters reopened Round 0 and submits without duplicate-worker collision!
    gateActiveA = false;
    const lHonestRetry = coordA.claimSlot({ jobHash: hashA, workerAnonId: idHonest, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'ra-retry' })!;
    assert.ok(lHonestRetry);
    assert.equal(lHonestRetry.roundIndex, 0);
    const outHonestRetry = await coordA.submitArtifact({
      leaseId: lHonestRetry.leaseId,
      workerAnonId: idHonest,
      artifactBytes: makeGradArtA(kpHonest, lHonestRetry.slotIndex, new Float32Array(8).fill(0.5), 'a4'.repeat(16)),
      nowMs: NOW_MS,
    });
    assert.equal(outHonestRetry.accepted, true);
    assert.equal(aggA.pendingSubmissions, 1);

    coordA.destroy();
    evalA.destroy?.();
    aggA.destroy();

    // Repro B: Single-round multi-lease worker choking on slot 0 while slot 1 is concurrently verifying in the SAME tick
    // MUST NOT allow slot 1's attestation into evaluator.getAcceptedAttestations(jobHash)!
    const reproBManifest = makeSignedManifest({
      jobId: 'calib-p1-5-repro-b',
      workloadKind: 'calib_stats',
      slotCount: 2,
      slotSpec: { kind: 'calib_stats', shardCount: 2, hiddenDim: 4, sampleCount: 4 },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const verB = new ForgeVerifier({
      manifest: reproBManifest,
      verifierSigner: verifierKp,
      escrowJobIdBytes32: `0x${'55'.repeat(32)}`,
    });

    let enteredCountB = 0;
    let releaseBothB!: () => void;
    let bothEnteredResolveB!: () => void;
    const gateB = new Promise<void>((r) => { releaseBothB = r; });
    const bothEnteredB = new Promise<void>((r) => { bothEnteredResolveB = r; });

    const evalB = createForgeSubmissionEvaluator([{
      manifest: reproBManifest,
      verifier: verB,
      customHeldoutCheck: async (unpacked) => {
        enteredCountB++;
        if (enteredCountB === 2) bothEnteredResolveB();
        await gateB;
        // Slot 0 fails heldout check (byzantine -> chokes worker); slot 1 passes!
        return unpacked.header.slotIndex !== 0;
      },
    }]);

    const coordB = new ForgeCoordinator({
      now: () => NOW_MS,
      maxConcurrentLeasesPerWorker: 2,
      maxWorkerFailures: 1,
      onEvaluateSubmission: evalB.evaluate,
    });
    const { jobHash: hashB } = coordB.registerJob(reproBManifest, NOW_UNIX);

    const kpMulti = generateWitnessKeyPair();
    const idMulti = deriveWorkerAnonId(kpMulti.publicKeyBytes);
    const lSlot0 = coordB.claimSlot({ jobHash: hashB, workerAnonId: idMulti, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rb-0' })!;
    const lSlot1 = coordB.claimSlot({ jobHash: hashB, workerAnonId: idMulti, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'rb-1' })!;
    assert.equal(lSlot0.slotIndex, 0);
    assert.equal(lSlot1.slotIndex, 1);

    const makeCalibArt = (slotIndex: number, nonceHex: string): Uint8Array => {
      const cov = new Float32Array(16);
      for (let i = 0; i < 4; i++) cov[i * 4 + i] = 1.0;
      const modelSeg = normalizeModelWitnessSegment(reproBManifest.modelId);
      return signAndPackForgeArtifact({
        jobHash: hashB,
        slotIndex,
        roundIndex: 0,
        workloadKind: 'calib_stats',
        workerAnonId: idMulti,
        workerPayoutAddress: PAYOUT,
        backend: 'mlx_tf',
        nonceHex,
        timestampMs: NOW_MS,
        witnessPath: `${modelSeg}/mlx_tf/tp1/bf16/text`,
        witnessDigestHex: 'c'.repeat(64),
        witnessSigningPubKeyHex: kpMulti.publicKeyHex,
        witnessInstanceHex: 'e'.repeat(32),
        witnessEpoch: 1,
        promptTokens: 32,
        completionTokens: 0,
        topkLogitSha256: 'f'.repeat(64),
        tensors: [{ name: 'covariance', dtype: 'f32', shape: [4, 4], data: new Uint8Array(cov.buffer).slice() }],
      }, kpMulti);
    };

    const sub0 = coordB.submitArtifact({
      leaseId: lSlot0.leaseId,
      workerAnonId: idMulti,
      artifactBytes: makeCalibArt(0, 'b0'.repeat(16)),
      nowMs: NOW_MS,
    });
    const sub1 = coordB.submitArtifact({
      leaseId: lSlot1.leaseId,
      workerAnonId: idMulti,
      artifactBytes: makeCalibArt(1, 'b1'.repeat(16)),
      nowMs: NOW_MS,
    });

    await bothEnteredB;
    releaseBothB();
    const [out0, out1] = await Promise.all([sub0, sub1]);

    assert.equal(out0.accepted, false);
    assert.equal(out1.accepted, false);
    assert.equal(coordB.isWorkerChoked(idMulti), true);
    assert.equal(evalB.getAcceptedAttestations(hashB).length, 0, 'Choked worker slot 1 attestation MUST NEVER enter acceptedAttestations');
    assert.equal(coordB.getJobProgress(hashB).open, 2);

    coordB.destroy();
    evalB.destroy?.();
  });

  it('rejects expired un-reclaimed leases on getRoundCheckpointForLease and transitions them to expired', () => {
    let fakeNowMs = NOW_MS;
    const coord = new ForgeCoordinator({ now: () => fakeNowMs, defaultLeaseMs: 5_000, allowSchedulingOnlyMode: true });
    const manifest = makeSignedManifest({
      jobId: 'diloco-ckpt-expiry-guard',
      workloadKind: 'disagg_train',
      slotCount: 1,
      maxLeaseMs: 10_000,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 4,
        innerSteps: 2,
        targetQuorum: 1,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });
    const { jobHash } = coord.registerJob(manifest, NOW_UNIX);
    coord.setRoundCheckpoint(jobHash, 0, new Float32Array([1, 2, 3, 4]));

    const lease = coord.claimSlot({
      jobHash,
      workerAnonId: 'worker-exp-ckpt',
      backend: 'mlx_tf',
      freeMemMib: 16_384,
      claimRequestId: 'claim-exp-ckpt-1',
    });
    assert.ok(lease);

    // Valid before expiry.
    const ckpt = coord.getRoundCheckpointForLease(lease.leaseId, 'worker-exp-ckpt', jobHash, 0);
    assert.equal(ckpt.totalParams, 4);

    // Advance past expiresAtMs without calling reclaimExpiredLeases -> MUST reject with LeaseExpired and transition out.
    fakeNowMs += 3_600_000;
    assert.throws(
      () => coord.getRoundCheckpointForLease(lease.leaseId, 'worker-exp-ckpt', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseExpired',
    );
    assert.throws(
      () => coord.getRoundCheckpointFrameForLease(lease.leaseId, 'worker-exp-ckpt', jobHash, 0),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseClosed',
    );
    coord.destroy();
  });

  it('never penalizes or chokes workers on non-penalizing infra failures and allows full recovery', async () => {
    let attempt = 0;
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      maxWorkerFailures: 2, // Strict 2-strike policy: 3 consecutive infra outages would choke if penalized
      onEvaluateSubmission: () => {
        attempt++;
        if (attempt <= 3) {
          return {
            accepted: false,
            infraFailure: true,
            payoutReady: false,
            reason: `gate3:AttestationFailed: signer outage #${attempt}`,
          };
        }
        if (attempt === 4) {
          return {
            accepted: false,
            nonPenalizing: true,
            payoutReady: false,
            reason: 'transient verifier restart',
          };
        }
        return {
          accepted: true,
          payoutReady: true,
          attestation: { amountUsdc: 1_000_000n, expiry: NOW_UNIX + 90_000 },
        };
      },
    });
    const { jobHash } = coord.registerJob(makeSignedManifest({ jobId: 'infra-outage-job', slotCount: 1 }), NOW_UNIX);

    // 3 consecutive signer outages + 1 intermittent nonPenalizing failure -> zero penalty, slot reopens every time
    for (let i = 1; i <= 4; i++) {
      const lease = coord.claimSlot({
        jobHash,
        workerAnonId: 'w-resilient',
        backend: 'mlx_tf',
        freeMemMib: 16_384,
        claimRequestId: `infra-${i}`,
      })!;
      assert.ok(lease);
      const out = await coord.submitArtifact({
        leaseId: lease.leaseId,
        workerAnonId: 'w-resilient',
        artifactBytes: new Uint8Array([i]),
        nowMs: NOW_MS,
      });
      assert.equal(out.accepted, false);
      if (i <= 3) assert.equal(out.infraFailure, true);
      else assert.equal(out.nonPenalizing, true);
      const rep = coord.getWorkerReputation('w-resilient');
      assert.equal(rep.rejectedCount, 0);
      assert.equal(rep.consecutiveFailures, 0);
      assert.equal(rep.choked, false);
      assert.equal(coord.getJobProgress(jobHash, NOW_MS).open, 1);
    }

    // Same worker recovers cleanly on attempt 5
    const okLease = coord.claimSlot({
      jobHash,
      workerAnonId: 'w-resilient',
      backend: 'mlx_tf',
      freeMemMib: 16_384,
      claimRequestId: 'infra-5',
    })!;
    const okOut = await coord.submitArtifact({
      leaseId: okLease.leaseId,
      workerAnonId: 'w-resilient',
      artifactBytes: new Uint8Array([5]),
      nowMs: NOW_MS,
    });
    assert.equal(okOut.accepted, true);
    const finalRep = coord.getWorkerReputation('w-resilient');
    assert.equal(finalRep.acceptedCount, 1);
    assert.equal(finalRep.rejectedCount, 0);
    assert.equal(finalRep.choked, false);
    const rec = coord.getLeaseReceipt(okLease.leaseId, 'w-resilient', NOW_MS);
    assert.equal(rec.status, 'attested');
    assert.equal(rec.payoutReady, true);
    coord.destroy();
  });

  it('requires evaluator for disagg_train by default and strictly separates accepted_unattested from attested receipts', async () => {
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-eval-required',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 16,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });

    // Default ForgeCoordinator without evaluator rejects disagg_train registration with EvaluatorRequired
    const defaultCoord = new ForgeCoordinator({ now: () => NOW_MS });
    assert.throws(
      () => defaultCoord.registerJob(trainManifest, NOW_UNIX),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'EvaluatorRequired',
    );
    defaultCoord.destroy();

    // Explicit allowSchedulingOnlyMode: true accepts registration and records accepted_unattested (never attested)
    const schedCoord = new ForgeCoordinator({ now: () => NOW_MS, allowSchedulingOnlyMode: true });
    const { jobHash } = schedCoord.registerJob(trainManifest, NOW_UNIX);
    const l0 = schedCoord.claimSlot({ jobHash, workerAnonId: 'w-s0', backend: 'mlx_tf', freeMemMib: 16_384, claimRequestId: 'sc-0' })!;
    const l1 = schedCoord.claimSlot({ jobHash, workerAnonId: 'w-s1', backend: 'cuda', freeMemMib: 16_384, claimRequestId: 'sc-1' })!;
    await schedCoord.submitArtifact({
      leaseId: l0.leaseId,
      workerAnonId: 'w-s0',
      artifactBytes: makeArtifactBytes(jobHash, l0.slotIndex, 0, 'w-s0', 'disagg_train'),
      nowMs: NOW_MS,
    });
    assert.equal(schedCoord.getLeaseReceipt(l0.leaseId, 'w-s0', NOW_MS).status, 'pending');
    await schedCoord.submitArtifact({
      leaseId: l1.leaseId,
      workerAnonId: 'w-s1',
      artifactBytes: makeArtifactBytes(jobHash, l1.slotIndex, 0, 'w-s1', 'disagg_train'),
      nowMs: NOW_MS,
    });
    const rec0 = schedCoord.getLeaseReceipt(l0.leaseId, 'w-s0', NOW_MS);
    const rec1 = schedCoord.getLeaseReceipt(l1.leaseId, 'w-s1', NOW_MS);
    assert.equal(rec0.status, 'accepted_unattested');
    assert.equal(rec0.payoutReady, false);
    assert.equal(rec1.status, 'accepted_unattested');
    assert.equal(rec1.payoutReady, false);
    assert.equal(schedCoord.getJobProgress(jobHash, NOW_MS).payoutReady, false);
    schedCoord.destroy();

    // Even with a custom evaluator returning payoutReady: true WITHOUT attestation, receipt stays accepted_unattested & payoutReady: false
    const unattestedEvalCoord = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: () => ({ accepted: true, payoutReady: true }),
    });
    const { jobHash: qHash } = unattestedEvalCoord.registerJob(makeSignedManifest({ jobId: 'no-att-q', slotCount: 1 }), NOW_UNIX);
    const ql = unattestedEvalCoord.claimSlot({ jobHash: qHash, workerAnonId: 'w-q', backend: 'cuda', freeMemMib: 16_384, claimRequestId: 'q-0' })!;
    await unattestedEvalCoord.submitArtifact({ leaseId: ql.leaseId, workerAnonId: 'w-q', artifactBytes: new Uint8Array([1]), nowMs: NOW_MS });
    const qRec = unattestedEvalCoord.getLeaseReceipt(ql.leaseId, 'w-q', NOW_MS);
    assert.equal(qRec.status, 'accepted_unattested');
    assert.equal(qRec.payoutReady, false);
    assert.equal(unattestedEvalCoord.getJobProgress(qHash, NOW_MS).payoutReady, false);
    unattestedEvalCoord.destroy();
  });

  it('protects unexpired attested receipts across 16,384+ unrelated outcomes and preserves external receiptStore across coordinator restarts', async () => {
    const sharedReceiptStore = new InMemoryForgeReceiptStore();
    const jobAManifest = makeSignedManifest({ jobId: 'receipt-protect-a', slotCount: 1 });
    const jobBManifest = makeSignedManifest({ jobId: 'receipt-noise-b', slotCount: 1 });

    const coord1 = new ForgeCoordinator({
      now: () => NOW_MS,
      receiptStore: sharedReceiptStore,
      onEvaluateSubmission: (ctx) => {
        if (ctx.manifest.jobId === 'receipt-protect-a') {
          return {
            accepted: true,
            payoutReady: true,
            attestation: {
              amountUsdc: 1_000_000n,
              expiry: NOW_UNIX + 90_000,
              evmSignatures: [`0x${'ab'.repeat(65)}`],
            },
          };
        }
        return { accepted: false, nonPenalizing: true, reason: 'unrelated noise outcome' };
      },
    });
    const { jobHash: hashA } = coord1.registerJob(jobAManifest, NOW_UNIX);
    const { jobHash: hashB } = coord1.registerJob(jobBManifest, NOW_UNIX);

    // Worker 1 completes Job A and receives an attested, payoutReady receipt
    const leaseA = coord1.claimSlot({
      jobHash: hashA,
      workerAnonId: 'worker-a1',
      backend: 'cuda',
      freeMemMib: 16_384,
      claimRequestId: 'a-claim-1',
    })!;
    const outA = await coord1.submitArtifact({
      leaseId: leaseA.leaseId,
      workerAnonId: 'worker-a1',
      artifactBytes: new Uint8Array([42]),
      nowMs: NOW_MS,
    });
    assert.equal(outA.accepted, true);
    assert.equal(outA.payoutReady, true);

    // Flood Job B with 16,500 (> 16,384 default non-attested cap) unrelated outcomes
    const payload = new Uint8Array([7]);
    for (let i = 0; i < 16_500; i++) {
      const lb = coord1.claimSlot({
        jobHash: hashB,
        workerAnonId: 'worker-noise',
        backend: 'mlx_tf',
        freeMemMib: 16_384,
        claimRequestId: `noise-${i}`,
      })!;
      await coord1.submitArtifact({
        leaseId: lb.leaseId,
        workerAnonId: 'worker-noise',
        artifactBytes: payload,
        nowMs: NOW_MS,
      });
    }

    // Worker 1's unexpired attested receipt MUST remain intact
    const retained1 = coord1.getLeaseReceipt(leaseA.leaseId, 'worker-a1', NOW_MS);
    assert.equal(retained1.status, 'attested');
    assert.equal(retained1.payoutReady, true);
    assert.equal(retained1.expiresAtUnix, NOW_UNIX + 90_000);

    // Restart coordinator with the same external receiptStore -> Worker 1's receipt survives destroy()!
    coord1.destroy();
    const coord2 = new ForgeCoordinator({
      now: () => NOW_MS,
      receiptStore: sharedReceiptStore,
    });
    const retainedAfterRestart = coord2.getLeaseReceipt(leaseA.leaseId, 'worker-a1', NOW_MS);
    assert.equal(retainedAfterRestart.status, 'attested');
    assert.equal(retainedAfterRestart.payoutReady, true);
    assert.equal((retainedAfterRestart.attestation as { amountUsdc: bigint }).amountUsdc, 1_000_000n);
    coord2.destroy();
  });

  it('caps leases at manifest expiry, avoids penalizing ExpiredManifest submissions, and finalizes stranded pending disagg_train receipts only after verifying leases finish', async () => {
    let clock = NOW_MS;
    const expiresAtUnix = NOW_UNIX + 10; // expires at NOW_MS + 10_000
    const expiryMs = expiresAtUnix * 1000;
    const trainManifest = makeSignedManifest({
      jobId: 'diloco-expiry-cap',
      workloadKind: 'disagg_train',
      slotCount: 3,
      maxLeaseMs: 120_000, // 120s > 10s remaining until expiry
      expiresAtUnix,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 1,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });

    let releaseW2!: () => void;
    const w2Gate = new Promise<void>((r) => { releaseW2 = r; });

    const coord = new ForgeCoordinator({
      now: () => clock,
      defaultLeaseMs: 60_000,
      verifyGraceMs: 15_000,
      maxWorkerFailures: 1,
      onEvaluateSubmission: async (ctx) => {
        if (ctx.lease.workerAnonId === 'w-exp-1') {
          return { accepted: true, roundClosed: false, payoutReady: false };
        }
        await w2Gate;
        return {
          accepted: false,
          nonPenalizing: true,
          payoutReady: false,
          reason: 'gate1:ExpiredManifest: Manifest expired',
        };
      },
    });
    const { jobHash } = coord.registerJob(trainManifest, NOW_UNIX);

    // 1. Claimed lease maxDeadlineMs and expiresAtMs are capped at manifest.expiresAtUnix * 1000
    const l1 = coord.claimSlot({
      jobHash,
      workerAnonId: 'w-exp-1',
      backend: 'mlx_tf',
      freeMemMib: 16_384,
      claimRequestId: 'exp-1',
    })!;
    assert.equal(l1.maxDeadlineMs, expiryMs);
    assert.equal(l1.expiresAtMs, expiryMs);

    const l2 = coord.claimSlot({
      jobHash,
      workerAnonId: 'w-exp-2',
      backend: 'cuda',
      freeMemMib: 16_384,
      claimRequestId: 'exp-2',
    })!;
    assert.equal(l2.maxDeadlineMs, expiryMs);

    const l3 = coord.claimSlot({
      jobHash,
      workerAnonId: 'w-exp-3',
      backend: 'mlx_tf',
      freeMemMib: 16_384,
      claimRequestId: 'exp-3',
    })!;
    assert.equal(l3.maxDeadlineMs, expiryMs);

    // Worker 1 submits before expiry -> receipt is 'pending'
    const out1 = await coord.submitArtifact({
      leaseId: l1.leaseId,
      workerAnonId: 'w-exp-1',
      artifactBytes: new Uint8Array([1]),
      nowMs: clock,
    });
    assert.equal(out1.accepted, true);
    assert.equal(out1.roundClosed, false);
    assert.equal(coord.getLeaseReceipt(l1.leaseId, 'w-exp-1', clock).status, 'pending');

    // Worker 2 submits just before expiry and enters 'verifying'
    clock = expiryMs - 1_000;
    const sub2 = coord.submitArtifact({
      leaseId: l2.leaseId,
      workerAnonId: 'w-exp-2',
      artifactBytes: new Uint8Array([2]),
      nowMs: clock,
    });
    await new Promise((r) => setTimeout(r, 10));

    // Advance clock to manifest expiry:
    // - Worker 3 heartbeat after expiry throws LeaseExpired (transitions l3 out)
    clock = expiryMs + 1_000;
    assert.throws(
      () => coord.heartbeatLease(l3.leaseId, 'w-exp-3', clock),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'LeaseExpired',
    );

    // - Worker 2 is still verifying within verifyGraceMs, so Worker 1's receipt MUST remain 'pending'!
    assert.equal(coord.getLeaseReceipt(l1.leaseId, 'w-exp-1', clock).status, 'pending');

    // - Worker 2 finishes verifying with ExpiredManifest (nonPenalizing: true) ->
    //   w-exp-2 is NOT penalized, l2 receipt is 'expired', AND stranded pending receipt l1 immediately transitions to 'expired'!
    releaseW2();
    const out2 = await sub2;
    assert.equal(out2.accepted, false);
    assert.equal(out2.nonPenalizing, true);
    assert.equal(coord.getWorkerReputation('w-exp-2').rejectedCount, 0);
    assert.equal(coord.getWorkerReputation('w-exp-2').choked, false);
    assert.equal(coord.getLeaseReceipt(l2.leaseId, 'w-exp-2', clock).status, 'expired');
    const finalRec1 = coord.getLeaseReceipt(l1.leaseId, 'w-exp-1', clock);
    assert.equal(finalRec1.status, 'expired');
    assert.equal(finalRec1.payoutReady, false);
    assert.match(finalRec1.reason ?? '', /expired before round reached quorum/i);
    coord.destroy();
  });

  it('expires stranded pending receipts after restart onto shared receiptStore and rejects null/missing attestations consistently across submitArtifact and receipts', async () => {
    const store = new InMemoryForgeReceiptStore();
    const m = makeSignedManifest({
      jobId: 'restart-pending-expiry',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.9,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      createdAtUnix: NOW_UNIX - 10,
      expiresAtUnix: NOW_UNIX + 60,
    });
    let clock = NOW_MS;
    const coord1 = new ForgeCoordinator({
      now: () => clock,
      verifyGraceMs: 30_000,
      receiptStore: store,
      onEvaluateSubmission: () => ({ accepted: true, roundClosed: false, payoutReady: false }),
    });
    const { jobHash } = coord1.registerJob(m, NOW_UNIX);
    const lease = coord1.claimSlot({
      jobHash,
      workerAnonId: 'w-restart-pending',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: 'rp-1',
    })!;
    const out = await coord1.submitArtifact({
      leaseId: lease.leaseId,
      workerAnonId: 'w-restart-pending',
      artifactBytes: new Uint8Array([1]),
      nowMs: clock,
    });
    assert.equal(out.accepted, true);
    assert.equal(coord1.getLeaseReceipt(lease.leaseId, 'w-restart-pending', clock).status, 'pending');

    // Restart onto coord2 with same store without re-registering the expired job
    coord1.destroy();
    const coord2 = new ForgeCoordinator({ now: () => clock, receiptStore: store });
    // Before expiresAtUnix + verifyGraceMs -> still pending
    assert.equal(coord2.getLeaseReceipt(lease.leaseId, 'w-restart-pending', clock).status, 'pending');
    // After expiresAtUnix + verifyGraceMs -> finalized to 'expired'
    clock = (m.expiresAtUnix + 31) * 1000;
    const afterRestart = coord2.getLeaseReceipt(lease.leaseId, 'w-restart-pending', clock);
    assert.equal(afterRestart.status, 'expired');
    assert.equal(afterRestart.payoutReady, false);
    assert.match(afterRestart.reason ?? '', /expired before round reached quorum/i);
    coord2.destroy();

    // P3-1: null or undefined attestation MUST NOT mark attested or return payoutReady: true
    const mCalib = makeSignedManifest({
      jobId: 'null-attestation-guard',
      workloadKind: 'calib_stats',
      slotCount: 2,
      slotSpec: { kind: 'calib_stats', shardCount: 2, hiddenDim: 4, sampleCount: 4 },
    });
    let callIdx = 0;
    const coordNull = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: () => {
        callIdx++;
        return callIdx === 1
          ? { accepted: true, attestation: null as unknown, payoutReady: true }
          : { accepted: true, payoutReady: true };
      },
    });
    const { jobHash: cHash } = coordNull.registerJob(mCalib, NOW_UNIX);
    for (const [idx, workerId] of ['w-null-1', 'w-null-2'].entries()) {
      const l = coordNull.claimSlot({
        jobHash: cHash,
        workerAnonId: workerId,
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: `null-${idx}`,
      })!;
      const res = await coordNull.submitArtifact({
        leaseId: l.leaseId,
        workerAnonId: workerId,
        artifactBytes: new Uint8Array([1]),
        nowMs: NOW_MS,
      });
      assert.equal(res.accepted, true);
      assert.equal(res.payoutReady, false);
      assert.equal(res.attestation, undefined);
      const rec = coordNull.getLeaseReceipt(l.leaseId, workerId, NOW_MS);
      assert.equal(rec.status, 'accepted_unattested');
      assert.equal(rec.payoutReady, false);
      assert.equal(rec.attestation, undefined);
    }
    assert.equal(coordNull.getJobProgress(cHash, NOW_MS).payoutReadySlots, 0);
    assert.equal(coordNull.getJobProgress(cHash, NOW_MS).payoutReady, false);
    coordNull.destroy();
  });

  it('rolls back aggregator, evaluator, and partial receipt writes cleanly on first or middle receiptStore write failure and recovers completely', async () => {
    const pk = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
    const evmAddr = deriveEvmAddressFromSecp256k1PrivateKey(pk);

    for (const failOnAttestedWrite of [1, 2]) {
      const targetQuorum = failOnAttestedWrite === 1 ? 1 : 2;
      const backing = new InMemoryForgeReceiptStore();
      let attestedWrites = 0;
      let failedOnce = false;
      let roundNotifs = 0;
      const flakyStore: ForgeReceiptStore = {
        get: (id) => backing.get(id),
        set(id, rec, nowUnix) {
          if (rec.status === 'attested') {
            attestedWrites++;
            if (!failedOnce && attestedWrites === failOnAttestedWrite) {
              failedOnce = true;
              throw new Error(`disk busy on write ${failOnAttestedWrite}`);
            }
          }
          backing.set(id, rec, nowUnix);
        },
        delete: (id) => backing.delete(id),
      };

      const m = makeSignedManifest({
        jobId: `rollback-write-${failOnAttestedWrite}`,
        workloadKind: 'disagg_train',
        slotCount: targetQuorum,
        slotSpec: {
          kind: 'disagg_train',
          totalParams: 8,
          innerSteps: 2,
          targetQuorum,
          overcommitExtra: 0,
          outerLr: 0.5,
          outerMomentum: 0.9,
          maxRounds: 2,
          byzantineMode: 'trimmed_mean',
          maxByzantineFraction: 0.25,
        },
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
      });
      const initialWeights = new Float32Array(8).fill(2.0);
      const agg = new StreamingDiLoCoAggregator({ manifest: m, initialWeights });
      const ver = new ForgeVerifier({
        manifest: m,
        verifierSigner: generateWitnessKeyPair(),
        escrowJobIdBytes32: `0x${'77'.repeat(32)}`,
        evmSignerAddress: evmAddr,
        evmSigner: async (d) => signEvmDigestSecp256k1(d, pk),
      });
      const evaluator = createForgeSubmissionEvaluator([{
        manifest: m,
        verifier: ver,
        aggregator: agg,
        requireOnChainQuorum: true,
        onRoundCompleted() { roundNotifs++; },
      }]);
      const coord = new ForgeCoordinator({
        now: () => NOW_MS,
        receiptStore: flakyStore,
        onEvaluateSubmission: evaluator.evaluate,
      });
      const { jobHash } = coord.registerJob(m, NOW_UNIX);
      coord.setRoundCheckpoint(jobHash, 0, initialWeights);

      const makeGradArt = (kp: ReturnType<typeof generateWitnessKeyPair>, slotIndex: number, nonceHex: string): Uint8Array => {
        const gf = encodePseudoGradient({
          values: new Float32Array(8).fill(0.4),
          mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
          stepIndex: 0,
          innerSteps: 2,
        });
        const modelSeg = normalizeModelWitnessSegment(m.modelId);
        return signAndPackForgeArtifact({
          jobHash,
          slotIndex,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes),
          workerPayoutAddress: PAYOUT,
          backend: 'cuda',
          nonceHex,
          timestampMs: NOW_MS,
          witnessPath: `${modelSeg}/cuda/tp1/int8_blk64/text`,
          witnessDigestHex: 'c'.repeat(64),
          witnessSigningPubKeyHex: kp.publicKeyHex,
          witnessInstanceHex: 'e'.repeat(32),
          witnessEpoch: 1,
          promptTokens: 16,
          completionTokens: 8,
          topkLogitSha256: 'f'.repeat(64),
          tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [gf.byteLength], data: gf }],
        }, kp);
      };

      const kp1 = generateWitnessKeyPair();
      const kp2 = generateWitnessKeyPair();
      const id1 = deriveWorkerAnonId(kp1.publicKeyBytes);
      const id2 = deriveWorkerAnonId(kp2.publicKeyBytes);
      let firstLeaseId = '';

      if (targetQuorum === 2) {
        const l1 = coord.claimSlot({ jobHash, workerAnonId: id1, backend: 'cuda', freeMemMib: 8192, claimRequestId: 'w1-0' })!;
        firstLeaseId = l1.leaseId;
        const o1 = await coord.submitArtifact({
          leaseId: l1.leaseId,
          workerAnonId: id1,
          artifactBytes: makeGradArt(kp1, l1.slotIndex, '11'.repeat(16)),
          nowMs: NOW_MS,
        });
        assert.equal(o1.accepted, true);
        assert.equal(coord.getLeaseReceipt(firstLeaseId, id1, NOW_MS).status, 'pending');
      }

      const closingKp = targetQuorum === 2 ? kp2 : kp1;
      const closingId = targetQuorum === 2 ? id2 : id1;
      const lClose = coord.claimSlot({ jobHash, workerAnonId: closingId, backend: 'cuda', freeMemMib: 8192, claimRequestId: 'close-fail' })!;
      const failedOut = await coord.submitArtifact({
        leaseId: lClose.leaseId,
        workerAnonId: closingId,
        artifactBytes: makeGradArt(closingKp, lClose.slotIndex, '22'.repeat(16)),
        nowMs: NOW_MS,
      });
      assert.equal(failedOnce, true);
      assert.equal(failedOut.accepted, false);
      assert.equal(failedOut.infraFailure, true);
      assert.equal(failedOut.nonPenalizing, true);
      assert.equal(coord.getJobProgress(jobHash, NOW_MS).currentRound, 0);
      assert.equal(coord.getJobProgress(jobHash, NOW_MS).open, 1);
      assert.equal(agg.roundIndex, 0);
      assert.equal(evaluator.getAcceptedAttestations(jobHash).length, 0);
      assert.equal(roundNotifs, 0);
      assert.equal(coord.getWorkerReputation(closingId).rejectedCount, 0);
      assert.throws(() => coord.getRoundCheckpoint(jobHash, 1), { code: 'CheckpointNotFound' });
      if (targetQuorum === 2) {
        assert.equal(coord.getLeaseReceipt(firstLeaseId, id1, NOW_MS).status, 'pending');
      }

      // Retry after store recovers -> single checkpoint 1, one receipt per accepted lease, one completed round, one callback
      const lRetry = coord.claimSlot({ jobHash, workerAnonId: closingId, backend: 'cuda', freeMemMib: 8192, claimRequestId: 'close-ok' })!;
      const okOut = await coord.submitArtifact({
        leaseId: lRetry.leaseId,
        workerAnonId: closingId,
        artifactBytes: makeGradArt(closingKp, lRetry.slotIndex, '33'.repeat(16)),
        nowMs: NOW_MS,
      });
      assert.equal(okOut.accepted, true);
      assert.equal(okOut.roundClosed, true);
      assert.equal(okOut.nextRound, 1);
      assert.equal(coord.getJobProgress(jobHash, NOW_MS).currentRound, 1);
      assert.equal(coord.getJobProgress(jobHash, NOW_MS).completedRounds, 1);
      assert.equal(coord.getRoundCheckpoint(jobHash, 1).roundIndex, 1);
      assert.equal(evaluator.getAcceptedAttestations(jobHash).length, targetQuorum);
      assert.equal(roundNotifs, 1);
      if (targetQuorum === 2) {
        const rec1 = coord.getLeaseReceipt(firstLeaseId, id1, NOW_MS);
        assert.equal(rec1.status, 'attested');
        assert.equal(rec1.payoutReady, true);
      }
      const recClose = coord.getLeaseReceipt(lRetry.leaseId, closingId, NOW_MS);
      assert.equal(recClose.status, 'attested');
      assert.equal(recClose.payoutReady, true);

      coord.destroy();
      evaluator.destroy();
      agg.destroy();
    }
  });

  it('reserves bounded protected receipt capacity before accepting paid work, supports overflowStore spillover across restarts, and isolates pending entries from attested receipts', async () => {
    const m = makeSignedManifest({
      jobId: 'cap-test',
      workloadKind: 'calib_stats',
      slotCount: 3,
      slotSpec: { kind: 'calib_stats', shardCount: 3, hiddenDim: 2, sampleCount: 4 },
    });
    const bounded = new InMemoryForgeReceiptStore({ maxProtectedAttestedReceipts: 2 });
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      receiptStore: bounded,
      onEvaluateSubmission: (ctx) => ({
        accepted: true,
        payoutReady: true,
        attestation: { jobId: `0x${'11'.repeat(32)}`, slotIndex: ctx.lease.slotIndex, expiry: NOW_UNIX + 3600 },
      }),
    });
    const { jobHash } = coord.registerJob(m, NOW_UNIX);

    const leaseIds: string[] = [];
    for (let i = 0; i < 2; i++) {
      const l = coord.claimSlot({
        jobHash,
        workerAnonId: `w-cap-${i}`,
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: `cap-${i}`,
      })!;
      const out = await coord.submitArtifact({
        leaseId: l.leaseId,
        workerAnonId: `w-cap-${i}`,
        artifactBytes: new Uint8Array([i + 1]),
        nowMs: NOW_MS,
      });
      assert.equal(out.accepted, true);
      assert.equal(out.payoutReady, true);
      leaseIds.push(l.leaseId);
    }

    // 3rd paid claim MUST be rejected with ReceiptStoreFull BEFORE accepting paid work
    assert.throws(
      () => coord.claimSlot({
        jobHash,
        workerAnonId: 'w-cap-2',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'cap-2',
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'ReceiptStoreFull',
    );
    // Direct store insert of a 3rd unexpired attested receipt MUST throw CapacityExceeded without evicting earlier receipts
    assert.throws(
      () => bounded.set('aa'.repeat(16), {
        leaseId: 'aa'.repeat(16),
        jobHash,
        slotIndex: 2,
        roundIndex: 0,
        workerAnonId: 'w-cap-2',
        status: 'attested',
        payoutReady: true,
        attestation: { expiry: NOW_UNIX + 3600 },
        expiresAtUnix: NOW_UNIX + 3600,
      }, NOW_UNIX),
      (e: unknown) => e instanceof ForgeError && e.code === 'CapacityExceeded',
    );
    // Synthetic pending entries MUST NOT displace unexpired attested receipts
    for (let i = 0; i < 20; i++) {
      const pid = (i + 1000).toString(16).padStart(32, '0');
      bounded.set(pid, {
        leaseId: pid,
        jobHash: 'e'.repeat(64),
        slotIndex: i,
        roundIndex: 0,
        workerAnonId: 'pending-flood',
        status: 'pending',
        payoutReady: false,
        expiresAtUnix: NOW_UNIX + 3600,
      }, NOW_UNIX);
    }
    assert.equal(coord.getLeaseReceipt(leaseIds[0]!, 'w-cap-0', NOW_MS).status, 'attested');
    assert.equal(coord.getLeaseReceipt(leaseIds[1]!, 'w-cap-1', NOW_MS).status, 'attested');
    coord.destroy();

    // overflowStore fallback retains all 3 unexpired receipts and survives coordinator restart
    const cold = new Map<string, ForgeLeaseReceiptRecord>();
    const overflowStore: ForgeReceiptStore = {
      get: (id) => cold.get(id),
      set: (id, rec) => { cold.set(id, rec); },
      delete: (id) => cold.delete(id),
      get size() { return cold.size; },
    };
    const tiered = new InMemoryForgeReceiptStore({ maxProtectedAttestedReceipts: 2, overflowStore });
    const coordTiered = new ForgeCoordinator({
      now: () => NOW_MS,
      receiptStore: tiered,
      onEvaluateSubmission: (ctx) => ({
        accepted: true,
        payoutReady: true,
        attestation: { jobId: `0x${'22'.repeat(32)}`, slotIndex: ctx.lease.slotIndex, expiry: NOW_UNIX + 3600 },
      }),
    });
    const { jobHash: h2 } = coordTiered.registerJob(m, NOW_UNIX);
    const tieredIds: string[] = [];
    for (let i = 0; i < 3; i++) {
      const l = coordTiered.claimSlot({
        jobHash: h2,
        workerAnonId: `w-tier-${i}`,
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: `tier-${i}`,
      })!;
      const out = await coordTiered.submitArtifact({
        leaseId: l.leaseId,
        workerAnonId: `w-tier-${i}`,
        artifactBytes: new Uint8Array([i + 1]),
        nowMs: NOW_MS,
      });
      assert.equal(out.payoutReady, true);
      tieredIds.push(l.leaseId);
    }
    assert.equal(cold.size, 1);
    coordTiered.destroy();
    const restarted = new ForgeCoordinator({ now: () => NOW_MS, receiptStore: tiered });
    for (let i = 0; i < 3; i++) {
      assert.equal(restarted.getLeaseReceipt(tieredIds[i]!, `w-tier-${i}`, NOW_MS).status, 'attested');
    }
    restarted.destroy();
  });

  it('expires orphaned pending receipts after restart even when the manifest is re-registered, and enforces verifyGraceMs deterministically with or without polling', async () => {
    // P2-A: restart + re-registration of same manifest before expiry
    const store = new InMemoryForgeReceiptStore();
    const m = makeSignedManifest({
      jobId: 'restart-reregister-pending',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.9,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      createdAtUnix: NOW_UNIX - 10,
      expiresAtUnix: NOW_UNIX + 60,
    });
    let clock = NOW_MS;
    const coord1 = new ForgeCoordinator({
      now: () => clock,
      verifyGraceMs: 20_000,
      receiptStore: store,
      onEvaluateSubmission: () => ({ accepted: true, roundClosed: false, payoutReady: false }),
    });
    const { jobHash } = coord1.registerJob(m, NOW_UNIX);
    const l1 = coord1.claimSlot({ jobHash, workerAnonId: 'w-rereg', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'rr-1' })!;
    await coord1.submitArtifact({ leaseId: l1.leaseId, workerAnonId: 'w-rereg', artifactBytes: new Uint8Array([1]), nowMs: clock });
    const pendingRec = coord1.getLeaseReceipt(l1.leaseId, 'w-rereg', clock);
    assert.equal(pendingRec.status, 'pending');
    coord1.destroy();

    const coord2 = new ForgeCoordinator({
      now: () => clock,
      verifyGraceMs: 20_000,
      receiptStore: store,
      onEvaluateSubmission: () => ({ accepted: true, roundClosed: false, payoutReady: false }),
    });
    coord2.registerJob(m, NOW_UNIX);
    clock = ((pendingRec.expiresAtUnix ?? (m.expiresAtUnix + 20)) + 1) * 1000;
    coord2.reclaimExpiredLeases(clock);
    const expiredRec = coord2.getLeaseReceipt(l1.leaseId, 'w-rereg', clock);
    assert.equal(expiredRec.status, 'expired');
    assert.equal(expiredRec.payoutReady, false);
    coord2.destroy();

    // P2-B: consistent verification grace both inside and outside deadline, with or without getJobProgress polling
    const mGrace = makeSignedManifest({
      jobId: 'grace-consistency',
      workloadKind: 'calib_stats',
      slotCount: 1,
      maxLeaseMs: 500,
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 4 },
    });
    for (const [elapsedMs, expectedAccepted] of [[599, true], [600, false]] as const) {
      for (const poll of [false, true]) {
        let gClock = NOW_MS;
        let releaseEval!: () => void;
        const evalGate = new Promise<void>((r) => { releaseEval = r; });
        const c = new ForgeCoordinator({
          now: () => gClock,
          verifyGraceMs: 100,
          onEvaluateSubmission: async (ctx) => {
            await evalGate;
            return {
              accepted: true,
              payoutReady: true,
              attestation: { jobId: `0x${'33'.repeat(32)}`, slotIndex: ctx.lease.slotIndex, expiry: NOW_UNIX + 3600 },
            };
          },
        });
        const { jobHash: gh } = c.registerJob(mGrace, NOW_UNIX);
        const l = c.claimSlot({ jobHash: gh, workerAnonId: 'w-grace', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'g-1' })!;
        const sub = c.submitArtifact({ leaseId: l.leaseId, workerAnonId: 'w-grace', artifactBytes: new Uint8Array([1]) });
        await new Promise((r) => setTimeout(r, 5));
        gClock = NOW_MS + elapsedMs;
        if (poll) c.getJobProgress(gh, gClock);
        releaseEval();
        const res = await sub;
        assert.equal(res.accepted, expectedAccepted, `elapsedMs=${elapsedMs} poll=${poll}`);
        assert.equal(c.getJobProgress(gh, gClock).jobCompleted, expectedAccepted, `elapsedMs=${elapsedMs} poll=${poll}`);
        c.destroy();
      }
    }
  });

  it('handles transient receiptStore.get() failures without wedging leases or breaking reclamation, preserves local receipts when overflowStore.delete() throws, and enforces wall-clock grace with explicit request.nowMs', async () => {
    // 1. P1 + P2-3: receiptStore.get() throws inside submitArtifact & reclaimExpiredLeases -> never wedges slot or breaks getJobProgress
    const backing = new InMemoryForgeReceiptStore();
    let failGet = false;
    const flakyReadStore: ForgeReceiptStore = {
      get(id) {
        if (failGet) throw new Error('SQLITE_BUSY on get');
        return backing.get(id);
      },
      set: (id, rec, at) => backing.set(id, rec, at),
      delete: (id) => backing.delete(id),
    };
    let clock = NOW_MS;
    const mRead = makeSignedManifest({
      jobId: 'flaky-read-store',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.9,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      createdAtUnix: NOW_UNIX - 10,
      expiresAtUnix: NOW_UNIX + 60,
    });
    const cRead = new ForgeCoordinator({
      now: () => clock,
      receiptStore: flakyReadStore,
      onEvaluateSubmission: (ctx) => ({
        accepted: true,
        roundClosed: false,
        payoutReady: false,
        attestation: { jobId: `0x${'44'.repeat(32)}`, slotIndex: ctx.lease.slotIndex, expiry: NOW_UNIX + 3600 },
      }),
    });
    const { jobHash: rHash } = cRead.registerJob(mRead, NOW_UNIX);
    const l1 = cRead.claimSlot({ jobHash: rHash, workerAnonId: 'w-r1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'r-1' })!;
    failGet = true;
    const failedReadOut = await cRead.submitArtifact({
      leaseId: l1.leaseId,
      workerAnonId: 'w-r1',
      artifactBytes: new Uint8Array([1]),
      nowMs: clock,
    });
    assert.equal(failedReadOut.accepted, false);
    assert.equal(failedReadOut.infraFailure, true);
    assert.equal(failedReadOut.nonPenalizing, true);
    // Slot MUST be reopened (not wedged in verifying/leased!) and worker immediately re-claims & succeeds
    assert.equal(cRead.getJobProgress(rHash, clock).open, 2);
    assert.equal(cRead.getJobProgress(rHash, clock).leased, 0);
    failGet = false;
    const l1Retry = cRead.claimSlot({ jobHash: rHash, workerAnonId: 'w-r1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'r-1-retry' })!;
    const okPending = await cRead.submitArtifact({
      leaseId: l1Retry.leaseId,
      workerAnonId: 'w-r1',
      artifactBytes: new Uint8Array([1]),
      nowMs: clock,
    });
    assert.equal(okPending.accepted, true);
    // After expiry, a failing receiptStore.get() MUST NOT crash getJobProgress/reclaimExpiredLeases, and once recovered it expires cleanly
    clock = (mRead.expiresAtUnix + 5) * 1000;
    failGet = true;
    assert.doesNotThrow(() => cRead.getJobProgress(rHash, clock));
    failGet = false;
    assert.equal(cRead.getLeaseReceipt(l1Retry.leaseId, 'w-r1', clock).status, 'expired');
    cRead.destroy();

    // 2. P2-2: overflowStore.delete() throwing MUST NOT delete existing local unexpired receipt
    const overflowErr: ForgeReceiptStore = {
      get: () => undefined,
      set: () => {},
      delete() { throw new Error('overflow delete failed'); },
    };
    const tiered = new InMemoryForgeReceiptStore({ maxProtectedAttestedReceipts: 2, overflowStore: overflowErr });
    const lid = 'ab'.repeat(16);
    const liveRec: ForgeLeaseReceiptRecord = {
      leaseId: lid,
      jobHash: rHash,
      slotIndex: 0,
      roundIndex: 0,
      workerAnonId: 'w-ov',
      status: 'attested',
      payoutReady: true,
      attestation: { expiry: NOW_UNIX + 3600 },
      expiresAtUnix: NOW_UNIX + 3600,
    };
    // First insert throws on overflowStore.delete; verify strong exception safety on subsequent update too
    const okOverflow = new Map<string, ForgeLeaseReceiptRecord>();
    let throwOnDel = false;
    const toggleOverflow: ForgeReceiptStore = {
      get: (id) => okOverflow.get(id),
      set: (id, rec) => { okOverflow.set(id, rec); },
      delete(id) {
        if (throwOnDel) throw new Error('overflow delete failed');
        return okOverflow.delete(id);
      },
    };
    const safeTiered = new InMemoryForgeReceiptStore({ maxProtectedAttestedReceipts: 2, overflowStore: toggleOverflow });
    safeTiered.set(lid, liveRec, NOW_UNIX);
    throwOnDel = true;
    assert.throws(() => safeTiered.set(lid, { ...liveRec, status: 'expired', payoutReady: false }, NOW_UNIX));
    assert.equal(safeTiered.get(lid)?.status, 'attested');
    assert.equal(safeTiered.get(lid)?.payoutReady, true);
    assert.throws(() => tiered.set(lid, liveRec, NOW_UNIX));

    // 3. P2-1: explicit request.nowMs on default wall-clock coordinator still enforces elapsed verifyGraceMs consistently
    const wallNow = Date.now();
    const mWall = makeSignedManifest({
      jobId: 'wall-explicit-nowms-grace',
      workloadKind: 'calib_stats',
      slotCount: 1,
      maxLeaseMs: 60,
      createdAtUnix: Math.floor(wallNow / 1000) - 5,
      expiresAtUnix: Math.floor(wallNow / 1000) + 3600,
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 4 },
    });
    const wallResults: boolean[] = [];
    for (const poll of [false, true]) {
      const cw = new ForgeCoordinator({
        verifyGraceMs: 40,
        onEvaluateSubmission: async (ctx) => {
          await new Promise((r) => setTimeout(r, 150));
          return {
            accepted: true,
            payoutReady: true,
            attestation: { jobId: `0x${'55'.repeat(32)}`, slotIndex: ctx.lease.slotIndex, expiry: Math.floor(wallNow / 1000) + 3600 },
          };
        },
      });
      const { jobHash: wh } = cw.registerJob(mWall);
      const t0 = Date.now();
      const lw = cw.claimSlot({ jobHash: wh, workerAnonId: 'w-wall', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'w-1', nowMs: t0 })!;
      const pSub = cw.submitArtifact({ leaseId: lw.leaseId, workerAnonId: 'w-wall', artifactBytes: new Uint8Array([1]), nowMs: t0 });
      if (poll) {
        await new Promise((r) => setTimeout(r, 120));
        cw.getJobProgress(wh);
      }
      const out = await pSub;
      wallResults.push(out.accepted);
      cw.destroy();
    }
    assert.deepEqual(wallResults, [false, false]);
  });

  it('enforces strong exception safety and bounded overflowStore in-place updates in InMemoryForgeReceiptStore', () => {
    const jobHash = 'a'.repeat(64);
    const makeRec = (
      id: string,
      status: ForgeLeaseReceiptRecord['status'],
      slotIndex: number,
      extra?: Partial<ForgeLeaseReceiptRecord>,
    ): ForgeLeaseReceiptRecord => ({
      leaseId: id,
      jobHash,
      slotIndex,
      roundIndex: 0,
      workerAnonId: `w-${slotIndex}`,
      status,
      payoutReady: status === 'attested',
      ...(status === 'attested' ? { attestation: { slotIndex, expiry: NOW_UNIX + 3600 } } : {}),
      expiresAtUnix: NOW_UNIX + 3600,
      ...extra,
    });

    // (a) delete() throwing on overflowStore.delete() leaves local attested/pending/ephemeral receipts intact
    const coldA = new Map<string, ForgeLeaseReceiptRecord>();
    let failDelA = false;
    const ovA: ForgeReceiptStore = {
      get: (id) => coldA.get(id),
      set: (id, rec) => { coldA.set(id, rec); },
      delete(id) {
        if (failDelA) throw new Error('overflow delete boom');
        return coldA.delete(id);
      },
    };
    const storeA = new InMemoryForgeReceiptStore({
      maxProtectedAttestedReceipts: 1,
      maxPendingReceipts: 1,
      maxNonAttestedReceipts: 1,
      overflowStore: ovA,
    });
    const attId = '11'.repeat(16);
    const pendId = '22'.repeat(16);
    const ephId = '33'.repeat(16);
    storeA.set(attId, makeRec(attId, 'attested', 0), NOW_UNIX);
    storeA.set(pendId, makeRec(pendId, 'pending', 1), NOW_UNIX);
    storeA.set(ephId, makeRec(ephId, 'rejected', 2), NOW_UNIX);
    failDelA = true;
    assert.throws(() => storeA.delete(attId), /overflow delete boom/);
    assert.throws(() => storeA.delete(pendId), /overflow delete boom/);
    assert.throws(() => storeA.delete(ephId), /overflow delete boom/);
    assert.equal(storeA.get(attId)?.status, 'attested');
    assert.equal(storeA.get(pendId)?.status, 'pending');
    assert.equal(storeA.get(ephId)?.status, 'rejected');

    // (b) set(pending/ephemeral) at capacity throwing on overflowStore.delete() does NOT evict oldest local receipt
    const pend2Id = '23'.repeat(16);
    const eph2Id = '34'.repeat(16);
    assert.throws(() => storeA.set(pend2Id, makeRec(pend2Id, 'pending', 3), NOW_UNIX), /overflow delete boom/);
    assert.equal(storeA.get(pendId)?.status, 'pending');
    assert.equal(storeA.get(pend2Id), undefined);
    assert.throws(() => storeA.set(eph2Id, makeRec(eph2Id, 'rejected', 4), NOW_UNIX), /overflow delete boom/);
    assert.equal(storeA.get(ephId)?.status, 'rejected');
    assert.equal(storeA.get(eph2Id), undefined);

    // (c) set(attested) at capacity throwing on overflowStore.delete() does NOT spill oldestId into overflowStore
    const att2Id = '12'.repeat(16);
    assert.throws(() => storeA.set(att2Id, makeRec(att2Id, 'attested', 5), NOW_UNIX), /overflow delete boom/);
    assert.equal(coldA.size, 0);
    assert.equal(storeA.get(attId)?.status, 'attested');
    assert.equal(storeA.get(att2Id), undefined);

    // (d) full bounded overflowStore (1 + 1): updating existing spilled receipt a1 succeeds without spurious CapacityExceeded,
    //     while a genuinely new 3rd key throws CapacityExceeded, and spill failure restores prevOverflow!
    const boundedOverflow = new InMemoryForgeReceiptStore({ maxProtectedAttestedReceipts: 1 });
    let failSpillSet = false;
    const wrappedBoundedOverflow: ForgeReceiptStore = {
      get: (id) => boundedOverflow.get(id),
      set(id, rec, now) {
        if (failSpillSet && id === a2Id) {
          failSpillSet = false;
          throw new Error('spill set boom');
        }
        boundedOverflow.set(id, rec, now);
      },
      delete: (id) => boundedOverflow.delete(id),
      getProtectedCapacity: (now) => boundedOverflow.getProtectedCapacity(now),
      get size() { return boundedOverflow.size; },
    };
    const tiered = new InMemoryForgeReceiptStore({
      maxProtectedAttestedReceipts: 1,
      overflowStore: wrappedBoundedOverflow,
    });
    const a1Id = 'a1'.repeat(16);
    const a2Id = 'a2'.repeat(16);
    const a3Id = 'a3'.repeat(16);
    tiered.set(a1Id, makeRec(a1Id, 'attested', 0, { reason: 'v1' }), NOW_UNIX);
    tiered.set(a2Id, makeRec(a2Id, 'attested', 1, { reason: 'v1' }), NOW_UNIX);
    // a1 is now in boundedOverflow (cap 1), a2 is in tiered local attested (cap 1)
    assert.equal(boundedOverflow.get(a1Id)?.reason, 'v1');

    // Spill failure when updating a1 restores prior a1 in overflowStore and keeps a2 local
    failSpillSet = true;
    assert.throws(() => tiered.set(a1Id, makeRec(a1Id, 'attested', 0, { reason: 'v2-fail' }), NOW_UNIX), /spill set boom/);
    assert.equal(boundedOverflow.get(a1Id)?.reason, 'v1');
    assert.equal(tiered.get(a1Id)?.reason, 'v1');
    assert.equal(tiered.get(a2Id)?.reason, 'v1');

    // Updating a1 succeeds without spurious CapacityExceeded: a1 moves local with v2, a2 spills into overflowStore
    tiered.set(a1Id, makeRec(a1Id, 'attested', 0, { reason: 'v2' }), NOW_UNIX);
    assert.equal(tiered.get(a1Id)?.reason, 'v2');
    assert.equal(boundedOverflow.get(a2Id)?.reason, 'v1');
    assert.equal(tiered.get(a2Id)?.reason, 'v1');

    // Inserting a genuinely new 3rd unexpired receipt still throws CapacityExceeded without losing a1 or a2
    assert.throws(
      () => tiered.set(a3Id, makeRec(a3Id, 'attested', 2), NOW_UNIX),
      (e: unknown) => e instanceof ForgeError && e.code === 'CapacityExceeded',
    );
    assert.equal(tiered.get(a1Id)?.reason, 'v2');
    assert.equal(tiered.get(a2Id)?.reason, 'v1');
    assert.equal(tiered.get(a3Id), undefined);
  });

  it('recovers lease and zeroizes checkpoints if now() throws in submitArtifact, snapshots critical-section clock atomically, and avoids dead leased slots or idemKey collisions', async () => {
    // 1. R2-P2-2: custom now() throwing during submitArtifact still exits verifying and zeroizes checkpoint weights
    let clockBoom = false;
    const publishedWeights = new Float32Array([1.5, 2.5, 3.5, 4.5]);
    let deferredAbortCalled = false;
    const mBoom = makeSignedManifest({
      jobId: 'clock-boom-job',
      workloadKind: 'disagg_train',
      slotCount: 1,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 4,
        innerSteps: 2,
        targetQuorum: 1,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
    });
    const coordBoom = new ForgeCoordinator({
      now: () => {
        if (clockBoom) throw new Error('monotonic clock unavailable');
        return NOW_MS;
      },
      onEvaluateSubmission: async (ctx) => {
        clockBoom = true;
        return {
          accepted: true,
          roundClosed: true,
          publishedCheckpoint: {
            jobHash: ctx.lease.jobHash,
            roundIndex: 1,
            checkpointSha256: computeCheckpointSha256(1, publishedWeights),
            totalParams: 4,
            weights: publishedWeights,
          },
          commit: (shouldCommit?: boolean) => {
            if (shouldCommit === false) deferredAbortCalled = true;
            return { accepted: false };
          },
        };
      },
    });
    const { jobHash: boomHash } = coordBoom.registerJob(mBoom, NOW_UNIX);
    const boomLease = coordBoom.claimSlot({
      jobHash: boomHash,
      workerAnonId: 'w-boom',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: 'boom-1',
    })!;
    await assert.rejects(
      () => coordBoom.submitArtifact({ leaseId: boomLease.leaseId, workerAnonId: 'w-boom', artifactBytes: new Uint8Array([1]) }),
      /monotonic clock unavailable/,
    );
    clockBoom = false;
    assert.equal(deferredAbortCalled, true);
    assert.deepEqual(Array.from(publishedWeights), [0, 0, 0, 0]);
    const boomProg = coordBoom.getJobProgress(boomHash, NOW_MS);
    assert.equal(boomProg.leased, 0);
    assert.equal(boomProg.open, 1);
    // Worker is not wedged and can claim again immediately
    assert.ok(coordBoom.claimSlot({
      jobHash: boomHash,
      workerAnonId: 'w-boom',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: 'boom-2',
    }));
    coordBoom.destroy();

    // 2. R2-P2-3: 1ms clock tick between postEvalNowMs and commit() isLeaseActiveForCommit() does not falsely reject honest worker
    let tickStep = 0;
    let commitSawActive: boolean | undefined;
    const mSnap = makeSignedManifest({
      jobId: 'atomic-clock-snap',
      workloadKind: 'calib_stats',
      slotCount: 1,
      maxLeaseMs: 500,
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 4 },
    });
    const coordSnap = new ForgeCoordinator({
      now: () => {
        tickStep++;
        // Call 1 (claimSlot) & Call 2 (submitArtifact start): NOW_MS
        if (tickStep <= 2) return NOW_MS;
        // Call 3 (postEvalNowMs right after onEvaluateSubmission): NOW_MS + 599 (1ms before 500 + 100 grace deadline)
        if (tickStep === 3) return NOW_MS + 599;
        // Any subsequent live now() call inside commit(): NOW_MS + 600 (at deadline!)
        return NOW_MS + 600;
      },
      verifyGraceMs: 100,
      maxWorkerFailures: 1,
      onEvaluateSubmission: async (ctx) => ({
        accepted: true,
        commit: (shouldCommit?: boolean) => {
          if (shouldCommit === false) return { accepted: false };
          commitSawActive = ctx.isLeaseActiveForCommit?.();
          if (!commitSawActive) {
            return { accepted: false, reason: 'Lease inactive during commit' };
          }
          return {
            accepted: true,
            payoutReady: true,
            attestation: { jobId: `0x${'66'.repeat(32)}`, slotIndex: ctx.lease.slotIndex, expiry: NOW_UNIX + 3600 },
          };
        },
      }),
    });
    const { jobHash: snapHash } = coordSnap.registerJob(mSnap, NOW_UNIX);
    const snapLease = coordSnap.claimSlot({
      jobHash: snapHash,
      workerAnonId: 'w-snap',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: 'snap-1',
    })!;
    const snapOut = await coordSnap.submitArtifact({
      leaseId: snapLease.leaseId,
      workerAnonId: 'w-snap',
      artifactBytes: new Uint8Array([1]),
    });
    assert.equal(commitSawActive, true);
    assert.equal(snapOut.accepted, true);
    assert.equal(snapOut.payoutReady, true);
    assert.equal(coordSnap.getWorkerReputation('w-snap').rejectedCount, 0);
    assert.equal(coordSnap.getJobProgress(snapHash, NOW_MS + 600).jobCompleted, true);
    coordSnap.destroy();

    // 3. R2-P2-4: Expired-job lease transitions set slot.state = 'cancelled' (leased: 0, open: 0 — never phantom leased: 1)
    let expClock = NOW_MS;
    const expUnix = NOW_UNIX + 10;
    const expMs = expUnix * 1000;
    const mExp = makeSignedManifest({
      jobId: 'expired-no-phantom-leased',
      workloadKind: 'calib_stats',
      slotCount: 4,
      maxLeaseMs: 60_000,
      expiresAtUnix: expUnix,
      slotSpec: { kind: 'calib_stats', shardCount: 4, hiddenDim: 2, sampleCount: 4 },
    });
    let releaseVer!: () => void;
    const verGate = new Promise<void>((r) => { releaseVer = r; });
    const coordExp = new ForgeCoordinator({
      now: () => expClock,
      verifyGraceMs: 5_000,
      onEvaluateSubmission: async () => {
        await verGate;
        return { accepted: false, nonPenalizing: true, reason: 'expired' };
      },
    });
    const { jobHash: expHash } = coordExp.registerJob(mExp, NOW_UNIX);
    const e0 = coordExp.claimSlot({ jobHash: expHash, workerAnonId: 'w-e0', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'e0' })!;
    const e1 = coordExp.claimSlot({ jobHash: expHash, workerAnonId: 'w-e1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'e1' })!;
    const e2 = coordExp.claimSlot({ jobHash: expHash, workerAnonId: 'w-e2', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'e2' })!;
    const e3 = coordExp.claimSlot({ jobHash: expHash, workerAnonId: 'w-e3', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'e3' })!;
    // e3 enters verifying before expiry
    const subE3 = coordExp.submitArtifact({ leaseId: e3.leaseId, workerAnonId: 'w-e3', artifactBytes: new Uint8Array([1]), nowMs: expClock });
    await new Promise((r) => setTimeout(r, 5));

    // Advance past job expiry (still inside verifyGraceMs for e3)
    expClock = expMs + 1_000;
    // e0 expires via heartbeatLease
    assert.throws(() => coordExp.heartbeatLease(e0.leaseId, 'w-e0', expClock), { code: 'LeaseExpired' });
    // e1 expires via pre-eval submitArtifact
    await assert.rejects(
      () => coordExp.submitArtifact({ leaseId: e1.leaseId, workerAnonId: 'w-e1', artifactBytes: new Uint8Array([1]), nowMs: expClock }),
      { code: 'LeaseExpired' },
    );
    // e2 expires via reclaimExpiredLeases (active expiry)
    assert.equal(coordExp.reclaimExpiredLeases(expClock), 1);
    // e3 finishes verifying and rejects post-expiry
    releaseVer();
    const outE3 = await subE3;
    assert.equal(outE3.accepted, false);

    const expProg = coordExp.getJobProgress(expHash, expClock);
    assert.equal(expProg.leased, 0);
    assert.equal(expProg.open, 0);
    assert.equal(expProg.completed, 0);
    coordExp.destroy();

    // 4. R2-P2-5: Colon-containing workerAnonId/claimRequestId cannot collide on idemKey across workers/jobs
    const coordIdem = new ForgeCoordinator({ now: () => NOW_MS });
    const { jobHash: h1 } = coordIdem.registerJob(makeSignedManifest({ jobId: 'idem-job-1', slotCount: 2 }), NOW_UNIX);
    const { jobHash: h2 } = coordIdem.registerJob(makeSignedManifest({ jobId: 'idem-job-2', slotCount: 2 }), NOW_UNIX);
    const leaseA = coordIdem.claimSlot({
      jobHash: h2,
      workerAnonId: 'worker-a',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: `${h1}:req`,
    })!;
    // Under a ':' delimiter, both requests would serialize to `worker-a:${h2}:${h1}:req`
    const leaseB = coordIdem.claimSlot({
      jobHash: h1,
      workerAnonId: `worker-a:${h2}`,
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: 'req',
    })!;
    assert.notEqual(leaseB.leaseId, leaseA.leaseId);
    assert.equal(leaseA.jobHash, h2);
    assert.equal(leaseA.workerAnonId, 'worker-a');
    assert.equal(leaseB.jobHash, h1);
    assert.equal(leaseB.workerAnonId, `worker-a:${h2}`);
    // True idempotent retry still returns the same active lease
    const leaseARetry = coordIdem.claimSlot({
      jobHash: h2,
      workerAnonId: 'worker-a',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: `${h1}:req`,
    })!;
    assert.equal(leaseARetry.leaseId, leaseA.leaseId);
    coordIdem.destroy();
  });

  it('expires orphaned pre-restart pending receipts when job advances rounds, rejects stranded pending receipts on unattested rejected round close, and honors selfReceipt over top-level outcome fallback', async () => {
    // 1. R2-P3-1: Orphaned pre-restart pending receipt expires immediately when re-registered job advances past rec.roundIndex
    const sharedStore = new InMemoryForgeReceiptStore();
    const multiRoundManifest = makeSignedManifest({
      jobId: 'r2-p3-1-round-advance',
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.9,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      createdAtUnix: NOW_UNIX - 10,
      expiresAtUnix: NOW_UNIX + 3600,
    });
    const c1 = new ForgeCoordinator({
      now: () => NOW_MS,
      receiptStore: sharedStore,
      onEvaluateSubmission: () => ({ accepted: true, roundClosed: false, payoutReady: false }),
    });
    const { jobHash } = c1.registerJob(multiRoundManifest, NOW_UNIX);
    const lOrphan = c1.claimSlot({
      jobHash,
      workerAnonId: 'w-orphan',
      backend: 'cuda',
      freeMemMib: 8192,
      claimRequestId: 'orph-1',
    })!;
    await c1.submitArtifact({ leaseId: lOrphan.leaseId, workerAnonId: 'w-orphan', artifactBytes: new Uint8Array([1]), nowMs: NOW_MS });
    assert.equal(c1.getLeaseReceipt(lOrphan.leaseId, 'w-orphan', NOW_MS).status, 'pending');
    c1.destroy();

    // Restart with same receiptStore and re-register manifest (still well before expiresAtUnix)
    let r2Subs = 0;
    const c2 = new ForgeCoordinator({
      now: () => NOW_MS,
      receiptStore: sharedStore,
      onEvaluateSubmission: () => {
        r2Subs++;
        return r2Subs < 2
          ? { accepted: true, roundClosed: false, payoutReady: false }
          : { accepted: true, roundClosed: true, nextRound: 1, payoutReady: false };
      },
    });
    c2.registerJob(multiRoundManifest, NOW_UNIX);
    // While still on round 0, orphaned receipt is not yet expired
    assert.equal(c2.getLeaseReceipt(lOrphan.leaseId, 'w-orphan', NOW_MS).status, 'pending');
    // Close round 0 -> job advances to round 1 (not completed, not expired)
    const lNew1 = c2.claimSlot({ jobHash, workerAnonId: 'w-n1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'n-1' })!;
    const lNew2 = c2.claimSlot({ jobHash, workerAnonId: 'w-n2', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'n-2' })!;
    await c2.submitArtifact({ leaseId: lNew1.leaseId, workerAnonId: 'w-n1', artifactBytes: new Uint8Array([1]), nowMs: NOW_MS });
    const closeRes = await c2.submitArtifact({ leaseId: lNew2.leaseId, workerAnonId: 'w-n2', artifactBytes: new Uint8Array([2]), nowMs: NOW_MS });
    assert.equal(closeRes.roundClosed, true);
    assert.equal(closeRes.nextRound, 1);
    assert.equal(c2.getJobProgress(jobHash, NOW_MS).jobCompleted, false);
    // Orphaned round-0 pending receipt expires immediately on read because job.currentRound (1) > rec.roundIndex (0)!
    const orphanAfterAdvance = c2.getLeaseReceipt(lOrphan.leaseId, 'w-orphan', NOW_MS);
    assert.equal(orphanAfterAdvance.status, 'expired');
    assert.equal(orphanAfterAdvance.payoutReady, false);
    c2.destroy();

    // 2. R2-P3-2: !outcome.accepted && outcome.roundClosed === true without roundReceipts rejects pending round receipts
    let p32Step = 0;
    const c32 = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: () => {
        p32Step++;
        if (p32Step === 1) return { accepted: true, roundClosed: false, payoutReady: false };
        return { accepted: false, roundClosed: true, nextRound: 1, reason: 'Round closed without attestation' };
      },
    });
    const { jobHash: h32 } = c32.registerJob(multiRoundManifest, NOW_UNIX);
    const p1 = c32.claimSlot({ jobHash: h32, workerAnonId: 'w-p1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'p1' })!;
    const p2 = c32.claimSlot({ jobHash: h32, workerAnonId: 'w-p2', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'p2' })!;
    await c32.submitArtifact({ leaseId: p1.leaseId, workerAnonId: 'w-p1', artifactBytes: new Uint8Array([1]), nowMs: NOW_MS });
    assert.equal(c32.getLeaseReceipt(p1.leaseId, 'w-p1', NOW_MS).status, 'pending');
    const rejClose = await c32.submitArtifact({ leaseId: p2.leaseId, workerAnonId: 'w-p2', artifactBytes: new Uint8Array([2]), nowMs: NOW_MS });
    assert.equal(rejClose.accepted, false);
    assert.equal(rejClose.roundClosed, true);
    const p1After = c32.getLeaseReceipt(p1.leaseId, 'w-p1', NOW_MS);
    assert.equal(p1After.status, 'rejected');
    assert.equal(p1After.payoutReady, false);
    assert.equal(p1After.reason, 'Round closed without attestation');
    c32.destroy();

    // 3. R2-P3-3: selfReceipt present with undefined attestation & payoutReady: false MUST NOT fall back to top-level outcome
    let firstLeaseId = '';
    const c33 = new ForgeCoordinator({
      now: () => NOW_MS,
      onEvaluateSubmission: (ctx) => {
        if (!firstLeaseId) {
          firstLeaseId = ctx.lease.leaseId;
          return { accepted: true, roundClosed: false, payoutReady: false };
        }
        return {
          accepted: true,
          roundClosed: true,
          nextRound: 1,
          // Top-level carries another participant's attestation & payoutReady: true
          payoutReady: true,
          attestation: { jobId: `0x${'88'.repeat(32)}`, slotIndex: 0, expiry: NOW_UNIX + 3600 },
          roundReceipts: [
            {
              leaseId: firstLeaseId,
              workerAnonId: 'w-s1',
              slotIndex: 0,
              roundIndex: 0,
              accepted: true,
              payoutReady: true,
              attestation: { jobId: `0x${'88'.repeat(32)}`, slotIndex: 0, expiry: NOW_UNIX + 3600 },
            },
            {
              leaseId: ctx.lease.leaseId,
              workerAnonId: ctx.lease.workerAnonId,
              slotIndex: ctx.lease.slotIndex,
              roundIndex: 0,
              accepted: true,
              payoutReady: false,
              attestation: undefined,
            },
          ],
        };
      },
    });
    const { jobHash: h33 } = c33.registerJob(multiRoundManifest, NOW_UNIX);
    const s1 = c33.claimSlot({ jobHash: h33, workerAnonId: 'w-s1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 's1' })!;
    const s2 = c33.claimSlot({ jobHash: h33, workerAnonId: 'w-s2', backend: 'cuda', freeMemMib: 8192, claimRequestId: 's2' })!;
    await c33.submitArtifact({ leaseId: s1.leaseId, workerAnonId: 'w-s1', artifactBytes: new Uint8Array([1]), nowMs: NOW_MS });
    const s2Out = await c33.submitArtifact({ leaseId: s2.leaseId, workerAnonId: 'w-s2', artifactBytes: new Uint8Array([2]), nowMs: NOW_MS });
    assert.equal(s2Out.accepted, true);
    assert.equal(s2Out.attestation, undefined);
    assert.equal(s2Out.payoutReady, false);
    const s2Rec = c33.getLeaseReceipt(s2.leaseId, 'w-s2', NOW_MS);
    assert.equal(s2Rec.status, 'accepted_unattested');
    assert.equal(s2Rec.payoutReady, false);
    assert.equal(s2Rec.attestation, undefined);
    assert.equal(s2Rec.expiresAtUnix, multiRoundManifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC);
    c33.destroy();
  });

  it('P1-17: enforces distinct RSA keypairs per (tierId, epoch) scope in ForgeSybilGuard and rejects cross-scope forgery', () => {
    const keyTierAEpoch7 = generateVoucherIssuerKeys(2048);
    const keyTierAEpoch8 = generateVoucherIssuerKeys(2048);
    const keyTierBEpoch7 = generateVoucherIssuerKeys(2048);

    // 1. Reusing the same RSA key across 2 epochs MUST fail closed with InvalidConfig
    assert.throws(
      () => new ForgeSybilGuard({
        voucherScopedKeys: [
          { tierId: 'forge-worker', epoch: 7, publicKey: keyTierAEpoch7.publicKey },
          { tierId: 'forge-worker', epoch: 8, publicKey: keyTierAEpoch7.publicKey },
        ],
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );

    // 2. Reusing the same RSA key across 2 tiers MUST fail closed with InvalidConfig
    assert.throws(
      () => new ForgeSybilGuard({
        voucherScopedKeys: [
          { tierId: 'forge-worker', epoch: 7, publicKey: keyTierAEpoch7.publicKey },
          { tierId: 'forge-pro', epoch: 7, publicKey: keyTierAEpoch7.publicKey },
        ],
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );

    // 3. Duplicate (tierId, epoch) scope, empty array, or mixing legacy + scoped MUST fail closed
    assert.throws(
      () => new ForgeSybilGuard({
        voucherScopedKeys: [
          { tierId: 'forge-worker', epoch: 7, publicKey: keyTierAEpoch7.publicKey },
          { tierId: 'forge-worker', epoch: 7, publicKey: keyTierAEpoch8.publicKey },
        ],
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );
    assert.throws(
      () => new ForgeSybilGuard({ voucherScopedKeys: [] }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );
    assert.throws(
      () => new ForgeSybilGuard({
        voucherScopedKeys: [{ tierId: 'forge-worker', epoch: 7, publicKey: keyTierAEpoch7.publicKey }],
        voucherIssuerPubKey: keyTierAEpoch8.publicKey,
        voucherExpectedTierId: 'forge-worker',
        voucherCurrentEpoch: 7,
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );

    // 4. Legacy single voucherIssuerPubKey rejected for multi-epoch ranges or missing pinned tier/epoch
    assert.throws(
      () => new ForgeCoordinator({
        voucherIssuerPubKey: keyTierAEpoch7.publicKey,
        voucherExpectedTierId: 'forge-worker',
        voucherMinEpoch: 7,
        voucherMaxEpoch: 8,
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );
    assert.throws(
      () => new ForgeCoordinator({
        voucherIssuerPubKey: keyTierAEpoch7.publicKey,
        voucherCurrentEpoch: 7,
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );
    assert.throws(
      () => new ForgeCoordinator({
        voucherIssuerPubKey: keyTierAEpoch7.publicKey,
        voucherExpectedTierId: 'forge-worker',
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );

    // 5. Distinct per-(tierId, epoch) voucherScopedKeys work cleanly across epochs and tiers
    const spentStore = new SpentVoucherStore({ maxEntries: 10 });
    const coord = new ForgeCoordinator({
      now: () => NOW_MS,
      spentVoucherStore: spentStore,
      voucherScopedKeys: [
        { tierId: 'forge-worker', epoch: 7, publicKey: keyTierAEpoch7.publicKey },
        { tierId: 'forge-worker', epoch: 8, publicKey: keyTierAEpoch8.publicKey },
        { tierId: 'forge-pro', epoch: 7, publicKey: keyTierBEpoch7.publicKey },
      ],
    });
    const { jobHash } = coord.registerJob(makeSignedManifest({ slotCount: 4 }), NOW_UNIX);

    const mint = (kp: ReturnType<typeof generateVoucherIssuerKeys>, tierId: string, epoch: number) => {
      const req = createBlindedVoucherRequest(kp.publicKey, tierId, epoch);
      const sig = signBlindedVoucher(kp.privateKey, req.blinded);
      const v = unblindVoucherSignature(req.state, sig);
      req.state.zeroize();
      return v;
    };

    const vA7 = mint(keyTierAEpoch7, 'forge-worker', 7);
    const vA8 = mint(keyTierAEpoch8, 'forge-worker', 8);
    const vB7 = mint(keyTierBEpoch7, 'forge-pro', 7);

    assert.ok(coord.claimSlot({ jobHash, workerAnonId: 'w-sc-1', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'sc-1', voucher: vA7 }));
    assert.ok(coord.claimSlot({ jobHash, workerAnonId: 'w-sc-2', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'sc-2', voucher: vA8 }));
    assert.ok(coord.claimSlot({ jobHash, workerAnonId: 'w-sc-3', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'sc-3', voucher: vB7 }));

    // 6. Cross-epoch forgery (signed by epoch-7 key, claiming epoch-8) MUST be rejected
    const crossEpochForgery = mint(keyTierAEpoch7, 'forge-worker', 8);
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-sc-4', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'sc-4', voucher: crossEpochForgery }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'SybilCheckFailed',
    );

    // 7. Cross-tier forgery (signed by worker-tier key, claiming pro-tier) MUST be rejected
    const crossTierForgery = mint(keyTierAEpoch7, 'forge-pro', 7);
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-sc-5', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'sc-5', voucher: crossTierForgery }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'SybilCheckFailed',
    );

    // 8. Unregistered scope MUST be rejected
    const unregEpoch = mint(keyTierAEpoch8, 'forge-worker', 9);
    assert.throws(
      () => coord.claimSlot({ jobHash, workerAnonId: 'w-sc-6', backend: 'cuda', freeMemMib: 16384, claimRequestId: 'sc-6', voucher: unregEpoch }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'SybilCheckFailed',
    );

    coord.destroy();
  });

  it('P3-1: rejects all-zero powSecret in ForgeSybilGuard and ForgeCoordinator with InvalidConfig', () => {
    assert.throws(
      () => new ForgeSybilGuard({ powSecret: new Uint8Array(32) }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );
    assert.throws(
      () => new ForgeCoordinator({ powSecret: new Uint8Array(32) }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
    );
  });
});
