import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import {
  ZeroLogLogger,
  generateWitnessKeyPair,
  verifyWitnessReceipt,
} from '@tensorfold/core';
import {
  createBlindedVoucherRequest,
  generateVoucherIssuerKeys,
  signBlindedVoucher,
  unblindVoucherSignature,
} from '@tensorfold/privacy';
import { unpackForgeArtifact } from '../src/artifact-format.js';
import { runForgeCli } from '../src/cli.js';
import { ForgeCoordinator, ForgeCoordinatorError } from '../src/coordinator.js';
import { ForgeTransportError } from '../src/http-transport-io.js';
import { decodePseudoGradient } from '../src/grad-codec.js';
import { computeForgeManifestHash, formatForgeMagnet, signForgeManifest, type ForgeJobManifest } from '../src/manifest.js';
import { ForgePreemptionGate } from '../src/preemption.js';
import { ForgeError, type ForgeBackendKind, type ForgeWorkloadKind } from '../src/types.js';
import { ForgeVerifier } from '../src/verifier.js';
import {
  ForgeWorkerDaemon,
  computeForgeWitnessBindingHex,
  createLocalForgeClient,
  createReferenceForgeExecutor,
  deriveWorkerAnonId,
  type ForgeWorkerClient,
} from '../src/worker.js';

const NOW_UNIX = Math.floor(Date.now() / 1000);
const ESCROW = '0x1111111111111111111111111111111111111111';
const STEALTH_PAYOUT = '0x9999999999999999999999999999999999999999';

function makeWorkloadManifest(workloadKind: ForgeWorkloadKind, allowedBackends: readonly ForgeBackendKind[] = ['mlx_tf', 'cuda', 'vulkan_tf']): ForgeJobManifest {
  const sponsor = generateWitnessKeyPair();
  const slotSpec: ForgeJobManifest['slotSpec'] =
    workloadKind === 'quant_slice'
      ? { kind: 'quant_slice', layerStart: 0, layerEnd: 7, expertsPerLayer: 4, targetBitWidths: [4] }
      : workloadKind === 'calib_stats'
        ? { kind: 'calib_stats', shardCount: 4, hiddenDim: 64, sampleCount: 16 }
        : workloadKind === 'disagg_train'
          ? {
              kind: 'disagg_train', totalParams: 256, innerSteps: 4, targetQuorum: 1,
              overcommitExtra: 1, outerLr: 0.5, outerMomentum: 0.9, maxRounds: 2,
              byzantineMode: 'trimmed_mean', maxByzantineFraction: 0.25,
            }
          : { kind: 'synthetic_batch', batchCount: 2, promptsPerBatch: 4, maxTokensPerPrompt: 16, seedPrefixHex: 'deadbeef' };

  return signForgeManifest(
    {
      version: 1,
      jobId: `job-${workloadKind}`,
      modelId: 'Qwen/Qwen3-30B-A3B',
      modelCommitSha: 'a'.repeat(40),
      weightsMerkleRoot: 'b'.repeat(64),
      workloadKind,
      slotCount: 3,
      slotSpec,
      bountyPerSlotUsdc: 500_000n,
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
      allowedBackends,
      minFreeMemMib: 4096,
      sponsorPubKeyHex: sponsor.publicKeyHex,
      createdAtUnix: NOW_UNIX - 60,
      expiresAtUnix: NOW_UNIX + 3600,
    },
    sponsor,
  );
}

describe('ForgeWorkerDaemon and reference executors', () => {
  it('executes all 4 workloads across mlx_tf, cuda, and vulkan_tf with valid P-256 witness receipts', async () => {
    const cases: Array<[ForgeWorkloadKind, ForgeBackendKind]> = [
      ['quant_slice', 'mlx_tf'],
      ['calib_stats', 'cuda'],
      ['disagg_train', 'vulkan_tf'],
      ['synthetic_batch', 'mlx_tf'],
    ];

    for (const [kind, backend] of cases) {
      let capturedBytes: Uint8Array | null = null;
      const coord = new ForgeCoordinator({
        onEvaluateSubmission: (ctx) => {
          capturedBytes = ctx.artifactBytes.slice();
          const unpacked = unpackForgeArtifact(ctx.artifactBytes);
          const h = unpacked.header;
          const bindingHex = computeForgeWitnessBindingHex(h);
          const sigOk = verifyWitnessReceipt(h.witnessSigningPubKeyHex, h.witnessReceiptSigHex, {
            witnessHex: h.witnessDigestHex,
            bindingHex,
            promptTokens: h.promptTokens,
            completionTokens: h.completionTokens,
            topkLogitSha256: h.topkLogitSha256,
            instanceHex: h.witnessInstanceHex,
            epoch: h.witnessEpoch,
          });
          assert.equal(sigOk, true, `P-256 witness signature must verify for ${kind}/${backend}`);
          return { accepted: true };
        },
      });
      const { jobHash } = coord.registerJob(makeWorkloadManifest(kind));
      const worker = new ForgeWorkerDaemon({
        backend,
        payoutAddress: STEALTH_PAYOUT,
        client: createLocalForgeClient(coord),
        allowSimulatedExecutor: true,
        logger: new ZeroLogLogger({ service: 'worker-test', onForbiddenKey: 'throw', sink: () => {} }),
      });

      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'submitted');
      if (res.status === 'submitted') {
        assert.equal(res.outcome.accepted, true);
      }
      assert.ok(capturedBytes);
      const unpacked = unpackForgeArtifact(capturedBytes!);
      assert.equal(unpacked.header.backend, backend);
      assert.equal(unpacked.header.workloadKind, kind);
      assert.equal(unpacked.header.workerAnonId, worker.workerAnonId);
      assert.equal(unpacked.header.workerPayoutAddress, STEALTH_PAYOUT);
      if (kind === 'disagg_train') {
        const gradTensor = unpacked.tensors.find((t) => t.name === 'grad_frame');
        assert.ok(gradTensor);
        const decoded = decodePseudoGradient(gradTensor.data);
        assert.equal(decoded.totalParams, 256);
        assert.equal(decoded.innerSteps, 4);
      }
    }
  });

  it('strictly decouples ephemeral P-256 workerAnonId from stealth EVM payoutAddress', async () => {
    const coord = new ForgeCoordinator();
    const { jobHash } = coord.registerJob(makeWorkloadManifest('quant_slice'));
    const claimPayloads: string[] = [];
    const baseClient = createLocalForgeClient(coord);
    const spyingClient = {
      ...baseClient,
      async claimSlot(req: Parameters<typeof baseClient.claimSlot>[0]) {
        claimPayloads.push(JSON.stringify(req));
        return baseClient.claimSlot(req);
      },
    };

    const w1 = new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: STEALTH_PAYOUT, client: spyingClient, allowSimulatedExecutor: true });
    const w2 = new ForgeWorkerDaemon({ backend: 'cuda', payoutAddress: STEALTH_PAYOUT, client: spyingClient, allowSimulatedExecutor: true });

    const expectedAnon1 = createHash('sha256').update(w1.witnessKeyPair.publicKeyBytes).digest('hex').slice(0, 32);
    assert.equal(w1.workerAnonId, expectedAnon1);
    assert.equal(deriveWorkerAnonId(w1.witnessKeyPair.publicKeyBytes), w1.workerAnonId);
    assert.notEqual(w1.workerAnonId, w2.workerAnonId);
    assert.notEqual(w1.workerAnonId.toLowerCase(), STEALTH_PAYOUT.toLowerCase());

    await w1.runOnce(jobHash);
    assert.equal(claimPayloads.length, 1);
    assert.equal(claimPayloads[0]!.includes(STEALTH_PAYOUT.slice(2)), false);

    assert.throws(
      () => new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: `0x${'0'.repeat(40)}`, client: baseClient, allowSimulatedExecutor: true }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
  });

  it('aborts active execution and releases lease in <500ms on cooperative Eco preemption', async () => {
    const coord = new ForgeCoordinator();
    const { jobHash } = coord.registerJob(makeWorkloadManifest('quant_slice'));
    let pauseActive = false;
    const gate = new ForgePreemptionGate({
      initialSignals: { totalMemMib: 65_536, activeMemMib: 8192, jobBudgetMib: 4096, activeInferenceCount: 0, thermalState: 'nominal' },
      pauseFilePath: '/virtual/pause',
      checkPauseFile: () => pauseActive,
    });

    // Pre-claim refusal when pause file is active
    pauseActive = true;
    const blockedWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: createLocalForgeClient(coord),
      preemptionGate: gate,
      allowSimulatedExecutor: true,
    });
    const blocked = await blockedWorker.runOnce(jobHash);
    assert.equal(blocked.status, 'preempted');
    if (blocked.status === 'preempted') assert.equal(blocked.reason, 'pause_file');
    assert.equal(coord.getJobProgress(jobHash).leased, 0);

    // Mid-execution preemption triggered by local inference starting
    pauseActive = false;
    let triggerTime = 0;
    const slowExecutor = createReferenceForgeExecutor('mlx_tf', {
      steps: 40,
      stepDelayMs: 30,
      onStep: (step) => {
        if (step === 2) {
          triggerTime = Date.now();
          gate.updateSignals({ activeInferenceCount: 1 });
        }
      },
    });
    const worker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: createLocalForgeClient(coord),
      preemptionGate: gate,
      executor: slowExecutor,
      allowSimulatedExecutor: true,
      pollIntervalMs: 25,
    });

    const result = await worker.runOnce(jobHash);
    const elapsedMs = Date.now() - triggerTime;
    assert.equal(result.status, 'preempted');
    if (result.status === 'preempted') {
      assert.equal(result.reason, 'inference_active');
      assert.equal(result.released, true);
    }
    assert.ok(elapsedMs < 500, `Expected preemption abort + release in <500ms, got ${elapsedMs}ms`);

    // Slot 0 was immediately returned to open and can be claimed by a CUDA peer
    const prog = coord.getJobProgress(jobHash);
    assert.equal(prog.open, 3);
    assert.equal(prog.leased, 0);
    const peer = new ForgeWorkerDaemon({ backend: 'cuda', payoutAddress: STEALTH_PAYOUT, client: createLocalForgeClient(coord), allowSimulatedExecutor: true });
    const peerRes = await peer.runOnce(jobHash);
    assert.equal(peerRes.status, 'submitted');
    if (peerRes.status === 'submitted') assert.equal(peerRes.slotIndex, 0);
  });

  it('auto-solves Hashcash PoW challenges and zeroizes artifact buffers after submission', async () => {
    const coord = new ForgeCoordinator({ powSecret: new Uint8Array(32).fill(7), powDifficultyBits: 4 });
    const { jobHash } = coord.registerJob(makeWorkloadManifest('quant_slice'));
    const captured: Uint8Array[] = [];
    const baseExec = createReferenceForgeExecutor('vulkan_tf');
    const trackingExec = {
      backend: 'vulkan_tf' as const,
      async executeSlot(ctx: Parameters<typeof baseExec.executeSlot>[0]) {
        const out = await baseExec.executeSlot(ctx);
        captured.push(out.artifactBytes);
        return out;
      },
    };
    const worker = new ForgeWorkerDaemon({
      backend: 'vulkan_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: createLocalForgeClient(coord),
      executor: trackingExec,
    });
    const res = await worker.runOnce(jobHash);
    assert.equal(res.status, 'submitted');
    assert.equal(captured.length, 1);
    assert.equal(captured[0]!.every((b) => b === 0), true, 'Transient artifactBytes must be zeroized in finally');
  });

  it('skips expired/full manifests without starvation, guards concurrent runOnce, zeroizes vouchers, validates executor/worker bounds, and passes signals', async () => {
    const baseCoord = new ForgeCoordinator();
    const expiredManifest = makeWorkloadManifest('quant_slice');
    const expSponsor = generateWitnessKeyPair();
    const trueExpired = signForgeManifest({
      ...expiredManifest,
      jobId: 'job-expired-2',
      sponsorPubKeyHex: expSponsor.publicKeyHex,
      createdAtUnix: NOW_UNIX - 7200,
      expiresAtUnix: NOW_UNIX - 10,
    }, expSponsor);

    const fullManifest = makeWorkloadManifest('calib_stats');
    const fullHash = computeForgeManifestHash(fullManifest);
    const activeManifest = makeWorkloadManifest('synthetic_batch');
    const { jobHash: activeHash } = baseCoord.registerJob(activeManifest);
    const baseClient = createLocalForgeClient(baseCoord);

    const signalsSeen = { submit: false, heartbeat: false, release: false };
    let claimCount = 0;
    const mixedClient: ForgeWorkerClient = {
      async listManifests() { return [trueExpired, fullManifest, activeManifest]; },
      async claimSlot(req, sig) {
        claimCount++;
        if (req.jobHash === fullHash) throw new ForgeCoordinatorError('JobCompleted', 'Done');
        return baseClient.claimSlot(req, sig);
      },
      async heartbeatLease(id, wid, sig) {
        signalsSeen.heartbeat = sig instanceof AbortSignal;
        return baseClient.heartbeatLease(id, wid, sig);
      },
      async releaseLease(id, wid, sig) {
        signalsSeen.release = sig instanceof AbortSignal;
        return baseClient.releaseLease(id, wid, sig);
      },
      async submitArtifact(id, wid, bytes, sig) {
        signalsSeen.submit = sig === undefined || sig instanceof AbortSignal;
        return baseClient.submitArtifact(id, wid, bytes, sig);
      },
    };

    // Voucher token must be zeroized in finally after claim attempt
    const issuer = generateVoucherIssuerKeys(2048);
    const vReq = createBlindedVoucherRequest(issuer.publicKey, 'forge-worker', 1);
    const voucher = unblindVoucherSignature(vReq.state, signBlindedVoucher(issuer.privateKey, vReq.blinded));
    vReq.state.zeroize();
    assert.equal(voucher.token.some((b) => b !== 0), true);

    const worker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: mixedClient,
      getVoucher: () => voucher,
      allowSimulatedExecutor: true,
    });
    const res = await worker.runOnce();
    assert.equal(res.status, 'submitted');
    if (res.status === 'submitted') assert.equal(res.jobHash, activeHash);
    assert.equal(claimCount, 2, 'Expired manifest skipped before claim; completed manifest skipped to active manifest');
    assert.equal(voucher.token.every((b) => b === 0), true, 'Voucher token must be zeroized after claim');

    // Constructor validation on worker and executor
    assert.throws(() => new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: STEALTH_PAYOUT, client: baseClient, allowSimulatedExecutor: true, witnessEpoch: -1 }), ForgeError);
    assert.throws(() => new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: STEALTH_PAYOUT, client: baseClient, allowSimulatedExecutor: true, heartbeatIntervalMs: 5 }), ForgeError);
    assert.throws(() => new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: STEALTH_PAYOUT, client: baseClient, allowSimulatedExecutor: true, idleBackoffMs: 0 }), ForgeError);
    assert.throws(() => createReferenceForgeExecutor('mlx_tf', { steps: 0 }), ForgeError);
    assert.throws(() => createReferenceForgeExecutor('mlx_tf', { stepDelayMs: -1 }), ForgeError);

    // Concurrent runOnce() is rejected cleanly + stop() aborts active execution and forwards release signal
    const slowCoord = new ForgeCoordinator();
    const { jobHash: slowHash } = slowCoord.registerJob(makeWorkloadManifest('quant_slice'));
    const slowBase = createLocalForgeClient(slowCoord);
    const slowClient: ForgeWorkerClient = {
      ...slowBase,
      async heartbeatLease(id, wid, sig) { signalsSeen.heartbeat = sig instanceof AbortSignal; return slowBase.heartbeatLease(id, wid, sig); },
      async releaseLease(id, wid, sig) { signalsSeen.release = sig instanceof AbortSignal; return slowBase.releaseLease(id, wid, sig); },
      async submitArtifact(id, wid, bytes, sig) { signalsSeen.submit = sig instanceof AbortSignal; return slowBase.submitArtifact(id, wid, bytes, sig); },
    };
    const slowWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: slowClient,
      heartbeatIntervalMs: 15,
      executor: createReferenceForgeExecutor('mlx_tf', { steps: 30, stepDelayMs: 20 }),
      allowSimulatedExecutor: true,
    });
    const p1 = slowWorker.runOnce(slowHash);
    await new Promise((r) => setTimeout(r, 40));
    const concurrent = await slowWorker.runOnce(slowHash);
    assert.equal(concurrent.status, 'error');
    slowWorker.stop();
    const p1Res = await p1;
    assert.equal(p1Res.status, 'preempted');
    assert.equal(signalsSeen.heartbeat, true);
    assert.equal(signalsSeen.release, true);

    // Reference executors reject oversized hiddenDim / totalParams instead of silently clamping
    const kp = generateWitnessKeyPair();
    const bigCalib = signForgeManifest({
      ...makeWorkloadManifest('calib_stats'),
      sponsorPubKeyHex: kp.publicKeyHex,
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 256, sampleCount: 8 },
    }, kp);
    const bigTrain = signForgeManifest({
      ...makeWorkloadManifest('disagg_train'),
      sponsorPubKeyHex: kp.publicKeyHex,
      slotSpec: {
        kind: 'disagg_train', totalParams: 70_000, innerSteps: 2, targetQuorum: 1,
        overcommitExtra: 0, outerLr: 0.5, outerMomentum: 0.5, maxRounds: 1,
        byzantineMode: 'trimmed_mean', maxByzantineFraction: 0.25,
      },
    }, kp);
    const exec = createReferenceForgeExecutor('mlx_tf');
    const dummyLease = (m: ForgeJobManifest) => ({
      leaseId: 'a'.repeat(32), jobHash: computeForgeManifestHash(m), slotIndex: 0, roundIndex: 0,
      workloadKind: m.workloadKind, workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes),
      leasedAtMs: Date.now(), expiresAtMs: Date.now() + 60_000, maxDeadlineMs: Date.now() + 60_000,
    });
    await assert.rejects(
      () => exec.executeSlot({
        manifest: bigCalib, lease: dummyLease(bigCalib), backend: 'mlx_tf',
        workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes), payoutAddress: STEALTH_PAYOUT,
        witnessKeyPair: kp, witnessInstanceHex: 'a'.repeat(32), witnessEpoch: 1,
        signal: new AbortController().signal, effectiveMemBudgetMib: 16_384,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    await assert.rejects(
      () => exec.executeSlot({
        manifest: bigTrain, lease: dummyLease(bigTrain), backend: 'mlx_tf',
        workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes), payoutAddress: STEALTH_PAYOUT,
        witnessKeyPair: kp, witnessInstanceHex: 'a'.repeat(32), witnessEpoch: 1,
        signal: new AbortController().signal, effectiveMemBudgetMib: 16_384,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // runQuantSlice output passes ForgeVerifier Gate 1 + Gate 2 (4-bit qweight bounds + dequant reconstruction)
    const qManifest = signForgeManifest({
      ...makeWorkloadManifest('quant_slice'),
      sponsorPubKeyHex: kp.publicKeyHex,
      verificationPolicy: { maxPlainErr: 0.5, requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    }, kp);
    const qOut = await exec.executeSlot({
      manifest: qManifest, lease: dummyLease(qManifest), backend: 'mlx_tf',
      workerAnonId: deriveWorkerAnonId(kp.publicKeyBytes), payoutAddress: STEALTH_PAYOUT,
      witnessKeyPair: kp, witnessInstanceHex: 'b'.repeat(32), witnessEpoch: 1,
      signal: new AbortController().signal, effectiveMemBudgetMib: 16_384,
    });
    const unpackedQ = unpackForgeArtifact(qOut.artifactBytes);
    const wBytes = unpackedQ.tensors.find((t) => t.name === 'weights')!.data;
    const refWeights = new Float32Array(wBytes.buffer, wBytes.byteOffset, wBytes.byteLength / 4).slice();
    const verifier = new ForgeVerifier({
      manifest: qManifest,
      verifierSigner: generateWitnessKeyPair(),
      escrowJobIdBytes32: `0x${'22'.repeat(32)}`,
    });
    const qVerifyRes = await verifier.verifyArtifact(qOut.artifactBytes, {
      quantSlice: { refWeights, shape: [8, 32] },
    });
    assert.equal(qVerifyRes.ok, true);
  });

  it('bounds PoW difficulty/iterations to block event-loop freeze DoS and clamps malicious lease heartbeat intervals', async () => {
    const coord = new ForgeCoordinator();
    const manifest = makeWorkloadManifest('quant_slice');
    const { jobHash } = coord.registerJob(manifest);
    const baseClient = createLocalForgeClient(coord);

    // 1. P2-1: Malicious coordinator issuing difficultyBits=28 (> default 20) fails immediately without freezing event loop!
    const highDiffClient: ForgeWorkerClient = {
      ...baseClient,
      async getPowChallenge() {
        return {
          nonce: 'a'.repeat(32),
          resource: 'antseed-forge:claim',
          difficultyBits: 28,
          expiresAt: Date.now() + 60_000,
          mac: 'b'.repeat(64),
        };
      },
    };
    const guardedWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: highDiffClient,
      allowSimulatedExecutor: true,
    });
    const t0 = Date.now();
    await assert.rejects(
      () => guardedWorker.runOnce(jobHash),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.ok(Date.now() - t0 < 250, 'Excessive PoW difficulty must reject promptly without freezing');

    // P2-1: Abortable chunked PoW yields to event loop and honors preemption deterministically mid-solve!
    let evalCalls = 0;
    const gate = new ForgePreemptionGate({
      readSignals: () => {
        evalCalls++;
        return {
          totalMemMib: 65_536,
          activeMemMib: 4_096,
          jobBudgetMib: 4_096,
          activeInferenceCount: evalCalls >= 3 ? 1 : 0,
        };
      },
    });
    const slowPowClient: ForgeWorkerClient = {
      ...baseClient,
      async getPowChallenge() {
        return {
          nonce: 'c'.repeat(32),
          resource: 'antseed-forge:claim',
          difficultyBits: 24, // guaranteed unsolved in first 16,384-iteration chunk -> yields and checks gate on chunk 2
          expiresAt: Date.now() + 60_000,
          mac: 'd'.repeat(64),
        };
      },
    };
    const abortableWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: slowPowClient,
      preemptionGate: gate,
      allowSimulatedExecutor: true,
      maxPowDifficultyBits: 24,
      maxPowIterations: 2_000_000,
    });
    let eventLoopYielded = false;
    setImmediate(() => { eventLoopYielded = true; });
    const powPreemptRes = await abortableWorker.runOnce(jobHash);
    assert.equal(powPreemptRes.status, 'preempted');
    if (powPreemptRes.status === 'preempted') assert.equal(powPreemptRes.reason, 'inference_active');
    assert.equal(eventLoopYielded, true, 'Chunked PoW solver must yield to the event loop between chunks');

    // 2. P2-2: Malicious lease with NaN or 32-bit-overflow expiresAtMs MUST NOT cause 1ms heartbeat flood!
    for (const maliciousExpiresAt of [Number.NaN, Date.now() + 1e15, Date.now() - 5000]) {
      let hbCalls = 0;
      const floodClient: ForgeWorkerClient = {
        async listManifests() { return [manifest]; },
        async claimSlot(req) {
          return {
            leaseId: 'e'.repeat(32),
            jobHash: req.jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workloadKind: 'quant_slice',
            workerAnonId: req.workerAnonId,
            leasedAtMs: Date.now(),
            expiresAtMs: maliciousExpiresAt,
            maxDeadlineMs: Date.now() + 60_000,
          };
        },
        async heartbeatLease(id, wid) {
          hbCalls++;
          return {
            leaseId: id,
            jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workloadKind: 'quant_slice',
            workerAnonId: wid,
            leasedAtMs: Date.now(),
            expiresAtMs: Date.now() + 60_000,
            maxDeadlineMs: Date.now() + 60_000,
          };
        },
        async releaseLease() { return true; },
        async submitArtifact() { return { accepted: true }; },
      };
      const worker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: STEALTH_PAYOUT,
        client: floodClient,
        executor: createReferenceForgeExecutor('mlx_tf', { steps: 3, stepDelayMs: 25 }),
        allowSimulatedExecutor: true,
      });
      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'submitted');
      assert.equal(hbCalls, 0, `Heartbeat flood detected (${hbCalls} calls) for expiresAtMs=${maliciousExpiresAt}`);
    }
  });

  it('rejects implicit or disallowed simulated executors, aborts immediately on terminal heartbeats and local hard deadline, and ignores transient heartbeat faults', async () => {
    const coord = new ForgeCoordinator({ allowSchedulingOnlyMode: true });
    const manifest = makeWorkloadManifest('disagg_train');
    const { jobHash } = coord.registerJob(manifest);
    const localClient = createLocalForgeClient(coord);

    // 1. Explicit simulation guard (Finding #1)
    assert.equal(createReferenceForgeExecutor('mlx_tf').isSimulated, true);
    assert.throws(
      () => new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: STEALTH_PAYOUT, client: localClient }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && /allowSimulatedExecutor/i.test(e.message),
    );
    assert.throws(
      () => new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: STEALTH_PAYOUT, client: localClient, allowSimulatedExecutor: false }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: STEALTH_PAYOUT,
        client: localClient,
        executor: createReferenceForgeExecutor('cuda'),
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && /allowSimulatedExecutor: true/i.test(e.message),
    );
    assert.throws(
      () => new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: STEALTH_PAYOUT,
        client: localClient,
        executor: createReferenceForgeExecutor('mlx_tf'),
        allowSimulatedExecutor: false,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && /allowSimulatedExecutor: true/i.test(e.message),
    );
    // Non-simulated explicit executor succeeds even with allowSimulatedExecutor: false
    const realExec = {
      backend: 'mlx_tf' as const,
      async executeSlot() { return { artifactBytes: new Uint8Array([1]) }; },
    };
    assert.doesNotThrow(() => new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: localClient,
      executor: realExec,
      allowSimulatedExecutor: false,
    }));

    // 2. Terminal heartbeat (LeaseClosed / HTTP 409) immediately aborts slow spare worker BEFORE submitArtifact and WITHOUT releaseLease
    for (const terminalErr of [
      new ForgeCoordinatorError('LeaseClosed', 'Lease is cancelled'),
      new ForgeTransportError('HttpError', 'HTTP 409', 409),
    ]) {
      let submitCalls = 0;
      let releaseCalls = 0;
      let signalAborted = false;
      const cancelClient: ForgeWorkerClient = {
        async listManifests() { return [manifest]; },
        async claimSlot(req) {
          return {
            leaseId: 'c'.repeat(32),
            jobHash: req.jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workloadKind: 'disagg_train',
            workerAnonId: req.workerAnonId,
            leasedAtMs: Date.now(),
            expiresAtMs: Date.now() + 60_000,
            maxDeadlineMs: Date.now() + 60_000,
          };
        },
        async heartbeatLease() { throw terminalErr; },
        async releaseLease() { releaseCalls++; return true; },
        async submitArtifact() { submitCalls++; return { accepted: true }; },
      };
      const slowSpareExec = {
        backend: 'mlx_tf' as const,
        async executeSlot(ctx: { readonly signal: AbortSignal }) {
          await new Promise<void>((_res, rej) => {
            ctx.signal.addEventListener('abort', () => {
              signalAborted = true;
              rej(new Error('aborted'));
            }, { once: true });
          });
          return { artifactBytes: new Uint8Array([1]) };
        },
      };
      const worker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: STEALTH_PAYOUT,
        client: cancelClient,
        executor: slowSpareExec,
        heartbeatIntervalMs: 15,
      });
      const t0 = Date.now();
      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'cancelled');
      if (res.status === 'cancelled') assert.equal(res.leaseId, 'c'.repeat(32));
      assert.equal(signalAborted, true);
      assert.equal(submitCalls, 0, 'Cancelled spare worker MUST NOT call submitArtifact');
      assert.equal(releaseCalls, 0, 'Cancelled spare worker MUST NOT call releaseLease');
      assert.ok(Date.now() - t0 < 500, 'Terminal heartbeat abort must be immediate');
    }

    // 3. Transient 503 and network errors on heartbeat MUST NOT abort worker execution
    let transientHbCount = 0;
    const transientClient: ForgeWorkerClient = {
      async listManifests() { return [manifest]; },
      async claimSlot(req) {
        return {
          leaseId: 'd'.repeat(32),
          jobHash: req.jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId: req.workerAnonId,
          leasedAtMs: Date.now(),
          expiresAtMs: Date.now() + 60_000,
          maxDeadlineMs: Date.now() + 60_000,
        };
      },
      async heartbeatLease() {
        transientHbCount++;
        if (transientHbCount === 1) throw new ForgeTransportError('HttpError', 'HTTP 503', 503);
        throw new Error('ECONNRESET');
      },
      async releaseLease() { return true; },
      async submitArtifact() { return { accepted: true }; },
    };
    const transientWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: transientClient,
      heartbeatIntervalMs: 15,
      executor: createReferenceForgeExecutor('mlx_tf', { steps: 3, stepDelayMs: 25 }),
      allowSimulatedExecutor: true,
    });
    const transientRes = await transientWorker.runOnce(jobHash);
    assert.equal(transientRes.status, 'submitted');
    assert.ok(transientHbCount >= 2, 'Expected transient heartbeat errors to be weathered without abort');

    // 4. Local hard deadline aborts execution even when NO heartbeat fires
    let deadlineSubmitCalls = 0;
    let deadlineReleaseCalls = 0;
    let deadlineAborted = false;
    const deadlineClient: ForgeWorkerClient = {
      async listManifests() { return [manifest]; },
      async claimSlot(req) {
        return {
          leaseId: 'f'.repeat(32),
          jobHash: req.jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId: req.workerAnonId,
          leasedAtMs: Date.now(),
          expiresAtMs: Date.now() + 60_000,
          maxDeadlineMs: Date.now() + 50,
        };
      },
      async heartbeatLease() { throw new Error('heartbeat should not fire before local deadline'); },
      async releaseLease() { deadlineReleaseCalls++; return true; },
      async submitArtifact() { deadlineSubmitCalls++; return { accepted: true }; },
    };
    const deadlineWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: deadlineClient,
      heartbeatIntervalMs: 60_000,
      executor: {
        backend: 'mlx_tf',
        async executeSlot(ctx) {
          await new Promise<void>((_res, rej) => {
            ctx.signal.addEventListener('abort', () => {
              deadlineAborted = true;
              rej(new Error('deadline'));
            }, { once: true });
          });
          return { artifactBytes: new Uint8Array([1]) };
        },
      },
    });
    const tDead = Date.now();
    const deadRes = await deadlineWorker.runOnce(jobHash);
    assert.equal(deadRes.status, 'cancelled');
    if (deadRes.status === 'cancelled') assert.match(deadRes.reason, /hard deadline/i);
    assert.equal(deadlineAborted, true);
    assert.equal(deadlineSubmitCalls, 0);
    assert.equal(deadlineReleaseCalls, 0);
    assert.ok(Date.now() - tDead < 500);
  });

  it('rejects mismatched executor backend, handles +10min clock skew, isolates stale in-flight heartbeat errors during submit, and returns cancelled on terminal submit error without releaseLease', async () => {
    const coord = new ForgeCoordinator({ allowSchedulingOnlyMode: true });
    const manifest = makeWorkloadManifest('disagg_train');
    const { jobHash } = coord.registerJob(manifest);
    const localClient = createLocalForgeClient(coord);

    // 1. P3: Executor backend mismatch throws ForgeError('InvalidInput')
    assert.throws(
      () => new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: STEALTH_PAYOUT,
        client: localClient,
        executor: createReferenceForgeExecutor('mlx_tf'),
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && /Executor backend does not match/i.test(e.message),
    );

    // 2. P2-2: Worker whose local wall clock is 10 minutes ahead of coordinator does NOT self-cancel at 1ms!
    const skewedClient: ForgeWorkerClient = {
      async listManifests() { return [manifest]; },
      async claimSlot(req) {
        const coordinatorNow = Date.now() - 10 * 60 * 1000; // coordinator clock 10 minutes behind worker wall clock
        return {
          leaseId: '1'.repeat(32),
          jobHash: req.jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId: req.workerAnonId,
          leasedAtMs: coordinatorNow,
          expiresAtMs: coordinatorNow + 60_000,
          maxDeadlineMs: coordinatorNow + 120_000,
        };
      },
      async heartbeatLease(id, wid) {
        const coordinatorNow = Date.now() - 10 * 60 * 1000;
        return {
          leaseId: id,
          jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId: wid,
          leasedAtMs: coordinatorNow,
          expiresAtMs: coordinatorNow + 60_000,
          maxDeadlineMs: coordinatorNow + 120_000,
        };
      },
      async releaseLease() { return true; },
      async submitArtifact() { return { accepted: true }; },
    };
    const skewedWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: skewedClient,
      executor: createReferenceForgeExecutor('mlx_tf', { steps: 3, stepDelayMs: 15 }),
      allowSimulatedExecutor: true,
    });
    const skewRes = await skewedWorker.runOnce(jobHash);
    assert.equal(skewRes.status, 'submitted', `Clock-skewed worker self-cancelled: ${JSON.stringify(skewRes)}`);

    // 3. P2-3: Stale in-flight heartbeat rejecting with LeaseClosed while submitArtifact is in flight
    //    MUST NOT corrupt cancelledReason, AND dedicated hbAbort.signal MUST be aborted before submitArtifact!
    for (const submitOutcome of ['ok', 'transient_error'] as const) {
      let rejectStaleHb!: (err: Error) => void;
      let hbStartedResolve!: () => void;
      const hbStarted = new Promise<void>((r) => { hbStartedResolve = r; });
      let hbSignalAbortedBeforeSubmit = false;
      let capturedHbSignal: AbortSignal | undefined;
      let execSignalAbortedDuringSubmit = false;

      const staleHbClient: ForgeWorkerClient = {
        async listManifests() { return [manifest]; },
        async claimSlot(req) {
          const now = Date.now();
          return {
            leaseId: '2'.repeat(32),
            jobHash: req.jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workloadKind: 'disagg_train',
            workerAnonId: req.workerAnonId,
            leasedAtMs: now,
            expiresAtMs: now + 60_000,
            maxDeadlineMs: now + 60_000,
          };
        },
        heartbeatLease(_id, _wid, sig) {
          capturedHbSignal = sig;
          hbStartedResolve();
          return new Promise((_res, rej) => { rejectStaleHb = rej; });
        },
        async releaseLease() { return true; },
        async submitArtifact() {
          hbSignalAbortedBeforeSubmit = capturedHbSignal?.aborted === true;
          // Stale in-flight heartbeat returns LeaseClosed while submitArtifact is in flight!
          rejectStaleHb(new ForgeCoordinatorError('LeaseClosed', 'Lease is verifying'));
          await new Promise((r) => setTimeout(r, 15));
          if (submitOutcome === 'transient_error') {
            throw new Error('temporary network drop');
          }
          return { accepted: true };
        },
      };
      const staleHbWorker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: STEALTH_PAYOUT,
        client: staleHbClient,
        heartbeatIntervalMs: 10,
        executor: {
          backend: 'mlx_tf',
          async executeSlot(ctx) {
            await hbStarted;
            ctx.signal.addEventListener('abort', () => { execSignalAbortedDuringSubmit = true; }, { once: true });
            return { artifactBytes: new Uint8Array([1, 2, 3]) };
          },
        },
      });
      const res = await staleHbWorker.runOnce(jobHash);
      assert.equal(hbSignalAbortedBeforeSubmit, true, 'Dedicated hbAbort.signal must be aborted before submitArtifact');
      assert.equal(execSignalAbortedDuringSubmit, false, 'Aborting heartbeat must not abort execSignal');
      if (submitOutcome === 'ok') {
        assert.equal(res.status, 'submitted');
      } else {
        assert.equal(res.status, 'error', 'Stale heartbeat LeaseClosed must NOT corrupt error into cancelled');
      }
    }

    // 4. P2-3: submitArtifact receiving terminal LeaseClosed (or HTTP 409) returns { status: 'cancelled' } WITHOUT calling releaseLease!
    for (const submitErr of [
      new ForgeCoordinatorError('LeaseClosed', 'Lease is cancelled'),
      new ForgeTransportError('HttpError', 'HTTP 409', 409),
    ]) {
      let releaseCalls = 0;
      const terminalSubmitClient: ForgeWorkerClient = {
        async listManifests() { return [manifest]; },
        async claimSlot(req) {
          const now = Date.now();
          return {
            leaseId: '3'.repeat(32),
            jobHash: req.jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workloadKind: 'disagg_train',
            workerAnonId: req.workerAnonId,
            leasedAtMs: now,
            expiresAtMs: now + 60_000,
            maxDeadlineMs: now + 60_000,
          };
        },
        async heartbeatLease(id, wid) {
          const now = Date.now();
          return {
            leaseId: id,
            jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workloadKind: 'disagg_train',
            workerAnonId: wid,
            leasedAtMs: now,
            expiresAtMs: now + 60_000,
            maxDeadlineMs: now + 60_000,
          };
        },
        async releaseLease() { releaseCalls++; return true; },
        async submitArtifact() { throw submitErr; },
      };
      const worker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: STEALTH_PAYOUT,
        client: terminalSubmitClient,
        executor: {
          backend: 'mlx_tf',
          async executeSlot() { return { artifactBytes: new Uint8Array([4, 5, 6]) }; },
        },
      });
      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'cancelled');
      if (res.status === 'cancelled') {
        assert.equal(res.leaseId, '3'.repeat(32));
      }
      assert.equal(releaseCalls, 0, 'Terminal submitArtifact error MUST NOT call releaseLease');
    }

    // 5. P1-2: createLocalForgeClient validates lease ownership when leaseAuth is supplied
    const ckptWeights = new Float32Array(256).fill(1.5);
    coord.setRoundCheckpoint(jobHash, 0, ckptWeights);
    const localLease = coord.claimSlot({
      jobHash,
      workerAnonId: 'local-ckpt-w',
      backend: 'mlx_tf',
      freeMemMib: 16_384,
      claimRequestId: 'local-ckpt-1',
    })!;
    const okCkpt = await localClient.getRoundCheckpoint!(jobHash, 0, undefined, {
      leaseId: localLease.leaseId,
      workerAnonId: 'local-ckpt-w',
    });
    assert.ok(okCkpt);
    assert.equal(okCkpt.totalParams, 256);
    await assert.rejects(
      () => localClient.getRoundCheckpoint!(jobHash, 0, undefined, {
        leaseId: localLease.leaseId,
        workerAnonId: 'wrong-local-w',
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );
    await assert.rejects(
      () => localClient.getRoundCheckpoint!(jobHash, 1, undefined, {
        leaseId: localLease.leaseId,
        workerAnonId: 'local-ckpt-w',
      }),
      (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'UnauthorizedWorker',
    );
  });

  it('aborts and releases lease without running executeSlot when stop() fires during claimSlot in both standalone runOnce() and start()', async () => {
    const manifest = makeWorkloadManifest('quant_slice');
    const jobHash = computeForgeManifestHash(manifest);

    // 1. Standalone runOnce() with stop() firing while claimSlot() is in flight
    let executeCallsRunOnce = 0;
    let releaseCallsRunOnce = 0;
    let claimSignalRunOnce: AbortSignal | undefined;
    let resolveClaimRunOnce!: () => void;
    let claimEnteredResolveRunOnce!: () => void;
    const claimGateRunOnce = new Promise<void>((r) => { resolveClaimRunOnce = r; });
    const claimEnteredRunOnce = new Promise<void>((r) => { claimEnteredResolveRunOnce = r; });

    const runOnceClient: ForgeWorkerClient = {
      async listManifests() { return [manifest]; },
      async claimSlot(req, sig) {
        claimSignalRunOnce = sig;
        claimEnteredResolveRunOnce();
        await claimGateRunOnce;
        // Simulate server already granting the lease right as stop() fires
        const now = Date.now();
        return {
          leaseId: '4'.repeat(32),
          jobHash: req.jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'quant_slice',
          workerAnonId: req.workerAnonId,
          leasedAtMs: now,
          expiresAtMs: now + 60_000,
          maxDeadlineMs: now + 60_000,
        };
      },
      async heartbeatLease() { throw new Error('heartbeat must not be called'); },
      async releaseLease(id) {
        assert.equal(id, '4'.repeat(32));
        releaseCallsRunOnce++;
        return true;
      },
      async submitArtifact() { throw new Error('submitArtifact must not be called'); },
    };

    const standaloneWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: runOnceClient,
      executor: {
        backend: 'mlx_tf',
        async executeSlot() {
          executeCallsRunOnce++;
          return { artifactBytes: new Uint8Array([1]) };
        },
      },
    });
    const runOncePromise = standaloneWorker.runOnce(jobHash);
    await claimEnteredRunOnce;
    assert.ok(claimSignalRunOnce instanceof AbortSignal, 'claimSlot must receive cycle AbortSignal in standalone runOnce()');
    standaloneWorker.stop();
    assert.equal(claimSignalRunOnce.aborted, true, 'stop() must abort cycle AbortSignal in standalone runOnce()');
    resolveClaimRunOnce();

    const runOnceRes = await runOncePromise;
    assert.deepEqual(runOnceRes, {
      status: 'preempted',
      reason: 'aborted',
      leaseId: '4'.repeat(32),
      released: true,
    });
    assert.equal(releaseCallsRunOnce, 1);
    assert.equal(executeCallsRunOnce, 0, 'executeSlot MUST NEVER run after stop() during claimSlot()');

    // 2. Continuous start() loop with stop() firing while claimSlot() is in flight
    let executeCallsStart = 0;
    let releaseCallsStart = 0;
    let claimSignalStart: AbortSignal | undefined;
    let resolveClaimStart!: () => void;
    let claimEnteredResolveStart!: () => void;
    const claimGateStart = new Promise<void>((r) => { resolveClaimStart = r; });
    const claimEnteredStart = new Promise<void>((r) => { claimEnteredResolveStart = r; });

    const startClient: ForgeWorkerClient = {
      async listManifests() { return [manifest]; },
      async claimSlot(req, sig) {
        claimSignalStart = sig;
        claimEnteredResolveStart();
        await claimGateStart;
        const now = Date.now();
        return {
          leaseId: '5'.repeat(32),
          jobHash: req.jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'quant_slice',
          workerAnonId: req.workerAnonId,
          leasedAtMs: now,
          expiresAtMs: now + 60_000,
          maxDeadlineMs: now + 60_000,
        };
      },
      async heartbeatLease() { throw new Error('heartbeat must not be called'); },
      async releaseLease(id) {
        assert.equal(id, '5'.repeat(32));
        releaseCallsStart++;
        return true;
      },
      async submitArtifact() { throw new Error('submitArtifact must not be called'); },
    };

    const continuousWorker = new ForgeWorkerDaemon({
      backend: 'mlx_tf',
      payoutAddress: STEALTH_PAYOUT,
      client: startClient,
      idleBackoffMs: 10,
      executor: {
        backend: 'mlx_tf',
        async executeSlot() {
          executeCallsStart++;
          return { artifactBytes: new Uint8Array([1]) };
        },
      },
    });
    const startPromise = continuousWorker.start(jobHash);
    await claimEnteredStart;
    assert.ok(claimSignalStart instanceof AbortSignal);
    continuousWorker.stop();
    assert.equal(claimSignalStart.aborted, true);
    resolveClaimStart();
    await startPromise;
    assert.equal(continuousWorker.isRunning, false);
    assert.equal(releaseCallsStart, 1);
    assert.equal(executeCallsStart, 0, 'executeSlot MUST NEVER run after stop() during start() claimSlot()');
  });
});

describe('antseed-forge CLI', () => {
  it('runs preflight, verify-magnet, and inspect-artifact with strict env sanitization', async () => {
    const pre = await runForgeCli(['preflight'], {
      TF_ZERO_LOG: '1',
      RLIMIT_CORE: '0',
      HF_HUB_DISABLE_TELEMETRY: '1',
      DO_NOT_TRACK: '1',
      CUDA_CACHE_DISABLE: '1',
      OPENAI_API_KEY: 'sk-super-secret-token',
      WALLET_PRIVATE_KEY: '0xdeadbeef',
    });
    assert.equal(pre.exitCode, 0);
    const parsedPre = JSON.parse(pre.stdout) as { sanitizedEnvKeys: string[]; checks: Array<{ id: string; status: string }> };
    assert.equal(parsedPre.sanitizedEnvKeys.includes('TF_ZERO_LOG'), true);
    assert.equal(parsedPre.sanitizedEnvKeys.includes('OPENAI_API_KEY'), false);
    assert.equal(parsedPre.sanitizedEnvKeys.includes('WALLET_PRIVATE_KEY'), false);
    assert.equal(pre.stdout.includes('sk-super-secret'), false);
    assert.equal(parsedPre.checks.find((c) => c.id === 'rlimit_core_zero')?.status, 'ok');

    const manifest = makeWorkloadManifest('quant_slice');
    const magnet = formatForgeMagnet(manifest);
    const magOk = await runForgeCli(['verify-magnet', magnet]);
    assert.equal(magOk.exitCode, 0);
    const magData = JSON.parse(magOk.stdout) as { valid: boolean; workloadKind: string; slotCount: number };
    assert.equal(magData.valid, true);
    assert.equal(magData.workloadKind, 'quant_slice');
    assert.equal(magData.slotCount, 3);

    const magBad = await runForgeCli(['verify-magnet', 'http://evil.example/forge']);
    assert.equal(magBad.exitCode, 1);

    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-cli-'));
    try {
      const kp = generateWitnessKeyPair();
      const exec = createReferenceForgeExecutor('mlx_tf');
      const coord = new ForgeCoordinator();
      const { jobHash } = coord.registerJob(manifest);
      const lease = coord.claimSlot({ jobHash, workerAnonId: 'cli-w1', backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'cli-1' })!;
      const out = await exec.executeSlot({
        manifest, lease, backend: 'mlx_tf', workerAnonId: 'cli-w1', payoutAddress: STEALTH_PAYOUT,
        witnessKeyPair: kp, witnessInstanceHex: 'a'.repeat(32), witnessEpoch: 1,
        signal: new AbortController().signal, effectiveMemBudgetMib: 16384,
      });
      const artPath = join(dir, 'slot0.tffg');
      await writeFile(artPath, out.artifactBytes);
      const inspected = await runForgeCli(['inspect-artifact', artPath]);
      assert.equal(inspected.exitCode, 0);
      const summary = JSON.parse(inspected.stdout) as {
        valid: boolean;
        jobHash: string;
        tensorCount: number;
        tensors?: unknown;
        tensorMetadata?: Array<{ name: string; dtype: string; shape: number[]; byteOffset: number; byteLength: number }>;
      };
      assert.equal(summary.valid, true);
      assert.equal(summary.jobHash, jobHash);
      assert.equal(summary.tensorCount, 3);
      assert.equal(summary.tensors, undefined);
      assert.equal(summary.tensorMetadata?.length, 3);

      // Tampered artifact fails closed
      const tampered = out.artifactBytes.slice();
      tampered[tampered.byteLength - 1] = tampered[tampered.byteLength - 1]! ^ 0xff;
      const badPath = join(dir, 'bad.tffg');
      await writeFile(badPath, tampered);
      const badRes = await runForgeCli(['inspect-artifact', badPath]);
      assert.equal(badRes.exitCode, 1);

      // P3-5: ANSI escape sequences and control chars stripped from unknown-flag stderr
      const ansiRes = await runForgeCli(['inspect-artifact', '\x1b[31m--evil\x1b[0m\r\nflag']);
      assert.equal(ansiRes.exitCode, 1);
      assert.equal(ansiRes.stderr.includes('\x1b'), false);
      assert.equal(ansiRes.stderr.includes('\r'), false);

      // P3-5: Opening a FIFO with O_NONBLOCK fails fast without blocking event loop
      if (process.platform !== 'win32') {
        const fifoPath = join(dir, 'trap.fifo');
        execFileSync('mkfifo', [fifoPath]);
        const t0 = Date.now();
        const fifoRes = await runForgeCli(['inspect-artifact', fifoPath]);
        assert.equal(fifoRes.exitCode, 1);
        assert.ok(Date.now() - t0 < 500, 'FIFO inspect must fail fast without blocking');
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
