import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { execFile as execFileCb, spawn } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { chmod, mkdtemp, readFile, rm } from 'node:fs/promises';
import * as http from 'node:http';
import * as net from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { promisify } from 'node:util';

const execFile = promisify(execFileCb);

import {
  ZeroLogLogger,
  generateWitnessKeyPair,
  hashTopkLogits,
  isForbiddenLogKey,
} from '../../packages/core/dist/src/index.js';
import { generateRelayKeyPair } from '../../packages/privacy/dist/src/index.js';
import {
  ANTSEED_FORGE_CAPABILITIES,
  AntseedForgeAdapter,
} from '../../packages/adapters/dist/src/index.js';
import {
  ForgeCoordinator,
  ForgeEscrowRelayer,
  ForgeHttpClient,
  ForgeHttpServer,
  ForgePreemptionGate,
  ForgeVerifier,
  ForgeWorkerDaemon,
  MerkleSegmentStore,
  SqliteForgeReceiptStore,
  StreamingDiLoCoAggregator,
  TF_GRAD_MODE,
  buildCanonicalForgeWitnessPath,
  buildMerkleTree,
  computeEscrowJobId,
  computeForgeDomainSeparator,
  computeForgeManifestHash,
  computeSlotHash,
  computeVerifySlotDigest,
  createForgeHop1RelayServer,
  createForgeSubmissionEvaluator,
  createReferenceForgeExecutor,
  deriveManifestEscrowJobId,
  deriveTeeEnclaveBindingHex,
  encodePseudoGradient,
  formatForgeMagnet,
  hashSegmentBytes,
  parseForgeMagnet,
  signAndPackForgeArtifact,
  signEvmDigestSecp256k1,
  signForgeManifest,
  verifyManifestMatchesMagnet,
  verifyPayoutAttestation,
} from '../../packages/forge/dist/src/index.js';

const MODEL_COMMIT_SHA = 'a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2';
const ESCROW_ADDR = '0x000000000000000000000000000000000000f09e';
const DEFAULT_SPONSOR_EVM = '0x0000000000000000000000000000000000005001';
const DEFAULT_ESCROW_SALT = `0x${'11'.repeat(32)}`;
const CHAIN_ID = 8453;

function quadraticLoss(weights, target) {
  let sum = 0;
  for (let i = 0; i < weights.length; i++) {
    const diff = weights[i] - target[i];
    sum += 0.5 * diff * diff;
  }
  return sum;
}

function collectNestedKeys(obj, out = []) {
  if (obj === null || typeof obj !== 'object') return out;
  if (Array.isArray(obj)) {
    for (const item of obj) collectNestedKeys(item, out);
    return out;
  }
  for (const [k, v] of Object.entries(obj)) {
    out.push(k);
    collectNestedKeys(v, out);
  }
  return out;
}

function makeDiLoCoExecutor({
  backend,
  getWeights,
  target,
  poisonMode = 'none',
  delayMs = 0,
  gradMode = TF_GRAD_MODE.DENSE_INT8_BLK64,
  topK,
}) {
  return {
    backend,
    async executeSlot(ctx) {
      if (delayMs > 0) {
        await new Promise((resolve, reject) => {
          const onAbort = () => { clearTimeout(t); reject(new Error('preempted')); };
          const t = setTimeout(() => { ctx.signal.removeEventListener('abort', onAbort); resolve(); }, delayMs);
          ctx.signal.addEventListener('abort', onAbort, { once: true });
        });
      }
      const w = getWeights();
      const spec = ctx.manifest.slotSpec;
      const delta = new Float32Array(w.length);
      for (let i = 0; i < w.length; i++) {
        const trueGrad = w[i] - target[i];
        if (poisonMode === 'sign_flip') {
          // Stealth sign-flip within Gate 2 norm bounds — must be caught by Gate 3 held-out loss probe.
          delta[i] = Math.fround(-1.5 * trueGrad);
        } else if (poisonMode === 'krum_outlier') {
          // Opposite-direction Byzantine outlier within Gate 2 norm bounds to test StreamingDiLoCoAggregator krum_median rejection.
          delta[i] = Math.fround(-3.0 * trueGrad);
        } else {
          const jitter = ((ctx.lease.slotIndex % 3) - 1) * 0.01;
          delta[i] = Math.fround(trueGrad * (1 + jitter));
        }
      }
      const frame = encodePseudoGradient({
        values: delta,
        mode: gradMode,
        stepIndex: ctx.lease.roundIndex,
        innerSteps: spec.innerSteps,
        ...(topK !== undefined ? { topK } : {}),
      });
      const witnessPath = buildCanonicalForgeWitnessPath(ctx.manifest, backend);
      const witnessDigestHex = createHash('sha256')
        .update(`${ctx.manifest.modelId}:${ctx.manifest.modelCommitSha}:${backend}:${witnessPath}`)
        .digest('hex');
      const artifactBytes = signAndPackForgeArtifact(
        {
          jobHash: ctx.lease.jobHash,
          slotIndex: ctx.lease.slotIndex,
          roundIndex: ctx.lease.roundIndex,
          workloadKind: 'disagg_train',
          workerAnonId: ctx.workerAnonId,
          workerPayoutAddress: ctx.payoutAddress,
          backend,
          nonceHex: randomBytes(16).toString('hex'),
          timestampMs: Date.now(),
          witnessPath,
          witnessDigestHex,
          witnessSigningPubKeyHex: ctx.witnessKeyPair.publicKeyHex,
          witnessInstanceHex: ctx.witnessInstanceHex,
          witnessEpoch: ctx.witnessEpoch,
          promptTokens: spec.innerSteps * 16,
          completionTokens: spec.innerSteps * 8,
          topkLogitSha256: hashTopkLogits([[{ tokenId: ctx.lease.roundIndex, logit: 2.0 }]]),
          tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [frame.byteLength], data: frame }],
        },
        ctx.witnessKeyPair,
      );
      return { artifactBytes };
    },
  };
}

function makeQuantExecutor({ backend, refWeights, corruptHeldoutColumn = false, identityCopyOnly = false }) {
  return {
    backend,
    async executeSlot(ctx) {
      const rows = 4;
      const cols = 4;
      const target = new Float32Array(refWeights);
      if (corruptHeldoutColumn) {
        for (let r = 0; r < rows; r++) target[r * cols + 3] = Math.fround(target[r * cols + 3] + 0.5);
      }

      const tensors = [];
      if (identityCopyOnly) {
        // Zero-work FP32 identity-copy cheater: omits qweight/scales — must fail Gate 2.
        tensors.push({ name: 'weights', dtype: 'f32', shape: [rows, cols], data: new Uint8Array(target.buffer).slice() });
      } else {
        const scales = new Float32Array(rows);
        const qweight = new Int8Array(rows * cols);
        const dequant = new Float32Array(rows * cols);
        for (let r = 0; r < rows; r++) {
          let maxAbs = 0;
          for (let c = 0; c < cols; c++) {
            const v = Math.abs(target[r * cols + c]);
            if (v > maxAbs) maxAbs = v;
          }
          const scale = Math.fround(maxAbs > 0 ? maxAbs / 127 : 1);
          scales[r] = scale;
          for (let c = 0; c < cols; c++) {
            const idx = r * cols + c;
            const q = Math.max(-127, Math.min(127, Math.round(target[idx] / scale)));
            qweight[idx] = q;
            dequant[idx] = Math.fround(q * scale);
          }
        }
        tensors.push(
          { name: 'weights', dtype: 'f32', shape: [rows, cols], data: new Uint8Array(dequant.buffer).slice() },
          { name: 'scales', dtype: 'f32', shape: [rows], data: new Uint8Array(scales.buffer).slice() },
          { name: 'qweight', dtype: 'i8', shape: [rows, cols], data: new Uint8Array(qweight.buffer).slice() },
        );
      }

      const witnessPath = buildCanonicalForgeWitnessPath(ctx.manifest, backend);
      const witnessDigestHex = createHash('sha256')
        .update(`${ctx.manifest.modelId}:${ctx.manifest.modelCommitSha}:${backend}:${witnessPath}`)
        .digest('hex');
      const artifactBytes = signAndPackForgeArtifact(
        {
          jobHash: ctx.lease.jobHash,
          slotIndex: ctx.lease.slotIndex,
          roundIndex: ctx.lease.roundIndex,
          workloadKind: 'quant_slice',
          workerAnonId: ctx.workerAnonId,
          workerPayoutAddress: ctx.payoutAddress,
          backend,
          nonceHex: randomBytes(16).toString('hex'),
          timestampMs: Date.now(),
          witnessPath,
          witnessDigestHex,
          witnessSigningPubKeyHex: ctx.witnessKeyPair.publicKeyHex,
          witnessInstanceHex: ctx.witnessInstanceHex,
          witnessEpoch: ctx.witnessEpoch,
          promptTokens: 64,
          completionTokens: 32,
          topkLogitSha256: hashTopkLogits([[{ tokenId: ctx.lease.slotIndex, logit: 1.5 }]]),
          tensors,
        },
        ctx.witnessKeyPair,
      );
      return { artifactBytes };
    },
  };
}

describe('Antseed Forge End-to-End (heterogeneous DiLoCo, Byzantine defense, 2-hop relay, Eco preemption, EIP-712 escrow)', () => {
  it('converges heterogeneous mlx_tf + cuda + vulkan_tf workers over 2-hop oblivious relay while choking Byzantine attackers and preempting Eco nodes', async () => {
    const logLines = [];
    const hop1Events = [];
    const logger = new ZeroLogLogger({
      service: 'forge-e2e',
      minLevel: 'info',
      onForbiddenKey: 'throw',
      sink: (line) => logLines.push(line),
    });
    const hop1Logger = new ZeroLogLogger({
      service: 'forge-hop1-e2e',
      minLevel: 'info',
      onForbiddenKey: 'throw',
      sink: (line) => {
        hop1Events.push(line);
        logLines.push(line);
      },
    });

    const sponsorKey = generateWitnessKeyPair();
    const verifierKey = generateWitnessKeyPair();
    const hop1Keys = generateRelayKeyPair();
    const hop2Keys = generateRelayKeyPair();
    const powSecret = randomBytes(32);

    // 1. Merkle segment weight store proving P2P-first lazy range reads.
    const checkpointBytes = randomBytes(4096);
    const leafHashes = [0, 1, 2, 3].map((i) => hashSegmentBytes(checkpointBytes.subarray(i * 1024, (i + 1) * 1024)));
    const segTree = buildMerkleTree(leafHashes);
    const store = new MerkleSegmentStore({ segmentBytes: 1024, maxCacheBytes: 3072, zeroizeOnEvict: true });
    const slice = await store.fetchByteRange({
      totalBytes: checkpointBytes.byteLength,
      offset: 512,
      length: 1280,
      expectedLeafHashes: leafHashes,
      peerFetchers: [async (idx) => checkpointBytes.subarray(idx * 1024, (idx + 1) * 1024)],
    });
    assert.deepEqual(slice, new Uint8Array(checkpointBytes.subarray(512, 512 + 1280)));

    // 2. Build & sign a 3-round Streaming-DiLoCo disaggregated training manifest + a quant_slice manifest.
    const nowUnix = Math.floor(Date.now() / 1000);
    const totalParams = 64;
    const initialWeights = new Float32Array(totalParams).fill(4.0);
    const targetWeights = new Float32Array(totalParams);
    for (let i = 0; i < totalParams; i++) targetWeights[i] = Math.fround((i % 7) - 3);
    const initialLoss = quadraticLoss(initialWeights, targetWeights);

    const trainManifest = signForgeManifest(
      {
        version: 1,
        jobId: 'forge-diloco-e2e-001',
        modelId: 'tensorfold/frontier-adapter-95b',
        modelCommitSha: MODEL_COMMIT_SHA,
        weightsMerkleRoot: segTree.root,
        workloadKind: 'disagg_train',
        slotCount: 6,
        slotSpec: {
          totalParams,
          innerSteps: 16,
          targetQuorum: 4,
          overcommitExtra: 2,
          outerLr: 0.45,
          outerMomentum: 0.5,
          maxRounds: 3,
          byzantineMode: 'trimmed_mean',
          maxByzantineFraction: 0.25,
        },
        bountyPerSlotUsdc: 250_000n,
        escrowContract: ESCROW_ADDR,
        chainId: CHAIN_ID,
        maxLeaseMs: 60_000,
        verificationPolicy: {
          maxGradL2Norm: 500,
          minGradL2Norm: 0.001,
          requireHeldoutChallenge: true,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
        allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
        minFreeMemMib: 4096,
        sponsorPubKeyHex: sponsorKey.publicKeyHex,
        createdAtUnix: nowUnix - 10,
        expiresAtUnix: nowUnix + 3600,
      },
      sponsorKey,
    );
    const trainHash = computeForgeManifestHash(trainManifest);
    const trainMagnet = formatForgeMagnet(trainManifest);
    assert.equal(verifyManifestMatchesMagnet(trainManifest, trainMagnet), true);
    assert.equal(parseForgeMagnet(trainMagnet).workloadKind, 'disagg_train');

    // Verify deterministic sponsor-bound ForgeEscrow.computeJobId parity.
    const sponsorEvm = '0x0000000000000000000000000000000000005001';
    const salt = `0x${'11'.repeat(32)}`;
    const escrowJobId = computeEscrowJobId(sponsorEvm, `0x${trainHash}`, salt);
    assert.match(escrowJobId, /^0x[0-9a-f]{64}$/);
    assert.notEqual(
      escrowJobId,
      computeEscrowJobId('0x000000000000000000000000000000000000bad0', `0x${trainHash}`, salt),
    );

    // Quantization job with secret Gate 3 held-out challenge.
    const refWeights = new Float32Array([
      1, 0, 0, 1,
      0, 1, 0, 1,
      0, 0, 1, 1,
      1, 1, 0, 1,
    ]);
    const publicHessian = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 0,
    ]);
    const secretHeldoutInputs = new Float32Array([
      0, 0, 0, 1,
      0, 0, 0, 2,
    ]);
    const quantManifest = signForgeManifest(
      {
        version: 1,
        jobId: 'forge-quant-e2e-001',
        modelId: 'tensorfold/frontier-moe-95b',
        modelCommitSha: MODEL_COMMIT_SHA,
        weightsMerkleRoot: segTree.root,
        workloadKind: 'quant_slice',
        slotCount: 1,
        slotSpec: { layerStart: 0, layerEnd: 1, expertsPerLayer: 1, targetBitWidths: [8] },
        bountyPerSlotUsdc: 500_000n,
        escrowContract: ESCROW_ADDR,
        escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
        escrowSaltHex: `0x${'22'.repeat(32)}`,
        chainId: CHAIN_ID,
        maxLeaseMs: 60_000,
        verificationPolicy: {
          maxPlainErr: 0.2,
          maxProxyErr: 0.05,
          maxHeldoutErr: 0.05,
          requireHeldoutChallenge: true,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
        allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
        minFreeMemMib: 4096,
        sponsorPubKeyHex: sponsorKey.publicKeyHex,
        createdAtUnix: nowUnix - 10,
        expiresAtUnix: nowUnix + 3600,
      },
      sponsorKey,
    );
    const quantHash = computeForgeManifestHash(quantManifest);

    // 3. Stand up Verifiers + StreamingDiLoCoAggregator + Coordinator + ForgeHttpServer + Hop 1 Oblivious Relay.
    const aggregator = new StreamingDiLoCoAggregator({
      manifest: trainManifest,
      manifestHash: trainHash,
      initialWeights,
    });
    const trainVerifier = new ForgeVerifier({
      manifest: trainManifest,
      manifestHash: trainHash,
      verifierSigner: verifierKey,
      escrowJobIdBytes32: escrowJobId,
    });
    const quantVerifier = new ForgeVerifier({
      manifest: quantManifest,
      manifestHash: quantHash,
      verifierSigner: verifierKey,
    });

    const evaluator = createForgeSubmissionEvaluator([
      {
        manifest: trainManifest,
        verifier: trainVerifier,
        aggregator,
        disaggProbeStepSize: 0.05,
        disaggMaxAllowedLossDelta: 0.0,
        disaggTrainLossProbe: (candidate) => quadraticLoss(candidate, targetWeights),
      },
      {
        manifest: quantManifest,
        verifier: quantVerifier,
        quantContextForSlot: () => ({
          refWeights,
          shape: [4, 4],
          publicHessian,
          hessianAxis: 'cols',
          heldoutInputs: secretHeldoutInputs,
          heldoutShape: [2, 4],
        }),
      },
    ]);

    const coordinator = new ForgeCoordinator({
      powSecret,
      powDifficultyBits: 8,
      maxConcurrentLeasesPerWorker: 2,
      maxWorkerFailures: 2,
      onEvaluateSubmission: evaluator.evaluate,
      logger,
    });
    coordinator.registerJob(trainManifest);
    coordinator.registerJob(quantManifest);

    let server = null;
    let hop1 = null;
    let adapterServer = null;
    let preemptTimer = null;

    try {
      server = new ForgeHttpServer({
        coordinator,
        host: '127.0.0.1',
        port: 0,
        relayKeyPair: hop2Keys,
        allowLocalRelayTargets: true,
        logger,
      });
      await server.start();

      hop1 = createForgeHop1RelayServer({
        host: '127.0.0.1',
        port: 0,
        keyPair: hop1Keys,
        allowLocalTargets: true,
        logger: hop1Logger,
      });
      await hop1.start();

      const forgeAdapter = new AntseedForgeAdapter({
        escrowContract: ESCROW_ADDR,
        chainId: CHAIN_ID,
        workerBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
      });
      const adapterHandler = forgeAdapter.createForgeHttpHandler(coordinator);
      adapterServer = http.createServer((req, res) => {
        void adapterHandler(req, res).then((handled) => {
          if (!handled && !res.writableEnded) { res.writeHead(404); res.end(); }
        }).catch(() => {
          if (!res.writableEnded) { res.writeHead(500); res.end(); }
        });
      });
      await new Promise((resolve) => adapterServer.listen(0, '127.0.0.1', resolve));
      const adapterPort = adapterServer.address().port;

      // Verify Antseed Forge Adapter descriptor exposes forge.diloco.v1 and magnets cleanly.
      const descResp = await fetch(`http://127.0.0.1:${adapterPort}/v1/adapter/antseed/forge/descriptor`, {
        signal: AbortSignal.timeout(5_000),
      });
      assert.equal(descResp.status, 200);
      const desc = await descResp.json();
      assert.deepEqual(desc.capabilities, [...ANTSEED_FORGE_CAPABILITIES]);
      assert.equal(desc.jobs.length, 2);

      // 4. Create 2-hop oblivious relay client (macOS + CUDA) and direct client (Vulkan + Attacker).
      const relayedClient = new ForgeHttpClient({
        baseUrl: server.baseUrl,
        allowPrivateAddresses: true,
        timeoutMs: 5_000,
        obliviousRelay: {
          hop1Url: hop1.url,
          hop1PubKeyHex: hop1.publicKeyHex,
          hop2PubKeyHex: server.relayPubKeyHex,
        },
      });
      const directClient = new ForgeHttpClient({
        baseUrl: server.baseUrl,
        allowPrivateAddresses: true,
        timeoutMs: 5_000,
      });

      const makeWorker = (backend, client, payoutAddress, executor, gate) =>
        new ForgeWorkerDaemon({
          client,
          backend,
          freeMemMib: 64_000,
          payoutAddress,
          executor,
          preemptionGate: gate ?? new ForgePreemptionGate({
            initialSignals: { totalMemMib: 128_000, activeMemMib: 4_096, jobBudgetMib: 8_192 },
          }),
          pollIntervalMs: 25,
          autoSolvePow: true,
        });

      const stealthPayouts = [
        '0x000000000000000000000000000000000000a001',
        '0x000000000000000000000000000000000000a002',
        '0x000000000000000000000000000000000000a003',
        '0x000000000000000000000000000000000000a004',
        '0x000000000000000000000000000000000000bad1',
      ];

      // 4a. Test Eco Cooperative Preemption mid-execution: Mac Studio yields in <500ms after trigger and releases lease!
      const ecoGate = new ForgePreemptionGate({
        initialSignals: { totalMemMib: 128_000, activeMemMib: 4_096, jobBudgetMib: 8_192 },
      });
      const preemptibleMac = makeWorker(
        'mlx_tf',
        relayedClient,
        stealthPayouts[0],
        makeDiLoCoExecutor({ backend: 'mlx_tf', getWeights: () => aggregator.getWeightsSnapshot(), target: targetWeights, delayMs: 2000 }),
        ecoGate,
      );
      let triggerTime = 0;
      preemptTimer = setTimeout(() => {
        triggerTime = Date.now();
        ecoGate.updateSignals({ activeInferenceCount: 1 });
      }, 60);
      const preemptCycle = await preemptibleMac.runOnce(trainHash);
      assert.ok(triggerTime > 0, 'Preemption timer must fire');
      const preemptElapsed = Date.now() - triggerTime;
      assert.equal(preemptCycle.status, 'preempted');
      assert.equal(preemptCycle.released, true);
      assert.ok(preemptElapsed < 500, `Expected <500ms preemption yield after trigger, got ${preemptElapsed}ms`);
      assert.equal(coordinator.getJobProgress(trainHash).leased, 0, 'Preempted lease must be released immediately');

      // 4b. Test Byzantine Sign-Flip Attacker caught by Gate 3 held-out loss probe -> choked with 0 USDC!
      const attacker = makeWorker(
        'cuda',
        directClient,
        stealthPayouts[4],
        makeDiLoCoExecutor({ backend: 'cuda', getWeights: () => aggregator.getWeightsSnapshot(), target: targetWeights, poisonMode: 'sign_flip' }),
      );
      const attackCycle = await attacker.runOnce(trainHash);
      assert.equal(attackCycle.status, 'submitted');
      assert.equal(attackCycle.outcome.accepted, false);
      assert.ok(
        attackCycle.outcome.reason?.startsWith('gate3:'),
        `Expected Gate 3 rejection for sign-flip attacker, got ${attackCycle.outcome.reason}`,
      );
      assert.equal(coordinator.getWorkerReputation(attacker.workerAnonId)?.choked, true);

      // 4c. Run 3 full Streaming-DiLoCo outer Nesterov rounds across heterogeneous mlx_tf + cuda + vulkan_tf!
      const honestWorkers = [
        makeWorker('mlx_tf', relayedClient, stealthPayouts[0], makeDiLoCoExecutor({ backend: 'mlx_tf', getWeights: () => aggregator.getWeightsSnapshot(), target: targetWeights })),
        makeWorker('cuda', relayedClient, stealthPayouts[1], makeDiLoCoExecutor({ backend: 'cuda', getWeights: () => aggregator.getWeightsSnapshot(), target: targetWeights })),
        makeWorker('vulkan_tf', directClient, stealthPayouts[2], makeDiLoCoExecutor({ backend: 'vulkan_tf', getWeights: () => aggregator.getWeightsSnapshot(), target: targetWeights })),
        makeWorker('mlx_tf', directClient, stealthPayouts[3], makeDiLoCoExecutor({ backend: 'mlx_tf', getWeights: () => aggregator.getWeightsSnapshot(), target: targetWeights })),
      ];

      for (let round = 0; round < 3; round++) {
        for (const worker of honestWorkers) {
          const res = await worker.runOnce(trainHash);
          assert.equal(res.status, 'submitted', `Round ${round} worker ${worker.backend} status=${res.status}`);
          assert.equal(res.outcome.accepted, true, `Round ${round} worker ${worker.backend} reason=${res.outcome.reason ?? 'none'}`);
        }
      }

      // Prove 2-hop oblivious relay actually handled traffic (no silent direct fallback).
      assert.ok(hop1Events.length >= 6, `Expected Hop 1 relay to handle relayed calls, saw ${hop1Events.length}`);

      const finalProgress = coordinator.getJobProgress(trainHash);
      assert.equal(finalProgress.completedRounds, 3);
      assert.equal(finalProgress.jobCompleted, true);
      const finalLoss = quadraticLoss(aggregator.getWeightsSnapshot(), targetWeights);
      assert.ok(finalLoss < initialLoss * 0.1, `Expected >90% DiLoCo loss reduction: ${initialLoss} -> ${finalLoss}`);

      // Verify every minted attestation matches ForgeEscrow.sol EIP-712 VerifySlot digest & sponsor-bound jobId!
      const trainAttestations = evaluator.getAcceptedAttestations(trainHash);
      assert.equal(trainAttestations.length, 12);
      const expectedDomain = { chainId: CHAIN_ID, verifyingContract: ESCROW_ADDR };
      const domainSep = computeForgeDomainSeparator(CHAIN_ID, ESCROW_ADDR);
      assert.match(domainSep, /^0x[0-9a-f]{64}$/);
      for (const att of trainAttestations) {
        assert.equal(att.jobId, escrowJobId);
        assert.notEqual(att.payoutRecipient.toLowerCase(), stealthPayouts[4], 'Attacker must NEVER receive payout attestation');
        assert.equal(att.amountUsdc, 250_000n);
        assert.equal(
          verifyPayoutAttestation(att, {
            expectedVerifierPubKeyHex: verifierKey.publicKeyHex,
            expectedDomain,
            nowUnix,
          }),
          true,
        );
        const recomputed = computeVerifySlotDigest(expectedDomain, {
          jobId: att.jobId,
          slotHash: att.slotHash,
          artifactHash: att.artifactHash,
          payoutRecipient: att.payoutRecipient,
          amountUsdc: att.amountUsdc,
          expiry: att.expiry,
        });
        assert.equal(recomputed, att.eip712DigestHex);
      }

      // 5a. Quantization Gate 2 anti-cheat: zero-work FP32 identity copy rejected!
      const identityCheater = makeWorker(
        'cuda',
        directClient,
        stealthPayouts[4],
        makeQuantExecutor({ backend: 'cuda', refWeights, identityCopyOnly: true }),
      );
      const idCheatRes = await identityCheater.runOnce(quantHash);
      assert.equal(idCheatRes.status, 'submitted');
      assert.equal(idCheatRes.outcome.accepted, false);
      assert.ok(
        idCheatRes.outcome.reason?.startsWith('gate2:'),
        `Expected Gate 2 rejection for identity-copy cheater, got ${idCheatRes.outcome.reason}`,
      );

      // 5b. Quantization Gate 3 anti-cheat: cheater corrupting null-space column fails Gate 3 secret held-out probe!
      const quantCheater = makeWorker(
        'cuda',
        directClient,
        stealthPayouts[4],
        makeQuantExecutor({ backend: 'cuda', refWeights, corruptHeldoutColumn: true }),
      );
      const cheatQuantRes = await quantCheater.runOnce(quantHash);
      assert.equal(cheatQuantRes.status, 'submitted');
      assert.equal(cheatQuantRes.outcome.accepted, false);
      assert.ok(
        cheatQuantRes.outcome.reason?.startsWith('gate3:'),
        `Expected Gate 3 rejection for null-space quant cheater, got ${cheatQuantRes.outcome.reason}`,
      );
      assert.equal(coordinator.getWorkerReputation(quantCheater.workerAnonId)?.choked, true);

      // 5c. Honest quantization worker passes all 3 gates over 2-hop relay!
      const quantHonest = makeWorker(
        'vulkan_tf',
        relayedClient,
        stealthPayouts[2],
        makeQuantExecutor({ backend: 'vulkan_tf', refWeights, corruptHeldoutColumn: false }),
      );
      const honestQuantRes = await quantHonest.runOnce(quantHash);
      assert.equal(honestQuantRes.status, 'submitted');
      assert.equal(honestQuantRes.outcome.accepted, true);
      assert.equal(coordinator.getJobProgress(quantHash).jobCompleted, true);
      const quantAtts = evaluator.getAcceptedAttestations(quantHash);
      assert.equal(quantAtts.length, 1);
      assert.equal(quantAtts[0].amountUsdc, 500_000n);
      assert.equal(quantAtts[0].slotHash, computeSlotHash(quantHash, 0, 0));

      // 6. Deep zero-log audit: inspect EVERY nested key in EVERY emitted JSON log record + zero IP/wallet leakage!
      assert.ok(logLines.length > 0);
      for (const line of logLines) {
        const parsed = JSON.parse(line);
        for (const key of collectNestedKeys(parsed)) {
          assert.equal(isForbiddenLogKey(key), false, `Forbidden log key emitted: ${key}`);
        }
        assert.doesNotMatch(line, /127\.0\.0\.1/);
        for (const addr of stealthPayouts) {
          assert.equal(line.toLowerCase().includes(addr.toLowerCase()), false, `Stealth payout leaked in log: ${addr}`);
        }
      }
    } finally {
      if (preemptTimer) clearTimeout(preemptTimer);
      if (adapterServer) await new Promise((resolve) => adapterServer.close(() => resolve()));
      if (hop1) await hop1.stop();
      if (server) await server.stop();
      coordinator.destroy();
      evaluator.destroy?.();
      aggregator.destroy();
    }
  });

  it('Fail-closed hardware_tee, federated_local_data, SSRF stubbed-fetch guard, TOPK_INT8_BLK64 sparse training, and krum_median honest/Byzantine quorums', async () => {
    const sponsorKey = generateWitnessKeyPair();
    const verifierKey = generateWitnessKeyPair();
    const teeWitnessKey = generateWitnessKeyPair();
    const attackerWitnessKey = generateWitnessKeyPair();
    const nowUnix = Math.floor(Date.now() / 1000);
    const pinnedMeasurement = createHash('sha256').update('tensorfold-v1.5.0-nvidia-cc-tdx-measurement').digest('hex');
    const rawQuote = Buffer.from('nvidia-cc-tdx-hardware-quote-v1', 'utf8');
    const validQuote = {
      platform: 'nvidia_cc_tdx',
      measurementSha256: pinnedMeasurement,
      enclavePubKeyHex: deriveTeeEnclaveBindingHex(teeWitnessKey.publicKeyBytes),
      quoteHashHex: createHash('sha256').update(rawQuote).digest('hex'),
      quoteBase64: rawQuote.toString('base64'),
      issuedAtUnix: nowUnix - 5,
      expiresAtUnix: nowUnix + 600,
    };

    const teeManifest = signForgeManifest(
      {
        version: 1,
        jobId: 'forge-e2e-private-tee',
        modelId: 'org/private-enterprise-70b',
        modelCommitSha: 'c'.repeat(40),
        weightsMerkleRoot: 'd'.repeat(64),
        workloadKind: 'calib_stats',
        slotCount: 1,
        slotSpec: { shardCount: 1, hiddenDim: 8, sampleCount: 4 },
        bountyPerSlotUsdc: 400_000n,
        escrowContract: ESCROW_ADDR,
        escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
        escrowSaltHex: `0x${'33'.repeat(32)}`,
        chainId: CHAIN_ID,
        maxLeaseMs: 60_000,
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: true,
          minQuorumVerifiers: 1,
        },
        allowedBackends: ['cuda'],
        minFreeMemMib: 4096,
        requiredPrivacyTier: 'hardware_tee',
        requiredTeeMeasurements: [pinnedMeasurement],
        sponsorPubKeyHex: sponsorKey.publicKeyHex,
        createdAtUnix: nowUnix - 10,
        expiresAtUnix: nowUnix + 3600,
      },
      sponsorKey,
    );
    const teeJobHash = computeForgeManifestHash(teeManifest);
    const teeVerifier = new ForgeVerifier({ manifest: teeManifest, manifestHash: teeJobHash, verifierSigner: verifierKey });

    const fedManifest = signForgeManifest(
      {
        version: 1,
        jobId: 'forge-e2e-federated',
        modelId: 'org/private-fed-lora',
        modelCommitSha: 'e'.repeat(40),
        weightsMerkleRoot: 'f'.repeat(64),
        workloadKind: 'calib_stats',
        slotCount: 1,
        slotSpec: { shardCount: 1, hiddenDim: 8, sampleCount: 4 },
        bountyPerSlotUsdc: 300_000n,
        escrowContract: ESCROW_ADDR,
        escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
        escrowSaltHex: `0x${'44'.repeat(32)}`,
        chainId: CHAIN_ID,
        maxLeaseMs: 60_000,
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
        allowedBackends: ['mlx_tf'],
        minFreeMemMib: 4096,
        requiredPrivacyTier: 'federated_local_data',
        sponsorPubKeyHex: sponsorKey.publicKeyHex,
        createdAtUnix: nowUnix - 10,
        expiresAtUnix: nowUnix + 3600,
      },
      sponsorKey,
    );
    const fedJobHash = computeForgeManifestHash(fedManifest);
    const fedVerifier = new ForgeVerifier({ manifest: fedManifest, manifestHash: fedJobHash, verifierSigner: verifierKey });

    const evaluator = createForgeSubmissionEvaluator([
      { manifest: teeManifest, verifier: teeVerifier },
      { manifest: fedManifest, verifier: fedVerifier },
    ]);

    // 1. Fail-closed SSRF guard: stubbed fetch MUST NOT be called on loopback or cloud metadata origins.
    let ssrfFetchCalled = false;
    const ssrfClient = new ForgeHttpClient({
      baseUrl: 'http://169.254.169.254',
      timeoutMs: 2_000,
      fetchImpl: async () => {
        ssrfFetchCalled = true;
        throw new Error('unexpected fetch call');
      },
    });
    await assert.rejects(() => ssrfClient.health(), (err) => err?.code === 'BlockedOrigin');
    assert.equal(ssrfFetchCalled, false);

    // 2. Unconfigured verifyTeeQuote fails closed (never trusts self-declared JSON!).
    const unconfiguredCoord = new ForgeCoordinator({ onEvaluateSubmission: evaluator.evaluate });
    unconfiguredCoord.registerJob(teeManifest);
    assert.throws(() => unconfiguredCoord.claimSlot({
      jobHash: teeJobHash,
      workerAnonId: 'tee-without-verifier',
      backend: 'cuda',
      freeMemMib: 32_768,
      claimRequestId: 'unconf-1',
      privacyTier: 'hardware_tee',
      teeAttestation: validQuote,
    }));

    const coordinator = new ForgeCoordinator({
      verifyTeeQuote: (quote) => quote.platform === 'nvidia_cc_tdx' && quote.quoteHashHex === validQuote.quoteHashHex,
      onEvaluateSubmission: evaluator.evaluate,
    });
    coordinator.registerJob(teeManifest);
    coordinator.registerJob(fedManifest);

    let server = null;
    try {
      server = new ForgeHttpServer({ coordinator, host: '127.0.0.1', port: 0, allowLocalRelayTargets: true });
      await server.start();
      const client = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true, timeoutMs: 5_000 });

      // Consumer zero_log_ephemeral worker MUST be rejected with HTTP 403 on hardware_tee AND federated_local_data.
      await assert.rejects(
        () => client.claimSlot({
          jobHash: teeJobHash,
          workerAnonId: 'consumer-linux-root-worker',
          backend: 'cuda',
          freeMemMib: 32_768,
          claimRequestId: 'non-tee-attempt-1',
          privacyTier: 'zero_log_ephemeral',
        }),
        (err) => err?.statusCode === 403,
      );
      await assert.rejects(
        () => client.claimSlot({
          jobHash: fedJobHash,
          workerAnonId: 'non-federated-mac',
          backend: 'mlx_tf',
          freeMemMib: 32_768,
          claimRequestId: 'non-fed-attempt-1',
          privacyTier: 'zero_log_ephemeral',
        }),
        (err) => err?.statusCode === 403,
      );

      // Expired TEE quote MUST be rejected with HTTP 403.
      await assert.rejects(
        () => client.claimSlot({
          jobHash: teeJobHash,
          workerAnonId: 'expired-tee-worker',
          backend: 'cuda',
          freeMemMib: 32_768,
          claimRequestId: 'expired-tee-1',
          privacyTier: 'hardware_tee',
          teeAttestation: { ...validQuote, issuedAtUnix: nowUnix - 600, expiresAtUnix: nowUnix - 1 },
        }),
        (err) => err?.statusCode === 403,
      );

      // P1-4A negative test: non-TEE attacker replaying a valid hardware TEE quote with a different witness key MUST be rejected at Gate 1!
      const teeQuoteReplayer = new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: '0x000000000000000000000000000000000000bad9',
        witnessKeyPair: attackerWitnessKey,
        client,
        allowSimulatedExecutor: true,
        privacyTier: 'hardware_tee',
        teeAttestation: validQuote,
      });
      const replayRes = await teeQuoteReplayer.runOnce(teeJobHash);
      assert.equal(replayRes.status, 'submitted');
      assert.equal(replayRes.outcome.accepted, false);
      assert.ok(
        replayRes.outcome.reason?.startsWith('gate1:InvalidWitness'),
        `Expected gate1:InvalidWitness for TEE quote replay attacker, got ${replayRes.outcome.reason}`,
      );
      assert.equal(coordinator.isWorkerChoked(teeQuoteReplayer.workerAnonId), true);
      assert.equal(evaluator.getAcceptedAttestations(teeJobHash).length, 0);

      // Attested NVIDIA CC + Intel TDX worker succeeds with real ForgePreemptionGate readSignals & listRunningProcesses callbacks!
      let readSignalsInvoked = false;
      let listRunningProcessesInvoked = false;
      const teeWorker = new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: '0x0000000000000000000000000000000000009999',
        witnessKeyPair: teeWitnessKey,
        client,
        allowSimulatedExecutor: true,
        privacyTier: 'hardware_tee',
        teeAttestation: validQuote,
        preemptionGate: new ForgePreemptionGate({
          listRunningProcesses: () => {
            listRunningProcessesInvoked = true;
            return [];
          },
          readSignals: () => {
            readSignalsInvoked = true;
            return {
              activeInferenceCount: 0,
              thermalState: 'nominal',
              onBattery: false,
              batteryPct: 100,
              totalMemMib: 65_536,
              activeMemMib: 4_096,
              jobBudgetMib: 8_192,
              gpuUtilPct: 10,
            };
          },
        }),
      });
      const res = await teeWorker.runOnce(teeJobHash);
      assert.equal(readSignalsInvoked, true, 'ForgePreemptionGate readSignals callback must execute');
      assert.equal(listRunningProcessesInvoked, true, 'ForgePreemptionGate listRunningProcesses callback must execute');
      assert.equal(res.status, 'submitted');
      assert.equal(res.outcome.accepted, true);
      assert.equal(evaluator.getAcceptedAttestations(teeJobHash).length, 1);

      // Federated local-data worker succeeds on federated_local_data job!
      const fedWorker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: '0x0000000000000000000000000000000000009998',
        client,
        allowSimulatedExecutor: true,
        privacyTier: 'federated_local_data',
      });
      const fedRes = await fedWorker.runOnce(fedJobHash);
      assert.equal(fedRes.status, 'submitted');
      assert.equal(fedRes.outcome.accepted, true);
      assert.equal(evaluator.getAcceptedAttestations(fedJobHash).length, 1);

      // 3. P1-3 & P2-7: Sparse TOPK_INT8_BLK64 DiLoCo training submission passing ForgeVerifier + StreamingDiLoCoAggregator!
      const sparseParams = 64;
      const sparseInitW = new Float32Array(sparseParams).fill(2.0);
      const sparseTargetW = new Float32Array(sparseParams).fill(0.5);
      for (let i = 0; i < 16; i++) sparseInitW[i] = 4.0;
      const sparseInitLoss = quadraticLoss(sparseInitW, sparseTargetW);
      const sparseManifest = signForgeManifest(
        {
          version: 1,
          jobId: 'forge-e2e-topk-sparse',
          modelId: 'tensorfold/sparse-diloco-7b',
          modelCommitSha: '1'.repeat(40),
          weightsMerkleRoot: '2'.repeat(64),
          workloadKind: 'disagg_train',
          slotCount: 1,
          slotSpec: {
            totalParams: sparseParams,
            innerSteps: 8,
            targetQuorum: 1,
            overcommitExtra: 0,
            outerLr: 0.3,
            outerMomentum: 0.5,
            maxRounds: 1,
            byzantineMode: 'trimmed_mean',
            maxByzantineFraction: 0.25,
          },
          bountyPerSlotUsdc: 150_000n,
          escrowContract: ESCROW_ADDR,
          escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
          escrowSaltHex: `0x${'55'.repeat(32)}`,
          chainId: CHAIN_ID,
          maxLeaseMs: 60_000,
          verificationPolicy: {
            minGradL2Norm: 0.1,
            maxGradL2Norm: 200,
            requireHeldoutChallenge: true,
            requireWitness: true,
            requireConfidential: false,
            minQuorumVerifiers: 1,
          },
          allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
          minFreeMemMib: 4096,
          sponsorPubKeyHex: sponsorKey.publicKeyHex,
          createdAtUnix: nowUnix - 10,
          expiresAtUnix: nowUnix + 3600,
        },
        sponsorKey,
      );
      const sparseHash = computeForgeManifestHash(sparseManifest);
      const sparseAgg = new StreamingDiLoCoAggregator({ manifest: sparseManifest, manifestHash: sparseHash, initialWeights: sparseInitW });
      const sparseVer = new ForgeVerifier({ manifest: sparseManifest, manifestHash: sparseHash, verifierSigner: verifierKey });
      evaluator.registerPipeline({
        manifest: sparseManifest,
        verifier: sparseVer,
        aggregator: sparseAgg,
        disaggProbeStepSize: 0.1,
        disaggMaxAllowedLossDelta: 0.0,
        disaggTrainLossProbe: (candidate) => quadraticLoss(candidate, sparseTargetW),
      });
      coordinator.registerJob(sparseManifest);
      const sparseWorker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: '0x0000000000000000000000000000000000009997',
        client,
        executor: makeDiLoCoExecutor({
          backend: 'mlx_tf',
          getWeights: () => sparseAgg.getWeightsSnapshot(),
          target: sparseTargetW,
          gradMode: TF_GRAD_MODE.TOPK_INT8_BLK64,
          topK: 16,
        }),
      });
      const sparseCycle = await sparseWorker.runOnce(sparseHash);
      assert.equal(sparseCycle.status, 'submitted');
      assert.equal(sparseCycle.outcome.accepted, true, `TOPK_INT8_BLK64 rejected: ${sparseCycle.outcome.reason ?? 'none'}`);
      assert.equal(sparseAgg.roundIndex, 1);
      assert.ok(quadraticLoss(sparseAgg.getWeightsSnapshot(), sparseTargetW) < sparseInitLoss);
      assert.equal(evaluator.getAcceptedAttestations(sparseHash).length, 1);
      sparseAgg.destroy();

      // 4. P2-7: krum_median 100% honest quorum (5 honest -> 0 choked, 5 attestations) AND krum_median Byzantine outlier rejection!
      const krumParams = 32;
      const krumInitW = new Float32Array(krumParams).fill(3.0);
      const krumTargetW = new Float32Array(krumParams).fill(-1.0);
      const krumManifest = signForgeManifest(
        {
          version: 1,
          jobId: 'forge-e2e-krum-median',
          modelId: 'tensorfold/krum-diloco-7b',
          modelCommitSha: '5'.repeat(40),
          weightsMerkleRoot: '6'.repeat(64),
          workloadKind: 'disagg_train',
          slotCount: 5,
          slotSpec: {
            totalParams: krumParams,
            innerSteps: 4,
            targetQuorum: 5,
            overcommitExtra: 0,
            outerLr: 0.25,
            outerMomentum: 0.5,
            maxRounds: 2,
            byzantineMode: 'krum_median',
            maxByzantineFraction: 0.25,
          },
          bountyPerSlotUsdc: 100_000n,
          escrowContract: ESCROW_ADDR,
          escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
          escrowSaltHex: `0x${'66'.repeat(32)}`,
          chainId: CHAIN_ID,
          maxLeaseMs: 60_000,
          verificationPolicy: {
            minGradL2Norm: 0.1,
            maxGradL2Norm: 500,
            requireHeldoutChallenge: false,
            requireWitness: true,
            requireConfidential: false,
            minQuorumVerifiers: 1,
          },
          allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
          minFreeMemMib: 4096,
          sponsorPubKeyHex: sponsorKey.publicKeyHex,
          createdAtUnix: nowUnix - 10,
          expiresAtUnix: nowUnix + 3600,
        },
        sponsorKey,
      );
      const krumHash = computeForgeManifestHash(krumManifest);
      const krumAgg = new StreamingDiLoCoAggregator({ manifest: krumManifest, manifestHash: krumHash, initialWeights: krumInitW });
      const krumVer = new ForgeVerifier({ manifest: krumManifest, manifestHash: krumHash, verifierSigner: verifierKey });
      evaluator.registerPipeline({ manifest: krumManifest, verifier: krumVer, aggregator: krumAgg });
      coordinator.registerJob(krumManifest);

      const krumHonestWorkers = [0, 1, 2, 3, 4].map((idx) =>
        new ForgeWorkerDaemon({
          backend: idx % 3 === 0 ? 'mlx_tf' : idx % 3 === 1 ? 'cuda' : 'vulkan_tf',
          payoutAddress: `0x000000000000000000000000000000000000c00${idx + 1}`,
          client,
          executor: makeDiLoCoExecutor({
            backend: idx % 3 === 0 ? 'mlx_tf' : idx % 3 === 1 ? 'cuda' : 'vulkan_tf',
            getWeights: () => krumAgg.getWeightsSnapshot(),
            target: krumTargetW,
          }),
        }),
      );
      const krumOutlier = new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: '0x000000000000000000000000000000000000bad5',
        client,
        executor: makeDiLoCoExecutor({
          backend: 'cuda',
          getWeights: () => krumAgg.getWeightsSnapshot(),
          target: krumTargetW,
          poisonMode: 'krum_outlier',
        }),
      });

      // Round 0: 5 honest workers -> 0 honest workers choked, 5 attestations minted!
      const lossBeforeR0 = quadraticLoss(krumAgg.getWeightsSnapshot(), krumTargetW);
      for (const w of krumHonestWorkers) {
        const r = await w.runOnce(krumHash);
        assert.equal(r.status, 'submitted');
        assert.equal(r.outcome.accepted, true);
      }
      assert.equal(krumAgg.roundIndex, 1);
      assert.equal(evaluator.getAcceptedAttestations(krumHash).length, 5);
      for (const w of krumHonestWorkers) {
        assert.equal(coordinator.isWorkerChoked(w.workerAnonId), false, 'Honest krum_median worker must NOT be choked');
      }
      const lossAfterR0 = quadraticLoss(krumAgg.getWeightsSnapshot(), krumTargetW);
      assert.ok(lossAfterR0 < lossBeforeR0);

      // Round 1: 1 Byzantine outlier + 4 honest workers -> krum_median rejects & chokes outlier, mints 4 honest attestations (total 9)!
      const outlierCycle = await krumOutlier.runOnce(krumHash);
      assert.equal(outlierCycle.status, 'submitted');
      assert.equal(outlierCycle.outcome.accepted, true); // buffered pending quorum
      for (let i = 0; i < 4; i++) {
        const r = await krumHonestWorkers[i].runOnce(krumHash);
        assert.equal(r.status, 'submitted');
        assert.equal(r.outcome.accepted, true);
      }
      assert.equal(krumAgg.roundIndex, 2);
      assert.equal(coordinator.getJobProgress(krumHash).jobCompleted, true);
      assert.equal(coordinator.isWorkerChoked(krumOutlier.workerAnonId), true, 'Byzantine krum_median outlier MUST be choked');
      for (let i = 0; i < 4; i++) {
        assert.equal(coordinator.isWorkerChoked(krumHonestWorkers[i].workerAnonId), false);
      }
      const krumAtts = evaluator.getAcceptedAttestations(krumHash);
      assert.equal(krumAtts.length, 9);
      for (const att of krumAtts) {
        assert.notEqual(att.payoutRecipient.toLowerCase(), '0x000000000000000000000000000000000000bad5');
      }
      assert.ok(quadraticLoss(krumAgg.getWeightsSnapshot(), krumTargetW) < lossAfterR0);
      krumAgg.destroy();
    } finally {
      if (server) await server.stop();
      coordinator.destroy();
      unconfiguredCoord.destroy();
      evaluator.destroy?.();
    }
  });

  it('Separate-process multi-round checkpoint consumption, disconnect/reconnect receipt retrieval, throwing observer isolation, and cancelled spare worker abort', async () => {
    const sponsorKey = generateWitnessKeyPair();
    const verifierKey = generateWitnessKeyPair();
    const nowUnix = Math.floor(Date.now() / 1000);
    const totalParams = 16;
    const initialWeights = new Float32Array(totalParams).fill(4.0);
    const targetWeights = new Float32Array(totalParams).fill(1.0);

    const manifest = signForgeManifest(
      {
        version: 1,
        jobId: 'forge-e2e-multiproc-ckpt',
        modelId: 'tensorfold/checkpoint-test-7b',
        modelCommitSha: MODEL_COMMIT_SHA,
        weightsMerkleRoot: 'a'.repeat(64),
        workloadKind: 'disagg_train',
        slotCount: 3,
        slotSpec: {
          totalParams,
          innerSteps: 4,
          targetQuorum: 2,
          overcommitExtra: 1,
          outerLr: 0.5,
          outerMomentum: 0.5,
          maxRounds: 2,
          byzantineMode: 'trimmed_mean',
          maxByzantineFraction: 0.25,
        },
        bountyPerSlotUsdc: 200_000n,
        escrowContract: ESCROW_ADDR,
        escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
        escrowSaltHex: DEFAULT_ESCROW_SALT,
        chainId: CHAIN_ID,
        maxLeaseMs: 60_000,
        verificationPolicy: {
          minGradL2Norm: 0.01,
          maxGradL2Norm: 500,
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
        allowedBackends: ['cuda', 'mlx_tf'],
        minFreeMemMib: 1024,
        sponsorPubKeyHex: sponsorKey.publicKeyHex,
        createdAtUnix: nowUnix - 10,
        expiresAtUnix: nowUnix + 3600,
      },
      sponsorKey,
    );
    const jobHash = computeForgeManifestHash(manifest);
    const verifier = new ForgeVerifier({ manifest, manifestHash: jobHash, verifierSigner: verifierKey });
    const aggregator = new StreamingDiLoCoAggregator({ manifest, manifestHash: jobHash, initialWeights });

    // Intentionally fail BOTH onSlotAttested and onRoundCompleted on their first invocations to prove decoupled isolation + retry!
    let slotCallbackFailures = 0;
    let roundCallbackFailures = 0;
    const observedSlotMetas = [];
    const observedRounds = [];
    const notificationErrors = [];

    const evaluator = createForgeSubmissionEvaluator([
      {
        manifest,
        verifier,
        aggregator,
        onSlotAttested(_att, meta) {
          if (slotCallbackFailures === 0) {
            slotCallbackFailures += 1;
            throw new Error('transient receipt indexer offline');
          }
          observedSlotMetas.push(meta);
        },
        onRoundCompleted(round) {
          if (roundCallbackFailures === 0) {
            roundCallbackFailures += 1;
            throw new Error('transient checkpoint archive offline');
          }
          observedRounds.push(round.roundIndex);
        },
        onNotificationError(err, event) {
          notificationErrors.push({ kind: event.kind, msg: err.message });
        },
      },
    ]);

    const coordinator = new ForgeCoordinator({ onEvaluateSubmission: evaluator.evaluate });
    coordinator.registerJob(manifest);
    const round0Ckpt = evaluator.getInitialRoundCheckpoint(jobHash);
    assert.ok(round0Ckpt);
    coordinator.setRoundCheckpoint(jobHash, 0, round0Ckpt.weights, round0Ckpt.checkpointSha256);

    let server = null;
    try {
      server = new ForgeHttpServer({ coordinator, host: '127.0.0.1', port: 0, allowLocalRelayTargets: true });
      await server.start();
      const client = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true, timeoutMs: 5_000 });

      // Default omitted executor MUST fail closed (no silent simulation!).
      assert.throws(() => new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: '0x000000000000000000000000000000000000d001',
        client,
      }));

      // Helper: run one real separate Node.js child process that fetches the round checkpoint over HTTP,
      // runs real gradient computation on those fetched weights, submits, and exits (disconnects)!
      const runChildWorker = async (payoutHex) => {
        const forgeEntry = resolve('packages/forge/dist/src/index.js');
        const coreEntry = resolve('packages/core/dist/src/index.js');
        const script = `
          import { createHash, randomBytes } from 'node:crypto';
          import { pathToFileURL } from 'node:url';
          const core = await import(pathToFileURL(${JSON.stringify(coreEntry)}).href);
          const forge = await import(pathToFileURL(${JSON.stringify(forgeEntry)}).href);
          const client = new forge.ForgeHttpClient({ baseUrl: ${JSON.stringify(server.baseUrl)}, allowPrivateAddresses: true, timeoutMs: 5000 });
          let fetchedCkpt = null;
          const executor = {
            backend: 'cuda',
            async executeSlot(ctx) {
              fetchedCkpt = await ctx.getRoundCheckpoint();
              if (!fetchedCkpt) throw new Error('missing round checkpoint');
              const delta = new Float32Array(fetchedCkpt.weights.length);
              for (let i = 0; i < delta.length; i++) delta[i] = Math.fround(fetchedCkpt.weights[i] - 1.0);
              const frame = forge.encodePseudoGradient({
                values: delta,
                mode: forge.TF_GRAD_MODE.DENSE_INT8_BLK64,
                stepIndex: ctx.lease.roundIndex,
                innerSteps: ctx.manifest.slotSpec.innerSteps,
              });
              const witnessPath = forge.buildCanonicalForgeWitnessPath(ctx.manifest, 'cuda');
              const witnessDigestHex = createHash('sha256')
                .update(ctx.manifest.modelId + ':' + ctx.manifest.modelCommitSha + ':cuda:' + witnessPath)
                .digest('hex');
              const artifactBytes = forge.signAndPackForgeArtifact({
                jobHash: ctx.lease.jobHash,
                slotIndex: ctx.lease.slotIndex,
                roundIndex: ctx.lease.roundIndex,
                workloadKind: 'disagg_train',
                workerAnonId: ctx.workerAnonId,
                workerPayoutAddress: ctx.payoutAddress,
                backend: 'cuda',
                nonceHex: randomBytes(16).toString('hex'),
                timestampMs: Date.now(),
                witnessPath,
                witnessDigestHex,
                witnessSigningPubKeyHex: ctx.witnessKeyPair.publicKeyHex,
                witnessInstanceHex: ctx.witnessInstanceHex,
                witnessEpoch: ctx.witnessEpoch,
                promptTokens: 32,
                completionTokens: 16,
                topkLogitSha256: core.hashTopkLogits([[{ tokenId: ctx.lease.roundIndex, logit: 2.0 }]]),
                tensors: [{ name: 'grad_frame', dtype: 'u8', shape: [frame.byteLength], data: frame }],
              }, ctx.witnessKeyPair);
              return { artifactBytes };
            },
          };
          const daemon = new forge.ForgeWorkerDaemon({ backend: 'cuda', payoutAddress: ${JSON.stringify(payoutHex)}, client, executor });
          const res = await daemon.runOnce(${JSON.stringify(jobHash)});
          process.stdout.write(JSON.stringify({
            workerAnonId: daemon.workerAnonId,
            status: res.status,
            leaseId: res.leaseId,
            roundIndex: res.roundIndex,
            accepted: res.outcome?.accepted,
            roundClosed: res.outcome?.roundClosed,
            hasNextRound: res.outcome ? Object.prototype.hasOwnProperty.call(res.outcome, 'nextRound') : false,
            nextRound: res.outcome?.nextRound,
            checkpointSha256: fetchedCkpt?.checkpointSha256,
            firstWeight: fetchedCkpt?.weights?.[0],
          }));
        `;
        const { stdout } = await execFile(process.execPath, ['--input-type=module', '-e', script], {
          timeout: 10_000,
        });
        return JSON.parse(stdout);
      };

      // Round 0 Worker 1 (separate process): consumes Round 0 checkpoint, submits, disconnects before quorum!
      const r0w1 = await runChildWorker('0x000000000000000000000000000000000000e001');
      assert.equal(r0w1.status, 'submitted');
      assert.equal(r0w1.accepted, true);
      assert.equal(r0w1.roundClosed, false);
      assert.equal(r0w1.checkpointSha256, round0Ckpt.checkpointSha256);
      assert.equal(r0w1.firstWeight, 4.0);

      // Start a slow spare worker on slot 1 that will get cancelled when Worker 2 closes Round 0 on slot 2!
      let spareSubmitted = false;
      const spareClient = {
        ...client,
        listManifests: (s) => client.listManifests(s),
        claimSlot: (r, s) => client.claimSlot(r, s),
        heartbeatLease: (l, w, s) => client.heartbeatLease(l, w, s),
        releaseLease: (l, w, s) => client.releaseLease(l, w, s),
        submitArtifact: async (l, w, a, s) => {
          spareSubmitted = true;
          return client.submitArtifact(l, w, a, s);
        },
      };
      let spareStartedResolve;
      const spareStarted = new Promise((r) => { spareStartedResolve = r; });
      const spareWorker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: '0x000000000000000000000000000000000000e099',
        client: spareClient,
        heartbeatIntervalMs: 25,
        executor: {
          backend: 'mlx_tf',
          async executeSlot(ctx) {
            spareStartedResolve();
            await new Promise((resolve, reject) => {
              const t = setTimeout(resolve, 4_000);
              ctx.signal.addEventListener('abort', () => { clearTimeout(t); reject(new Error('aborted')); }, { once: true });
            });
            throw new Error('should have been cancelled before completing');
          },
        },
      });
      const sparePromise = spareWorker.runOnce(jobHash);
      await spareStarted;

      // Round 0 Worker 2 (separate process) closes Round 0 (targetQuorum = 2)!
      const r0w2 = await runChildWorker('0x000000000000000000000000000000000000e002');
      assert.equal(r0w2.status, 'submitted');
      assert.equal(r0w2.accepted, true);
      assert.equal(r0w2.roundClosed, true);
      assert.equal(r0w2.nextRound, 1);

      // Slow spare worker MUST abort immediately upon LeaseClosed heartbeat and NEVER call submitArtifact!
      const spareRes = await sparePromise;
      assert.equal(spareRes.status, 'cancelled');
      assert.equal(spareSubmitted, false, 'Cancelled worker must abort before submitting');

      // Observer exceptions MUST NOT desync coordinator and aggregator or penalize workers!
      assert.equal(coordinator.getJobProgress(jobHash).currentRound, 1);
      assert.equal(aggregator.roundIndex, 1);
      assert.equal(coordinator.getWorkerReputation(r0w1.workerAnonId).rejectedCount, 0);
      assert.equal(coordinator.getWorkerReputation(r0w2.workerAnonId).rejectedCount, 0);
      assert.equal(notificationErrors.length, 2);
      assert.equal(evaluator.getPendingNotificationCount(), 2);
      const retried = evaluator.retryFailedNotifications();
      assert.equal(retried.succeeded, 2);
      assert.equal(retried.remaining, 0);
      assert.equal(observedSlotMetas.length, 2);
      assert.deepEqual(observedRounds, [0]);
      // Durable metadata for BOTH early and closing slots must have valid 64-hex artifactSha256Hex (never erased!).
      for (const meta of observedSlotMetas) {
        assert.match(meta.artifactSha256Hex, /^[0-9a-f]{64}$/);
        assert.equal(meta.roundIndex, 0);
      }

      // Reconnect Client 1 (after child process exited) and retrieve Worker 1's final receipt over HTTP!
      const reconnectClient = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true, timeoutMs: 5_000 });
      const w1Receipt = await reconnectClient.getLeaseReceipt(r0w1.leaseId, r0w1.workerAnonId);
      assert.equal(w1Receipt.status, 'attested');
      assert.equal(w1Receipt.attestation.amountUsdc, 200_000n);
      assert.equal(w1Receipt.attestation.payoutRecipient, '0x000000000000000000000000000000000000e001');
      // Worker 2 MUST be rejected (HTTP 403) when trying to read Worker 1's receipt!
      await assert.rejects(
        () => reconnectClient.getLeaseReceipt(r0w1.leaseId, r0w2.workerAnonId),
        (err) => err?.statusCode === 403,
      );

      // Round 1: Spawn TWO fresh separate child processes — BOTH must consume the UPDATED Round 1 checkpoint produced by Round 0!
      const expectedRound1Ckpt = coordinator.getRoundCheckpoint(jobHash, 1);
      assert.notEqual(expectedRound1Ckpt.checkpointSha256, round0Ckpt.checkpointSha256);
      assert.ok(expectedRound1Ckpt.weights[0] < 4.0, `Round 1 weights must have descended from 4.0, got ${expectedRound1Ckpt.weights[0]}`);

      const r1w1 = await runChildWorker('0x000000000000000000000000000000000000e003');
      assert.equal(r1w1.status, 'submitted');
      assert.equal(r1w1.roundIndex, 1);
      assert.equal(r1w1.checkpointSha256, expectedRound1Ckpt.checkpointSha256);
      assert.equal(r1w1.firstWeight, expectedRound1Ckpt.weights[0]);

      const r1w2 = await runChildWorker('0x000000000000000000000000000000000000e004');
      assert.equal(r1w2.status, 'submitted');
      assert.equal(r1w2.accepted, true);
      assert.equal(r1w2.roundClosed, true);
      // Finding #9: Final round MUST omit nextRound!
      assert.equal(r1w2.hasNextRound, false, 'Final completed round must omit nextRound');
      assert.equal(coordinator.getJobProgress(jobHash).jobCompleted, true);
    } finally {
      if (server) await server.stop();
      coordinator.destroy();
      evaluator.destroy?.();
      aggregator.destroy();
    }
  });

  it('Live local Anvil ForgeEscrow.sol 2-of-3 quorum settlement: createJob -> 2 verifiers 10s apart -> on-chain claimSlotPayout -> stealth worker receives USDC', async () => {
    // Standard Anvil deterministic local test accounts (zero real funds / zero real keys).
    const ANVIL_CHAIN_ID = 31337;
    const SPONSOR_PK = '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80';
    const SPONSOR_ADDR = '0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266';
    const VERIFIER1_PK = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d';
    const VERIFIER1_ADDR = '0x70997970C51812dc3A010C7d01b50e0d17dc79C8';
    const VERIFIER2_PK = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
    const VERIFIER2_ADDR = '0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC';
    const VERIFIER3_ADDR = '0x90F79bf6EB2c4f870365E785982E1f101E93b906';
    const SLASH_SINK_ADDR = '0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65';
    const STEALTH_WORKER_ADDR = '0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc';
    const RELAYER_PK = '0x4bbbf85ce3377467afe5d46f804f221813b2bb87f24d81f60f1fcdbf7cbf4356';

    // Pick a free loopback port for Anvil.
    const anvilPort = await new Promise((resolvePort, rejectPort) => {
      const probe = net.createServer();
      probe.once('error', rejectPort);
      probe.listen(0, '127.0.0.1', () => {
        const port = probe.address().port;
        probe.close(() => resolvePort(port));
      });
    });
    const rpcUrl = `http://127.0.0.1:${anvilPort}`;

    // Ensure compiled contract bytecode exists.
    await execFile('forge', ['build'], { cwd: resolve('contracts/forge'), timeout: 30_000 });
    const mockUsdcArt = JSON.parse(await readFile(resolve('contracts/forge/out/ForgeEscrow.t.sol/MockUSDC.json'), 'utf8'));
    const escrowArt = JSON.parse(await readFile(resolve('contracts/forge/out/ForgeEscrow.sol/ForgeEscrow.json'), 'utf8'));

    const anvil = spawn('anvil', ['--host', '127.0.0.1', '--port', String(anvilPort), '--chain-id', String(ANVIL_CHAIN_ID), '--silent'], {
      stdio: 'ignore',
    });

    const waitAnvilReady = async () => {
      const deadline = Date.now() + 8_000;
      while (Date.now() < deadline) {
        try {
          const { stdout } = await execFile('cast', ['chain-id', '--rpc-url', rpcUrl], { timeout: 1_500 });
          if (stdout.trim() === String(ANVIL_CHAIN_ID)) return;
        } catch {
          await new Promise((r) => setTimeout(r, 100));
        }
      }
      throw new Error('Anvil failed to start within 8s');
    };

    let coordinator = null;
    let evaluator = null;
    try {
      await waitAnvilReady();

      // 1. Deploy MockUSDC and ForgeEscrow(usdc, slashSink).
      const deployContract = async (bytecodeHex, ctorSig, ctorArgs) => {
        let deployData = bytecodeHex;
        if (ctorSig && ctorArgs.length > 0) {
          const { stdout: enc } = await execFile('cast', ['abi-encode', ctorSig, ...ctorArgs], { timeout: 5_000 });
          deployData = `${bytecodeHex}${enc.trim().slice(2)}`;
        }
        const { stdout } = await execFile(
          'cast',
          ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, '--json', '--create', deployData],
          { timeout: 10_000 },
        );
        const receipt = JSON.parse(stdout);
        assert.equal(receipt.status, '0x1');
        return receipt.contractAddress;
      };

      const usdcAddr = await deployContract(mockUsdcArt.bytecode.object);
      const escrowAddr = await deployContract(
        escrowArt.bytecode.object,
        'constructor(address,address,address)',
        [usdcAddr, SPONSOR_ADDR, SLASH_SINK_ADDR],
      );

      // 2. Mint 10 USDC to sponsor and approve ForgeEscrow.
      const totalBudget = 10_000_000n;
      const bountyPerSlot = 250_000n;
      await execFile('cast', ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, usdcAddr, 'mint(address,uint256)', SPONSOR_ADDR, totalBudget.toString()], { timeout: 10_000 });
      await execFile('cast', ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, usdcAddr, 'approve(address,uint256)', escrowAddr, totalBudget.toString()], { timeout: 10_000 });

      // 3. Build & sign ForgeJobManifest bound to on-chain sponsor + salt + deployed escrowAddr + Anvil chainId.
      const { stdout: latestTsOut } = await execFile('cast', ['block', 'latest', '--field', 'timestamp', '--rpc-url', rpcUrl], { timeout: 5_000 });
      const chainNowUnix = Number(latestTsOut.trim());
      const deadlineUnix = chainNowUnix + 3600;
      const saltHex = `0x${'77'.repeat(32)}`;
      const sponsorKey = generateWitnessKeyPair();
      const manifest = signForgeManifest(
        {
          version: 1,
          jobId: 'forge-anvil-2of3-e2e',
          modelId: 'tensorfold/anvil-settlement-7b',
          modelCommitSha: MODEL_COMMIT_SHA,
          weightsMerkleRoot: '9'.repeat(64),
          workloadKind: 'calib_stats',
          slotCount: 1,
          slotSpec: { shardCount: 1, hiddenDim: 8, sampleCount: 4 },
          bountyPerSlotUsdc: bountyPerSlot,
          escrowContract: escrowAddr,
          escrowSponsorAddress: SPONSOR_ADDR,
          escrowSaltHex: saltHex,
          chainId: ANVIL_CHAIN_ID,
          maxLeaseMs: 60_000,
          verificationPolicy: {
            requireHeldoutChallenge: false,
            requireWitness: true,
            requireConfidential: false,
            minQuorumVerifiers: 2,
          },
          allowedBackends: ['cuda'],
          minFreeMemMib: 1024,
          sponsorPubKeyHex: sponsorKey.publicKeyHex,
          createdAtUnix: chainNowUnix - 5,
          expiresAtUnix: deadlineUnix,
        },
        sponsorKey,
      );
      const manifestHash = computeForgeManifestHash(manifest);
      const tsEscrowJobId = deriveManifestEscrowJobId(manifest, manifestHash);

      // 4. Create the 2-of-3 job on-chain in ForgeEscrow.sol and verify on-chain computeJobId matches TypeScript byte-for-byte!
      const createParamsTuple = `(0x${manifestHash},${saltHex},${totalBudget.toString()},${bountyPerSlot.toString()},0,${deadlineUnix},2,[${VERIFIER1_ADDR},${VERIFIER2_ADDR},${VERIFIER3_ADDR}])`;
      await execFile(
        'cast',
        [
          'send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK,
          escrowAddr,
          'createJob((bytes32,bytes32,uint256,uint256,uint256,uint64,uint8,address[]))',
          createParamsTuple,
        ],
        { timeout: 10_000 },
      );
      const { stdout: onChainJobIdOut } = await execFile(
        'cast',
        ['call', '--rpc-url', rpcUrl, escrowAddr, 'computeJobId(address,bytes32,bytes32)(bytes32)', SPONSOR_ADDR, `0x${manifestHash}`, saltHex],
        { timeout: 5_000 },
      );
      assert.equal(onChainJobIdOut.trim().toLowerCase(), tsEscrowJobId);

      // 5. Stand up TWO independent verifiers (passed in REVERSE EVM address order: VERIFIER1 > VERIFIER2)
      //    with real secp256k1 signing via `cast wallet sign --no-hash`, verifying 10 seconds apart!
      const makeCastEvmSigner = (pk) => async (digestHex) => {
        const { stdout } = await execFile('cast', ['wallet', 'sign', '--no-hash', '--private-key', pk, digestHex], { timeout: 5_000 });
        return stdout.trim();
      };
      const v1 = new ForgeVerifier({
        manifest,
        manifestHash,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: VERIFIER1_ADDR,
        evmSigner: makeCastEvmSigner(VERIFIER1_PK),
      });
      const v2 = new ForgeVerifier({
        manifest,
        manifestHash,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: VERIFIER2_ADDR,
        evmSigner: makeCastEvmSigner(VERIFIER2_PK),
      });

      // Prove independent verifiers arriving 10s apart produce IDENTICAL expiry & EIP-712 digest!
      const workerKey = generateWitnessKeyPair();
      const simExec = createReferenceForgeExecutor('cuda');
      const { artifactBytes: probeBytes } = await simExec.executeSlot({
        manifest,
        lease: {
          leaseId: 'a'.repeat(32),
          jobHash: manifestHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'calib_stats',
          workerAnonId: createHash('sha256').update(workerKey.publicKeyBytes).digest('hex').slice(0, 32),
          leasedAtMs: chainNowUnix * 1000,
          expiresAtMs: (chainNowUnix + 60) * 1000,
          maxDeadlineMs: (chainNowUnix + 60) * 1000,
        },
        backend: 'cuda',
        workerAnonId: createHash('sha256').update(workerKey.publicKeyBytes).digest('hex').slice(0, 32),
        payoutAddress: STEALTH_WORKER_ADDR,
        witnessKeyPair: workerKey,
        witnessInstanceHex: 'b'.repeat(32),
        witnessEpoch: 1,
        signal: new AbortController().signal,
        effectiveMemBudgetMib: 8192,
      });
      const probeCheckA = await new ForgeVerifier({ manifest, manifestHash, verifierSigner: generateWitnessKeyPair() })
        .verifyArtifact(probeBytes, { nowMs: chainNowUnix * 1000 });
      const probeCheckB = await new ForgeVerifier({ manifest, manifestHash, verifierSigner: generateWitnessKeyPair() })
        .verifyArtifact(probeBytes, { nowMs: (chainNowUnix + 10) * 1000 });
      assert.equal(probeCheckA.ok, true);
      assert.equal(probeCheckB.ok, true);
      assert.equal(probeCheckA.attestation.expiry, probeCheckB.attestation.expiry);
      assert.equal(probeCheckA.attestation.eip712DigestHex, probeCheckB.attestation.eip712DigestHex);

      // 6. Run full runtime + coordinator with 2-of-3 quorum (verifiers deliberately in descending EVM order!).
      evaluator = createForgeSubmissionEvaluator([
        { manifest, verifiers: [v1, v2], requireOnChainQuorum: true },
      ]);
      coordinator = new ForgeCoordinator({
        onEvaluateSubmission: evaluator.evaluate,
        now: () => chainNowUnix * 1000,
      });
      coordinator.registerJob(manifest, chainNowUnix);

      const worker = new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: STEALTH_WORKER_ADDR,
        client: {
          listManifests: async () => coordinator.listManifests(),
          claimSlot: async (r) => coordinator.claimSlot({ ...r, nowMs: chainNowUnix * 1000 }),
          heartbeatLease: async (l, w) => coordinator.heartbeatLease(l, w, chainNowUnix * 1000),
          releaseLease: async (l, w) => coordinator.releaseLease(l, w),
          submitArtifact: async (l, w, b) => coordinator.submitArtifact({ leaseId: l, workerAnonId: w, artifactBytes: b, nowMs: chainNowUnix * 1000 }),
        },
        allowSimulatedExecutor: true,
      });
      const cycle = await worker.runOnce(manifestHash);
      assert.equal(cycle.status, 'submitted');
      assert.equal(cycle.outcome.accepted, true, `Anvil 2-of-3 submit failed: ${cycle.outcome.reason ?? 'none'}`);
      assert.equal(cycle.outcome.payoutReady, true);
      assert.equal(coordinator.getJobProgress(manifestHash, chainNowUnix * 1000).payoutReady, true);

      const att = cycle.outcome.attestation;
      assert.equal(att.jobId, tsEscrowJobId);
      assert.equal(att.evmSignatures.length, 2);
      // Confirm ascending signer sort: VERIFIER2_ADDR (0x3c44...) < VERIFIER1_ADDR (0x7099...).
      assert.deepEqual(att.evmSigners, [VERIFIER2_ADDR.toLowerCase(), VERIFIER1_ADDR.toLowerCase()]);

      // 7. Permissionless ON-CHAIN claimSlotPayout from unrelated relayer account #6!
      const receiptTuple = `(${att.jobId},${att.slotHash},${att.artifactHash},${att.payoutRecipient},${att.amountUsdc.toString()},${att.expiry})`;
      const sigsArg = `[${att.evmSignatures.join(',')}]`;
      const { stdout: claimOut } = await execFile(
        'cast',
        [
          'send', '--rpc-url', rpcUrl, '--private-key', RELAYER_PK, '--json',
          escrowAddr,
          'claimSlotPayout((bytes32,bytes32,bytes32,address,uint256,uint64),bytes[])',
          receiptTuple,
          sigsArg,
        ],
        { timeout: 10_000 },
      );
      assert.equal(JSON.parse(claimOut).status, '0x1', 'On-chain 2-of-3 claimSlotPayout must succeed');

      // 8. Verify stealth worker received EXACT USDC balance on-chain!
      const { stdout: balOut } = await execFile(
        'cast',
        ['call', '--rpc-url', rpcUrl, usdcAddr, 'balanceOf(address)(uint256)', STEALTH_WORKER_ADDR],
        { timeout: 5_000 },
      );
      assert.equal(BigInt(balOut.trim().split(' ')[0]), bountyPerSlot);

      // 9. Verify on-chain replay protection rejects duplicate claim!
      await assert.rejects(() =>
        execFile(
          'cast',
          [
            'send', '--rpc-url', rpcUrl, '--private-key', RELAYER_PK,
            escrowAddr,
            'claimSlotPayout((bytes32,bytes32,bytes32,address,uint256,uint64),bytes[])',
            receiptTuple,
            sigsArg,
          ],
          { timeout: 10_000 },
        ),
      );
    } finally {
      coordinator?.destroy();
      evaluator?.destroy?.();
      anvil.kill('SIGKILL');
    }
  });

  it('SqliteForgeReceiptStore persists quorum-signed EIP-712 receipt across full coordinator + DB close/reopen restart with exact BigInt fidelity', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-e2e-sqlite-'));
    await chmod(dir, 0o700);
    const dbPath = join(dir, 'receipts.sqlite');
    const VERIFIER1_PK = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d';
    const VERIFIER1_ADDR = '0x70997970C51812dc3A010C7d01b50e0d17dc79C8';
    const VERIFIER2_PK = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
    const VERIFIER2_ADDR = '0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC';
    const STEALTH_ADDR = '0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc';
    const nowUnix = Math.floor(Date.now() / 1000);
    const sponsorKey = generateWitnessKeyPair();
    const manifest = signForgeManifest(
      {
        version: 1,
        jobId: 'forge-e2e-sqlite-restart',
        modelId: 'tensorfold/sqlite-persistence-7b',
        modelCommitSha: MODEL_COMMIT_SHA,
        weightsMerkleRoot: 'a'.repeat(64),
        workloadKind: 'calib_stats',
        slotCount: 1,
        slotSpec: { shardCount: 1, hiddenDim: 8, sampleCount: 4 },
        bountyPerSlotUsdc: 333_333n,
        escrowContract: ESCROW_ADDR,
        escrowSponsorAddress: DEFAULT_SPONSOR_EVM,
        escrowSaltHex: DEFAULT_ESCROW_SALT,
        chainId: CHAIN_ID,
        maxLeaseMs: 60_000,
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 2,
        },
        allowedBackends: ['mlx_tf'],
        minFreeMemMib: 1024,
        sponsorPubKeyHex: sponsorKey.publicKeyHex,
        createdAtUnix: nowUnix - 10,
        expiresAtUnix: nowUnix + 3600,
      },
      sponsorKey,
    );
    const jobHash = computeForgeManifestHash(manifest);
    const v1Key = generateWitnessKeyPair();
    const v2Key = generateWitnessKeyPair();
    const v1 = new ForgeVerifier({
      manifest, manifestHash: jobHash, verifierSigner: v1Key,
      evmSignerAddress: VERIFIER1_ADDR, evmSigner: async (d) => signEvmDigestSecp256k1(d, VERIFIER1_PK),
    });
    const v2 = new ForgeVerifier({
      manifest, manifestHash: jobHash, verifierSigner: v2Key,
      evmSignerAddress: VERIFIER2_ADDR, evmSigner: async (d) => signEvmDigestSecp256k1(d, VERIFIER2_PK),
    });

    let leaseId = '';
    let workerAnonId = '';
    let originalAtt = null;

    // Phase 1: run job and persist 2-of-3 quorum-signed receipt to SqliteForgeReceiptStore, then shut down completely
    const store1 = new SqliteForgeReceiptStore({ path: dbPath });
    const eval1 = createForgeSubmissionEvaluator([{ manifest, verifiers: [v1, v2], requireOnChainQuorum: true }]);
    const coord1 = new ForgeCoordinator({ receiptStore: store1, onEvaluateSubmission: eval1.evaluate });
    coord1.registerJob(manifest, nowUnix);
    try {
      const worker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: STEALTH_ADDR,
        client: {
          listManifests: async () => coord1.listManifests(),
          claimSlot: async (r) => coord1.claimSlot(r),
          heartbeatLease: async (l, w) => coord1.heartbeatLease(l, w),
          releaseLease: async (l, w) => coord1.releaseLease(l, w),
          submitArtifact: async (l, w, b) => coord1.submitArtifact({ leaseId: l, workerAnonId: w, artifactBytes: b }),
        },
        allowSimulatedExecutor: true,
      });
      workerAnonId = worker.workerAnonId;
      const cycle = await worker.runOnce(jobHash);
      assert.equal(cycle.status, 'submitted');
      assert.equal(cycle.outcome.accepted, true);
      assert.equal(cycle.outcome.payoutReady, true);
      leaseId = cycle.leaseId;
      originalAtt = cycle.outcome.attestation;
    } finally {
      coord1.destroy();
      eval1.destroy();
      store1.close();
    }

    // Phase 2: cold restart with brand-new SqliteForgeReceiptStore + ForgeCoordinator + ForgeHttpServer
    const store2 = new SqliteForgeReceiptStore({ path: dbPath });
    const coord2 = new ForgeCoordinator({ receiptStore: store2 });
    const srv2 = new ForgeHttpServer({ coordinator: coord2, host: '127.0.0.1', port: 0 });
    await srv2.start();
    try {
      const client2 = new ForgeHttpClient({ baseUrl: srv2.baseUrl, allowPrivateAddresses: true });
      const reloaded = await client2.getLeaseReceipt(leaseId, workerAnonId);
      assert.equal(reloaded.status, 'attested');
      assert.equal(reloaded.payoutReady, true);
      assert.equal(reloaded.attestation.amountUsdc, 333_333n);
      assert.equal(typeof reloaded.attestation.amountUsdc, 'bigint');
      assert.equal(reloaded.attestation.jobId, originalAtt.jobId);
      assert.equal(reloaded.attestation.slotHash, originalAtt.slotHash);
      assert.equal(reloaded.attestation.eip712DigestHex, originalAtt.eip712DigestHex);
      assert.deepEqual(reloaded.attestation.evmSignatures, originalAtt.evmSignatures);
      assert.deepEqual(reloaded.attestation.evmSigners, originalAtt.evmSigners);
      assert.equal(
        verifyPayoutAttestation(reloaded.attestation, {
          expectedDomain: { chainId: CHAIN_ID, verifyingContract: ESCROW_ADDR },
          expectedVerifierPubKeyHex: v1Key.publicKeyHex,
          nowUnix,
        }),
        true,
      );
    } finally {
      await srv2.stop();
      coord2.destroy();
      store2.close();
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('Live local Anvil ForgeEscrowRelayer (100% pure-JS signed raw tx, zero cast send for claim) settles 2-of-3 quorum payout on-chain', async () => {
    const ANVIL_CHAIN_ID = 31337;
    const SPONSOR_PK = '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80';
    const SPONSOR_ADDR = '0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266';
    const VERIFIER1_PK = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d';
    const VERIFIER1_ADDR = '0x70997970C51812dc3A010C7d01b50e0d17dc79C8';
    const VERIFIER2_PK = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
    const VERIFIER2_ADDR = '0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC';
    const VERIFIER3_ADDR = '0x90F79bf6EB2c4f870365E785982E1f101E93b906';
    const SLASH_SINK_ADDR = '0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65';
    const STEALTH_WORKER_ADDR = '0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc';
    const RELAYER_PK = '0x4bbbf85ce3377467afe5d46f804f221813b2bb87f24d81f60f1fcdbf7cbf4356';

    const anvilPort = await new Promise((resolvePort, rejectPort) => {
      const probe = net.createServer();
      probe.once('error', rejectPort);
      probe.listen(0, '127.0.0.1', () => {
        const port = probe.address().port;
        probe.close(() => resolvePort(port));
      });
    });
    const rpcUrl = `http://127.0.0.1:${anvilPort}`;
    const mockUsdcArt = JSON.parse(await readFile(resolve('contracts/forge/out/ForgeEscrow.t.sol/MockUSDC.json'), 'utf8'));
    const escrowArt = JSON.parse(await readFile(resolve('contracts/forge/out/ForgeEscrow.sol/ForgeEscrow.json'), 'utf8'));

    const anvil = spawn('anvil', ['--host', '127.0.0.1', '--port', String(anvilPort), '--chain-id', String(ANVIL_CHAIN_ID), '--silent'], {
      stdio: 'ignore',
    });

    const waitReady = async () => {
      const deadline = Date.now() + 8_000;
      while (Date.now() < deadline) {
        try {
          const probe = new ForgeEscrowRelayer({ rpcUrl, escrowAddress: ESCROW_ADDR, allowPrivateRpc: true, timeoutMs: 1_000 });
          if (await probe.getChainId() === BigInt(ANVIL_CHAIN_ID)) return;
        } catch {
          await new Promise((r) => setTimeout(r, 100));
        }
      }
      throw new Error('Anvil failed to start within 8s');
    };

    let coordinator = null;
    let evaluator = null;
    let relayer = null;
    try {
      await waitReady();
      const deployContract = async (bytecodeHex, ctorSig, ctorArgs) => {
        let deployData = bytecodeHex;
        if (ctorSig && ctorArgs.length > 0) {
          const { stdout: enc } = await execFile('cast', ['abi-encode', ctorSig, ...ctorArgs], { timeout: 5_000 });
          deployData = `${bytecodeHex}${enc.trim().slice(2)}`;
        }
        const { stdout } = await execFile(
          'cast',
          ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, '--json', '--create', deployData],
          { timeout: 10_000 },
        );
        return JSON.parse(stdout).contractAddress;
      };
      const usdcAddr = await deployContract(mockUsdcArt.bytecode.object);
      const escrowAddr = await deployContract(
        escrowArt.bytecode.object,
        'constructor(address,address,address)',
        [usdcAddr, SPONSOR_ADDR, SLASH_SINK_ADDR],
      );

      const totalBudget = 5_000_000n;
      const bountyPerSlot = 400_000n;
      await execFile('cast', ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, usdcAddr, 'mint(address,uint256)', SPONSOR_ADDR, totalBudget.toString()], { timeout: 10_000 });
      await execFile('cast', ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, usdcAddr, 'approve(address,uint256)', escrowAddr, totalBudget.toString()], { timeout: 10_000 });

      const { stdout: latestTsOut } = await execFile('cast', ['block', 'latest', '--field', 'timestamp', '--rpc-url', rpcUrl], { timeout: 5_000 });
      const chainNowUnix = Number(latestTsOut.trim());
      const deadlineUnix = chainNowUnix + 3600;
      const saltHex = `0x${'88'.repeat(32)}`;
      const sponsorKey = generateWitnessKeyPair();
      const manifest = signForgeManifest(
        {
          version: 1,
          jobId: 'forge-relayer-anvil-e2e',
          modelId: 'tensorfold/relayer-e2e-7b',
          modelCommitSha: MODEL_COMMIT_SHA,
          weightsMerkleRoot: 'a'.repeat(64),
          workloadKind: 'calib_stats',
          slotCount: 1,
          slotSpec: { shardCount: 1, hiddenDim: 8, sampleCount: 4 },
          bountyPerSlotUsdc: bountyPerSlot,
          escrowContract: escrowAddr,
          escrowSponsorAddress: SPONSOR_ADDR,
          escrowSaltHex: saltHex,
          chainId: ANVIL_CHAIN_ID,
          maxLeaseMs: 60_000,
          verificationPolicy: {
            requireHeldoutChallenge: false,
            requireWitness: true,
            requireConfidential: false,
            minQuorumVerifiers: 2,
          },
          allowedBackends: ['cuda'],
          minFreeMemMib: 1024,
          sponsorPubKeyHex: sponsorKey.publicKeyHex,
          createdAtUnix: chainNowUnix - 5,
          expiresAtUnix: deadlineUnix,
        },
        sponsorKey,
      );
      const manifestHash = computeForgeManifestHash(manifest);
      const tsEscrowJobId = deriveManifestEscrowJobId(manifest, manifestHash);

      const createParamsTuple = `(0x${manifestHash},${saltHex},${totalBudget.toString()},${bountyPerSlot.toString()},0,${deadlineUnix},2,[${VERIFIER1_ADDR},${VERIFIER2_ADDR},${VERIFIER3_ADDR}])`;
      await execFile(
        'cast',
        ['send', '--rpc-url', rpcUrl, '--private-key', SPONSOR_PK, escrowAddr, 'createJob((bytes32,bytes32,uint256,uint256,uint256,uint64,uint8,address[]))', createParamsTuple],
        { timeout: 10_000 },
      );

      // Sign quorum EIP-712 attestations with pure-JS secp256k1 (zero `cast wallet sign`!)
      const v1 = new ForgeVerifier({
        manifest, manifestHash, verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: VERIFIER1_ADDR, evmSigner: async (d) => signEvmDigestSecp256k1(d, VERIFIER1_PK),
      });
      const v2 = new ForgeVerifier({
        manifest, manifestHash, verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: VERIFIER2_ADDR, evmSigner: async (d) => signEvmDigestSecp256k1(d, VERIFIER2_PK),
      });
      evaluator = createForgeSubmissionEvaluator([{ manifest, verifiers: [v1, v2], requireOnChainQuorum: true }]);
      coordinator = new ForgeCoordinator({ onEvaluateSubmission: evaluator.evaluate, now: () => chainNowUnix * 1000 });
      coordinator.registerJob(manifest, chainNowUnix);

      const worker = new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: STEALTH_WORKER_ADDR,
        client: {
          listManifests: async () => coordinator.listManifests(),
          claimSlot: async (r) => coordinator.claimSlot({ ...r, nowMs: chainNowUnix * 1000 }),
          heartbeatLease: async (l, w) => coordinator.heartbeatLease(l, w, chainNowUnix * 1000),
          releaseLease: async (l, w) => coordinator.releaseLease(l, w),
          submitArtifact: async (l, w, b) => coordinator.submitArtifact({ leaseId: l, workerAnonId: w, artifactBytes: b, nowMs: chainNowUnix * 1000 }),
        },
        allowSimulatedExecutor: true,
      });
      const cycle = await worker.runOnce(manifestHash);
      assert.equal(cycle.status, 'submitted');
      assert.equal(cycle.outcome.accepted, true);
      assert.equal(cycle.outcome.payoutReady, true);
      const att = cycle.outcome.attestation;

      // Pure-JS ForgeEscrowRelayer: read job, verify unclaimed, sign & broadcast raw EIP-155 tx, verify payout & claimed!
      relayer = new ForgeEscrowRelayer({
        rpcUrl,
        escrowAddress: escrowAddr,
        privateKey: RELAYER_PK,
        expectedChainId: ANVIL_CHAIN_ID,
        allowPrivateRpc: true,
        pollIntervalMs: 50,
        receiptTimeoutMs: 15_000,
      });
      assert.equal(await relayer.getChainId(), BigInt(ANVIL_CHAIN_ID));
      const jobBefore = await relayer.getJob(tsEscrowJobId);
      assert.equal(jobBefore.exists, true);
      assert.equal(jobBefore.sponsor, SPONSOR_ADDR.toLowerCase());
      assert.equal(jobBefore.quorumM, 2);
      assert.equal(jobBefore.verifierCount, 3);
      assert.equal(jobBefore.remainingBudget, totalBudget);
      assert.equal(await relayer.isReceiptClaimed(att), false);
      assert.equal(await relayer.getErc20Balance(usdcAddr, STEALTH_WORKER_ADDR), 0n);

      const txReceipt = await relayer.submitPayoutReceipt(att, att.evmSignatures);
      assert.equal(txReceipt.status, 'success');
      assert.ok(txReceipt.blockNumber > 0n);
      assert.ok(txReceipt.gasUsed > 0n);
      assert.match(txReceipt.txHash, /^0x[0-9a-f]{64}$/);

      assert.equal(await relayer.isReceiptClaimed(att), true);
      assert.equal(await relayer.isSlotClaimed(att.jobId, att.slotHash), true);
      assert.equal(await relayer.getErc20Balance(usdcAddr, STEALTH_WORKER_ADDR), bountyPerSlot);
      const jobAfter = await relayer.getJob(tsEscrowJobId);
      assert.equal(jobAfter.paidBudget, bountyPerSlot);
      assert.equal(jobAfter.remainingBudget, totalBudget - bountyPerSlot);

      // Replay rejected on-chain by ForgeEscrow.sol!
      await assert.rejects(() => relayer.submitPayoutReceipt(att, att.evmSignatures));

      relayer.destroy();
      assert.equal(relayer.isDestroyed, true);
    } finally {
      relayer?.destroy();
      coordinator?.destroy();
      evaluator?.destroy?.();
      anvil.kill('SIGKILL');
    }
  });
});
