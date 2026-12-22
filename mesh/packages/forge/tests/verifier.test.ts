import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { describe, it } from 'node:test';
import { ZERO_TOPK_HEX, generateWitnessKeyPair } from '@tensorfold/core';
import { BoundedNonceCache } from '@tensorfold/privacy';
import { StreamingDiLoCoAggregator } from '../src/aggregator.js';
import { packForgeArtifact, type ForgeArtifactTensorInput } from '../src/artifact-format.js';
import { ForgeCoordinator, type ForgeSubmissionOutcome } from '../src/coordinator.js';
import {
  computeEscrowJobId,
  deriveEvmAddressFromSecp256k1PrivateKey,
  signEvmDigestSecp256k1,
  verifyPayoutAttestation,
  type ForgePayoutAttestation,
} from '../src/eip712.js';
import { TF_GRAD_MODE, encodePseudoGradient } from '../src/grad-codec.js';
import {
  FORGE_MAX_VERIFIERS,
  computeForgeManifestHash,
  deriveManifestEscrowJobId,
  signForgeManifest,
  type ForgeJobManifest,
} from '../src/manifest.js';
import {
  createForgeSubmissionEvaluator,
  type ForgeAttestedSlotMetadata,
  type ForgeNotificationEvent,
} from '../src/runtime.js';
import { ForgeError, secureZero } from '../src/types.js';
import {
  FORGE_CLAIM_GRACE_PERIOD_SEC,
  ForgeVerifier,
  computeSyntheticSeedCommitment,
  normalizeModelWitnessSegment,
  signAndPackForgeArtifact,
  type ForgeVerificationResult,
} from '../src/verifier.js';
import { deriveWorkerAnonId } from '../src/worker.js';

const NOW_MS = 1_700_010_000_000;
const ESCROW = '0x1111111111111111111111111111111111111111';
const WORKER_PAYOUT = '0x2222222222222222222222222222222222222222';
const SPONSOR_ADDR = '0x3333333333333333333333333333333333333333';
const ESCROW_SALT = `0x${'05'.repeat(32)}`;
const COMMIT_SHA = 'a'.repeat(40);
const MERKLE_ROOT = 'b'.repeat(64);

// Standard Foundry Anvil test private keys (0, 1, 2): TEST_ADDR_LOW < TEST_ADDR_MID < TEST_ADDR_HIGH.
const TEST_PK_HIGH = '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80';
const TEST_PK_MID = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d';
const TEST_PK_LOW = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
const TEST_ADDR_HIGH = deriveEvmAddressFromSecp256k1PrivateKey(TEST_PK_HIGH);
const TEST_ADDR_MID = deriveEvmAddressFromSecp256k1PrivateKey(TEST_PK_MID);
const TEST_ADDR_LOW = deriveEvmAddressFromSecp256k1PrivateKey(TEST_PK_LOW);

function f32ToBytes(arr: Float32Array): Uint8Array {
  const out = new Uint8Array(arr.length * 4);
  const view = new DataView(out.buffer);
  for (let i = 0; i < arr.length; i++) view.setFloat32(i * 4, arr[i]!, true);
  return out;
}

function u32ToBytes(arr: Uint32Array): Uint8Array {
  const out = new Uint8Array(arr.length * 4);
  const view = new DataView(out.buffer);
  for (let i = 0; i < arr.length; i++) view.setUint32(i * 4, arr[i]!, true);
  return out;
}

function quantizeMatrixTensors(
  src: Float32Array,
  rows: number,
  cols: number,
  bits = 4,
): { tensors: ForgeArtifactTensorInput[]; dequant: Float32Array } {
  const qMin = bits >= 8 ? -127 : -(1 << (bits - 1));
  const qMax = bits >= 8 ? 127 : (1 << (bits - 1)) - 1;
  const denom = Math.max(1, qMax);
  const qweight = new Int8Array(rows * cols);
  const scales = new Float32Array(rows);
  const dequant = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    let maxAbs = 0;
    for (let c = 0; c < cols; c++) {
      const a = Math.abs(src[r * cols + c]!);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = Math.fround(maxAbs > 0 ? maxAbs / denom : 1);
    scales[r] = scale;
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const q = Math.max(qMin, Math.min(qMax, Math.round(src[idx]! / scale)));
      qweight[idx] = q;
      dequant[idx] = Math.fround(q * scale);
    }
  }
  return {
    dequant,
    tensors: [
      { name: 'weights', dtype: 'f32', shape: [rows, cols], data: f32ToBytes(dequant) },
      { name: 'qweight', dtype: 'i8', shape: [rows, cols], data: new Uint8Array(qweight.buffer).slice() },
      { name: 'scales', dtype: 'f32', shape: [rows], data: f32ToBytes(scales) },
    ],
  };
}

function makeManifest(
  sponsorKp: ReturnType<typeof generateWitnessKeyPair>,
  overrides: Partial<ForgeJobManifest>,
): { manifest: ForgeJobManifest; manifestHash: string } {
  const base: ForgeJobManifest = {
    version: 1,
    jobId: 'forge-verify-001',
    modelId: 'Qwen/Qwen3-30B-A3B',
    modelCommitSha: COMMIT_SHA,
    weightsMerkleRoot: MERKLE_ROOT,
    workloadKind: 'quant_slice',
    slotCount: 8,
    slotSpec: {
      kind: 'quant_slice',
      layerStart: 0,
      layerEnd: 7,
      expertsPerLayer: 4,
      targetBitWidths: [4],
    },
    bountyPerSlotUsdc: 2_500_000n,
    escrowContract: ESCROW,
    escrowSponsorAddress: SPONSOR_ADDR,
    escrowSaltHex: ESCROW_SALT,
    chainId: 8453,
    maxLeaseMs: 600_000,
    verificationPolicy: {
      maxProxyErr: 0.02,
      maxPlainErr: 0.05,
      maxHeldoutErr: 0.04,
      requireHeldoutChallenge: true,
      requireWitness: true,
      requireConfidential: true,
      minQuorumVerifiers: 1,
    },
    allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
    minFreeMemMib: 8_192,
    sponsorPubKeyHex: sponsorKp.publicKeyHex,
    createdAtUnix: 1_700_000_000,
    expiresAtUnix: 1_700_086_400,
    ...overrides,
  };
  const manifest = signForgeManifest(base, sponsorKp);
  return { manifest, manifestHash: computeForgeManifestHash(manifest) };
}

function buildSignedArtifact(
  manifest: ForgeJobManifest,
  manifestHash: string,
  witnessKp: ReturnType<typeof generateWitnessKeyPair>,
  tensors: readonly ForgeArtifactTensorInput[],
  overrides: Partial<Parameters<typeof signAndPackForgeArtifact>[0]> = {},
): Uint8Array {
  const backend = overrides.backend ?? 'mlx_tf';
  const modelSeg = normalizeModelWitnessSegment(manifest.modelId);
  return signAndPackForgeArtifact(
    {
      jobHash: manifestHash,
      slotIndex: 0,
      roundIndex: 0,
      workloadKind: manifest.workloadKind,
      workerAnonId: deriveWorkerAnonId(witnessKp.publicKeyBytes),
      workerPayoutAddress: WORKER_PAYOUT,
      backend,
      nonceHex: '0123456789abcdef0123456789abcdef',
      timestampMs: NOW_MS,
      witnessPath: `${modelSeg}/${backend}/tp1/q4_0/text`,
      witnessDigestHex: 'c'.repeat(64),
      witnessSigningPubKeyHex: witnessKp.publicKeyHex,
      witnessInstanceHex: 'e'.repeat(32),
      witnessEpoch: 3,
      promptTokens: 32,
      completionTokens: 64,
      topkLogitSha256: 'f'.repeat(64),
      tensors,
      ...overrides,
    },
    witnessKp,
  );
}

describe('ForgeVerifier 3-layer verification and anti-cheat gates', () => {
  it('verifies all 4 workloads cleanly and issues valid EIP-712 + P-256 attestations', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();

    // 1. quant_slice (2x3 weights + qweight + scales + [3,3] cols Hessian + held-out inputs)
    const q = makeManifest(sponsorKp, {});
    const qVerifier = new ForgeVerifier({
      manifest: q.manifest,
      manifestHash: q.manifestHash,
      verifierSigner: verifierKp,
      evmSigner: async (digestHex) => signEvmDigestSecp256k1(digestHex, TEST_PK_LOW),
    });
    const refW = new Float32Array([1.0, -2.0, 0.5, -1.5, 2.5, 1.0]);
    const qQuant = quantizeMatrixTensors(refW, 2, 3, 4);
    const colsH = new Float32Array([2, 0, 0, 0, 1, 0, 0, 0, 3]);
    const xSecretCols = new Float32Array([1, 0.5, -0.5, -0.25, 1, 0.75]);
    const qArtifact = buildSignedArtifact(q.manifest, q.manifestHash, witnessKp, qQuant.tensors);
    const qRes = await qVerifier.verifyArtifact(qArtifact, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: refW, shape: [2, 3], publicHessian: colsH, heldoutInputs: xSecretCols },
    });
    assert.equal(qRes.ok, true);
    if (qRes.ok) {
      assert.ok(qRes.metrics.plainErr! < 0.05);
      assert.ok(qRes.metrics.proxyErr! < 0.02);
      assert.ok(qRes.metrics.heldoutErr! < 0.04);
      assert.equal(qRes.attestation.evmSignatures?.length, 1);
      assert.equal(
        verifyPayoutAttestation(qRes.attestation, {
          expectedDomain: { chainId: 8453, verifyingContract: ESCROW },
          expectedVerifierPubKeyHex: verifierKp.publicKeyHex,
        }),
        true,
      );
    }

    // 2. disagg_train (TOPK_INT8_BLK64 + Gate 3 held-out loss descent)
    const d = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 4,
        targetQuorum: 4,
        overcommitExtra: 2,
        outerLr: 0.25,
        outerMomentum: 0.5,
        maxRounds: 10,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.1,
        maxGradL2Norm: 20,
        requireHeldoutChallenge: true,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const dVerifier = new ForgeVerifier({ manifest: d.manifest, verifierSigner: verifierKp });
    const theta = new Float32Array([2, -2, 3, -1, 1.5, -1.5, 0.5, -0.5]);
    const gradFrame = encodePseudoGradient({
      values: theta,
      mode: TF_GRAD_MODE.TOPK_INT8_BLK64,
      stepIndex: 0,
      innerSteps: 4,
      topK: 6,
    });
    const dArtifact = buildSignedArtifact(d.manifest, d.manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [gradFrame.byteLength], data: gradFrame },
    ]);
    const dRes = await dVerifier.verifyArtifact(dArtifact, {
      nowMs: NOW_MS,
      disaggTrain: {
        expectedRoundIndex: 0,
        currentWeights: theta,
        probeStepSize: 0.2,
        evaluateHeldoutLoss: (w) => 0.5 * w.reduce((acc, v) => acc + v * v, 0),
      },
    });
    assert.equal(dRes.ok, true);
    if (dRes.ok) {
      assert.ok(dRes.decodedGradient);
      assert.equal(dRes.decodedGradient.totalParams, 8);
      assert.ok(dRes.metrics.lossDelta! < 0);
      assert.equal(verifyPayoutAttestation(dRes.attestation), true);
    }

    // 3. calib_stats (symmetric PSD 3x3 covariance)
    const c = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 4, hiddenDim: 3, sampleCount: 128 },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const cVerifier = new ForgeVerifier({ manifest: c.manifest, verifierSigner: verifierKp });
    const cov = new Float32Array([4.0, 1.2, -0.5, 1.2, 3.0, 0.4, -0.5, 0.4, 2.5]);
    const cArtifact = buildSignedArtifact(c.manifest, c.manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [3, 3], data: f32ToBytes(cov) },
    ]);
    const cRes = await cVerifier.verifyArtifact(cArtifact, { nowMs: NOW_MS });
    assert.equal(cRes.ok, true);
    if (cRes.ok) assert.ok(Math.abs(cRes.metrics.trace! - 9.5) < 1e-5);

    // Reject asymmetric covariance in calib_stats
    const badCov = new Float32Array([4.0, 1.2, -0.5, -1.2, 3.0, 0.4, -0.5, 0.4, 2.5]);
    const badCArtifact = buildSignedArtifact(c.manifest, c.manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [3, 3], data: f32ToBytes(badCov) },
    ], { nonceHex: '99999999999999999999999999999999' });
    const badCRes = await cVerifier.verifyArtifact(badCArtifact, { nowMs: NOW_MS });
    assert.equal(badCRes.ok, false);
    if (!badCRes.ok) assert.equal(badCRes.stage, 'gate2');

    // 4. synthetic_batch (u32 outputs + non-zero topk + 32-byte deterministic seed commitment)
    const s = makeManifest(sponsorKp, {
      workloadKind: 'synthetic_batch',
      slotSpec: {
        kind: 'synthetic_batch',
        batchCount: 4,
        promptsPerBatch: 8,
        maxTokensPerPrompt: 64,
        seedPrefixHex: 'deadbeef01020304',
      },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const sVerifier = new ForgeVerifier({ manifest: s.manifest, verifierSigner: verifierKp });
    const expectedSeed = computeSyntheticSeedCommitment('deadbeef01020304', s.manifestHash, 0, 2);
    const synthTokens = new Uint32Array(16).fill(42);
    const sArtifact = buildSignedArtifact(
      s.manifest,
      s.manifestHash,
      witnessKp,
      [
        { name: 'outputs', dtype: 'u32', shape: [16], data: u32ToBytes(synthTokens) },
        { name: 'seed_commitment', dtype: 'u8', shape: [32], data: expectedSeed },
      ],
      { slotIndex: 2, promptTokens: 48, completionTokens: 120 },
    );
    const sRes = await sVerifier.verifyArtifact(sArtifact, { nowMs: NOW_MS });
    assert.equal(sRes.ok, true);

    // Reject ZERO_TOPK_HEX in synthetic_batch
    const zeroTopkArt = buildSignedArtifact(
      s.manifest,
      s.manifestHash,
      witnessKp,
      [
        { name: 'outputs', dtype: 'u32', shape: [16], data: u32ToBytes(synthTokens) },
        { name: 'seed_commitment', dtype: 'u8', shape: [32], data: expectedSeed },
      ],
      { slotIndex: 2, nonceHex: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', topkLogitSha256: ZERO_TOPK_HEX },
    );
    const zeroTopkRes = await sVerifier.verifyArtifact(zeroTopkArt, { nowMs: NOW_MS });
    assert.equal(zeroTopkRes.ok, false);
    if (!zeroTopkRes.ok) assert.equal(zeroTopkRes.stage, 'gate2');
  });

  it('enforces verify-first replay guard: forged witness sig never burns a valid nonce, while valid replay is rejected at Gate 1', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 2, hiddenDim: 2, sampleCount: 64 },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const nonceCache = new BoundedNonceCache({ ttlMs: 300_000, maxEntries: 100 });
    const verifier = new ForgeVerifier({ manifest, manifestHash, verifierSigner: verifierKp, nonceCache });

    const sharedNonce = 'fedcba9876543210fedcba9876543210';
    const covBytes = f32ToBytes(new Float32Array([2, 0.5, 0.5, 3]));
    const boundAnonId = deriveWorkerAnonId(witnessKp.publicKeyBytes);
    const canonPath = `${normalizeModelWitnessSegment(manifest.modelId)}/mlx_tf/tp1/q4_0/text`;

    // Step 1: Attacker submits forged witness signature carrying honest worker's nonce
    const forged = packForgeArtifact({
      jobHash: manifestHash,
      slotIndex: 0,
      roundIndex: 0,
      workloadKind: 'calib_stats',
      workerAnonId: boundAnonId,
      workerPayoutAddress: WORKER_PAYOUT,
      backend: 'mlx_tf',
      nonceHex: sharedNonce,
      timestampMs: NOW_MS,
      witnessPath: canonPath,
      witnessDigestHex: 'c'.repeat(64),
      witnessSigningPubKeyHex: witnessKp.publicKeyHex,
      witnessReceiptSigHex: 'a'.repeat(128),
      witnessInstanceHex: 'e'.repeat(32),
      witnessEpoch: 1,
      promptTokens: 16,
      completionTokens: 16,
      topkLogitSha256: 'f'.repeat(64),
      tensors: [{ name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes }],
    });
    const forgedRes = await verifier.verifyArtifact(forged, { nowMs: NOW_MS });
    assert.equal(forgedRes.ok, false);
    if (!forgedRes.ok) {
      assert.equal(forgedRes.stage, 'gate1');
      assert.equal(forgedRes.code, 'InvalidWitness');
    }
    assert.equal(nonceCache.size, 0);

    // Step 2: Honest worker submits genuinely signed artifact with the EXACT SAME nonce -> MUST SUCCEED
    const valid = buildSignedArtifact(
      manifest,
      manifestHash,
      witnessKp,
      [{ name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes }],
      { nonceHex: sharedNonce },
    );
    let heldoutCalls = 0;
    const validRes = await verifier.verifyArtifact(valid, {
      nowMs: NOW_MS,
      customHeldoutCheck: () => { heldoutCalls++; return true; },
    });
    assert.equal(validRes.ok, true);
    assert.equal(nonceCache.size, 1);
    assert.equal(heldoutCalls, 1);

    // Step 3: Replaying the valid artifact is caught at Gate 1 BEFORE expensive Gate 2/3 math
    const replayRes = await verifier.verifyArtifact(valid, {
      nowMs: NOW_MS + 1000,
      customHeldoutCheck: () => { heldoutCalls++; return true; },
    });
    assert.equal(replayRes.ok, false);
    if (!replayRes.ok) {
      assert.equal(replayRes.stage, 'gate1');
      assert.equal(replayRes.code, 'ReplayDetected');
    }
    assert.equal(heldoutCalls, 1);

    // Clock skew rejection at Gate 1 leaves nonceCache untouched
    const skewed = buildSignedArtifact(
      manifest,
      manifestHash,
      witnessKp,
      [{ name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes }],
      { nonceHex: '11112222333344445555666677778888', timestampMs: NOW_MS - 120_000 },
    );
    const skewRes = await verifier.verifyArtifact(skewed, { nowMs: NOW_MS });
    assert.equal(skewRes.ok, false);
    if (!skewRes.ok) assert.equal(skewRes.code, 'ClockSkew');
    assert.equal(nonceCache.size, 1);
  });

  it('Gate 3 anti-cheat catches quant_slice worker gaming the public Hessian null-space', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      verificationPolicy: {
        maxPlainErr: 0.05,
        maxProxyErr: 0.005,
        maxHeldoutErr: 0.02,
        requireHeldoutChallenge: true,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const nonceCache = new BoundedNonceCache();
    const verifier = new ForgeVerifier({ manifest, manifestHash, verifierSigner: verifierKp, nonceCache });

    // 4x2 reference weights; rows 0..1 have large norm, rows 2..3 lie in the null-space of publicHessian H = diag(1, 1, 0, 0)
    const refW = new Float32Array([
      4.0, 0.0,
      0.0, 4.0,
      0.5, 0.5,
      -0.5, 0.5,
    ]);
    const publicH = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0,
    ]);
    // Cheater keeps rows 0..1 exact (proxyErr === 0!) and corrupts rows 2..3 by 0.45 with valid 4-bit qweight/scales
    const cheatedW = new Float32Array([
      4.0, 0.0,
      0.0, 4.0,
      0.95, 0.95,
      -0.95, 0.95,
    ]);
    const cheatedQuant = quantizeMatrixTensors(cheatedW, 4, 2, 4);
    // Secret held-out inputs probe rows 2 and 3 exclusively -> massive heldoutErr (0.81 >> 0.02)
    const secretX = new Float32Array([
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);
    const cheatArt = buildSignedArtifact(manifest, manifestHash, witnessKp, cheatedQuant.tensors);

    const res = await verifier.verifyArtifact(cheatArt, {
      nowMs: NOW_MS,
      quantSlice: {
        refWeights: refW,
        shape: [4, 2],
        publicHessian: publicH,
        hessianAxis: 'rows',
        heldoutInputs: secretX,
        heldoutShape: [2, 4],
      },
    });
    assert.equal(res.ok, false);
    if (!res.ok) {
      assert.equal(res.stage, 'gate3');
      assert.equal(res.code, 'HeldoutErrExceeded');
    }
    assert.equal(nonceCache.size, 0);
  });

  it('Gate 3 anti-cheat catches disagg_train sign-flip and random-noise poisoning', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 4,
        overcommitExtra: 0,
        outerLr: 0.2,
        outerMomentum: 0.5,
        maxRounds: 5,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.1,
        maxGradL2Norm: 50,
        requireHeldoutChallenge: true,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const nonceCache = new BoundedNonceCache();
    const verifier = new ForgeVerifier({ manifest, manifestHash, verifierSigner: verifierKp, nonceCache });

    const currentWeights = new Float32Array([2, -1, 1.5, -2, 1, -1.5, 2, -0.5]);
    const lossFn = (w: Float32Array): number => 0.5 * w.reduce((acc, v) => acc + v * v, 0);

    // Sign-flip poison: passes Gate 1 and Gate 2 L2 norm bounds, caught at Gate 3 held-out loss
    const flipped = new Float32Array(currentWeights.map((v) => -v));
    const flipFrame = encodePseudoGradient({ values: flipped, mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const flipArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [flipFrame.byteLength], data: flipFrame },
    ], { nonceHex: 'aaaa1111bbbb2222cccc3333dddd4444' });

    const flipRes = await verifier.verifyArtifact(flipArt, {
      nowMs: NOW_MS,
      disaggTrain: { currentWeights, probeStepSize: 0.2, evaluateHeldoutLoss: lossFn },
    });
    assert.equal(flipRes.ok, false);
    if (!flipRes.ok) {
      assert.equal(flipRes.stage, 'gate3');
      assert.equal(flipRes.code, 'HeldoutLossFailed');
    }

    // Orthogonal high-variance noise with valid Gate 2 L2 norm: still increases quadratic loss -> caught at Gate 3
    const orthogonalNoise = new Float32Array([1, 2, 2, 1.5, 1.5, 1, 0.5, 2].map((v) => v * 3));
    const noiseFrame = encodePseudoGradient({ values: orthogonalNoise, mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const noiseArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [noiseFrame.byteLength], data: noiseFrame },
    ], { nonceHex: 'bbbb1111cccc2222dddd3333eeee4444' });

    const noiseRes = await verifier.verifyArtifact(noiseArt, {
      nowMs: NOW_MS,
      disaggTrain: { currentWeights, probeStepSize: 0.2, evaluateHeldoutLoss: lossFn },
    });
    assert.equal(noiseRes.ok, false);
    if (!noiseRes.ok) {
      assert.equal(noiseRes.stage, 'gate3');
      assert.equal(noiseRes.code, 'HeldoutLossFailed');
    }
    assert.equal(nonceCache.size, 0);
  });

  it('rejects envelope mismatches, payout-address hijacking, missing held-out inputs, and Gate 2 violations fail-closed', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      allowedBackends: ['mlx_tf'],
    });
    const nonceCache = new BoundedNonceCache();
    const verifier = new ForgeVerifier({ manifest, manifestHash, verifierSigner: verifierKp, nonceCache });
    const refW = new Float32Array([1, 2, 3, 4]);
    const refQuant = quantizeMatrixTensors(refW, 2, 2, 4);
    const idH = new Float32Array([1, 0, 0, 1]);

    // 1. Disallowed backend rejected in Gate 1
    const cudaArt = buildSignedArtifact(manifest, manifestHash, witnessKp, refQuant.tensors, {
      backend: 'cuda', nonceHex: '1010101010101010',
    });
    const cudaRes = await verifier.verifyArtifact(cudaArt, { nowMs: NOW_MS, quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH } });
    assert.equal(cudaRes.ok, false);
    if (!cudaRes.ok) { assert.equal(cudaRes.stage, 'gate1'); assert.equal(cudaRes.code, 'BackendNotAllowed'); }

    // 2. Relayer swaps workerPayoutAddress while reusing original witnessReceiptSigHex -> rejected at Gate 1
    const legit = buildSignedArtifact(manifest, manifestHash, witnessKp, refQuant.tensors, { nonceHex: '2020202020202020' });
    const legitHeaderLen = new DataView(legit.buffer, legit.byteOffset).getUint32(8, false);
    const legitHeader = JSON.parse(new TextDecoder().decode(legit.subarray(12, 12 + legitHeaderLen))) as {
      witnessReceiptSigHex: string;
    };
    const hijacked = packForgeArtifact({
      jobHash: manifestHash,
      slotIndex: 0,
      roundIndex: 0,
      workloadKind: 'quant_slice',
      workerAnonId: deriveWorkerAnonId(witnessKp.publicKeyBytes),
      workerPayoutAddress: '0x9999999999999999999999999999999999999999',
      backend: 'mlx_tf',
      nonceHex: '2020202020202020',
      timestampMs: NOW_MS,
      witnessPath: `${normalizeModelWitnessSegment(manifest.modelId)}/mlx_tf/tp1/q4_0/text`,
      witnessDigestHex: 'c'.repeat(64),
      witnessSigningPubKeyHex: witnessKp.publicKeyHex,
      witnessReceiptSigHex: legitHeader.witnessReceiptSigHex,
      witnessInstanceHex: 'e'.repeat(32),
      witnessEpoch: 3,
      promptTokens: 32,
      completionTokens: 64,
      topkLogitSha256: 'f'.repeat(64),
      tensors: refQuant.tensors,
    });
    const hijackRes = await verifier.verifyArtifact(hijacked, { nowMs: NOW_MS, quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH } });
    assert.equal(hijackRes.ok, false);
    if (!hijackRes.ok) { assert.equal(hijackRes.stage, 'gate1'); assert.equal(hijackRes.code, 'InvalidWitness'); }

    // 3. Missing secret heldoutInputs when requireHeldoutChallenge=true fails closed at Gate 3
    const missingHeldRes = await verifier.verifyArtifact(legit, { nowMs: NOW_MS, quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH } });
    assert.equal(missingHeldRes.ok, false);
    if (!missingHeldRes.ok) { assert.equal(missingHeldRes.stage, 'gate3'); assert.equal(missingHeldRes.code, 'HeldoutChallengeMissing'); }

    // 4. Excessive plainErr fails at Gate 2
    const badW = new Float32Array([5, 5, 5, 5]);
    const badQuant = quantizeMatrixTensors(badW, 2, 2, 4);
    const badPlainArt = buildSignedArtifact(manifest, manifestHash, witnessKp, badQuant.tensors, { nonceHex: '3030303030303030' });
    const badPlainRes = await verifier.verifyArtifact(badPlainArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH, heldoutInputs: new Float32Array([1, 0, 0, 1]) },
    });
    assert.equal(badPlainRes.ok, false);
    if (!badPlainRes.ok) { assert.equal(badPlainRes.stage, 'gate2'); assert.equal(badPlainRes.code, 'PlainErrExceeded'); }

    // Zero state mutation across all failed submissions
    assert.equal(nonceCache.size, 0);
  });

  it('blocks quant_slice zero-work identity copy, f32 overflow NaN bypass, and missing optional context fields', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      verificationPolicy: {
        maxPlainErr: 0.05,
        maxProxyErr: 0.02,
        maxHeldoutErr: 0.04,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const verifier = new ForgeVerifier({ manifest, manifestHash, verifierSigner: verifierKp });
    const refW = new Float32Array([1.1234, -1.8765, 0.4321, -0.7654]);
    const idH = new Float32Array([1, 0, 0, 1]);
    const heldX = new Float32Array([1, 0, 0, 1]);

    // 1. Zero-work FP32 identity copy without qweight/scales -> rejected
    const identityArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'weights', dtype: 'f32', shape: [2, 2], data: f32ToBytes(refW) },
    ], { nonceHex: 'a100000000000001' });
    const idRes = await verifier.verifyArtifact(identityArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH, heldoutInputs: heldX },
    });
    assert.equal(idRes.ok, false);
    if (!idRes.ok) assert.equal(idRes.code, 'InvalidTensorLayout');

    // 2. FP32 identity copy paired with mismatched qweight/scales -> rejected
    const fakeQ = quantizeMatrixTensors(refW, 2, 2, 4);
    const mismatchedArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'weights', dtype: 'f32', shape: [2, 2], data: f32ToBytes(refW) },
      fakeQ.tensors[1]!,
      fakeQ.tensors[2]!,
    ], { nonceHex: 'a100000000000002' });
    const misRes = await verifier.verifyArtifact(mismatchedArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH, heldoutInputs: heldX },
    });
    assert.equal(misRes.ok, false);
    if (!misRes.ok) assert.equal(misRes.code, 'QuantizationMismatch');

    // 3. qweight exceeding 4-bit bounds [-8, 7] -> rejected
    const oobQ = new Int8Array([8, 0, 0, 0]);
    const oobScales = new Float32Array([0.1, 0.1]);
    const oobW = new Float32Array([0.8, 0, 0, 0]);
    const oobArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'weights', dtype: 'f32', shape: [2, 2], data: f32ToBytes(oobW) },
      { name: 'qweight', dtype: 'i8', shape: [2, 2], data: new Uint8Array(oobQ.buffer) },
      { name: 'scales', dtype: 'f32', shape: [2], data: f32ToBytes(oobScales) },
    ], { nonceHex: 'a100000000000003' });
    const oobRes = await verifier.verifyArtifact(oobArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: oobW, shape: [2, 2], publicHessian: idH, heldoutInputs: heldX },
    });
    assert.equal(oobRes.ok, false);
    if (!oobRes.ok) assert.equal(oobRes.code, 'InvalidQuantization');

    // 4. Float32 subtraction overflow (3e38 - (-3e38) = +Inf in f32 -> NaN) fails closed in Float64Array
    const hugeRef = new Float32Array([3e38, 3e38, 3e38, 3e38]);
    const hugeNeg = new Float32Array([-3e38, -3e38, -3e38, -3e38]);
    const hugeQuant = quantizeMatrixTensors(hugeNeg, 2, 2, 4);
    const hugeArt = buildSignedArtifact(manifest, manifestHash, witnessKp, hugeQuant.tensors, { nonceHex: 'a100000000000004' });
    const hugeRes = await verifier.verifyArtifact(hugeArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: hugeRef, shape: [2, 2], publicHessian: idH, heldoutInputs: heldX },
    });
    assert.equal(hugeRes.ok, false);

    // 5. Missing publicHessian when maxProxyErr is set -> rejected fail-closed at Gate 2
    const validArt = buildSignedArtifact(manifest, manifestHash, witnessKp, fakeQ.tensors, { nonceHex: 'a100000000000005' });
    const noHRes = await verifier.verifyArtifact(validArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: refW, shape: [2, 2], heldoutInputs: heldX },
    });
    assert.equal(noHRes.ok, false);
    if (!noHRes.ok) { assert.equal(noHRes.stage, 'gate2'); assert.equal(noHRes.code, 'InvalidInput'); }

    // 6. Missing heldoutInputs when maxHeldoutErr is set (even with requireHeldoutChallenge: false) -> rejected fail-closed at Gate 3
    const noXRes = await verifier.verifyArtifact(validArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: refW, shape: [2, 2], publicHessian: idH },
    });
    assert.equal(noXRes.ok, false);
    if (!noXRes.ok) { assert.equal(noXRes.stage, 'gate3'); assert.equal(noXRes.code, 'HeldoutChallengeMissing'); }
  });

  it('blocks disagg_train header l2Norm spoofing, zero-grad Gate 3 bypass, calib_stats exploits, and synthetic_batch bypasses', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();

    // 1. disagg_train: spoofed l2Norm in frame header + zero-gradient Gate 3 bypass + throwing loss probe
    const d = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotSpec: {
        kind: 'disagg_train', totalParams: 8, innerSteps: 2, targetQuorum: 2, overcommitExtra: 0,
        outerLr: 0.2, outerMomentum: 0.5, maxRounds: 5, byzantineMode: 'trimmed_mean', maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.5, maxGradL2Norm: 50, requireHeldoutChallenge: true,
        requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1,
      },
    });
    const dVerifier = new ForgeVerifier({ manifest: d.manifest, verifierSigner: verifierKp });
    const zeroGrad = new Float32Array(8);
    const spoofedFrame = encodePseudoGradient({ values: zeroGrad, mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    // Overwrite header l2Norm at offset 22 to 5.0 and recompute SHA-256 at offset 36
    new DataView(spoofedFrame.buffer, spoofedFrame.byteOffset).setFloat32(22, 5.0, false);
    const digest = createHash('sha256').update(spoofedFrame.subarray(0, 36)).update(spoofedFrame.subarray(68)).digest();
    spoofedFrame.set(digest, 36);
    const spoofArt = buildSignedArtifact(d.manifest, d.manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [spoofedFrame.byteLength], data: spoofedFrame },
    ], { nonceHex: 'b100000000000001' });
    const spoofRes = await dVerifier.verifyArtifact(spoofArt, {
      nowMs: NOW_MS,
      disaggTrain: { currentWeights: new Float32Array(8).fill(1), evaluateHeldoutLoss: () => 0 },
    });
    assert.equal(spoofRes.ok, false);
    if (!spoofRes.ok) { assert.equal(spoofRes.stage, 'gate2'); assert.equal(spoofRes.code, 'GradNormMismatch'); }

    // Zero gradient with minGradL2Norm=0 MUST still fail Gate 3 (cannot bypass lossDelta <= 0)
    const dZeroPolicy = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotSpec: d.manifest.slotSpec,
      verificationPolicy: {
        minGradL2Norm: 0, maxGradL2Norm: 50, requireHeldoutChallenge: true,
        requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1,
      },
    });
    const dZeroVerifier = new ForgeVerifier({ manifest: dZeroPolicy.manifest, verifierSigner: verifierKp });
    const realZeroFrame = encodePseudoGradient({ values: zeroGrad, mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const zeroArt = buildSignedArtifact(dZeroPolicy.manifest, dZeroPolicy.manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [realZeroFrame.byteLength], data: realZeroFrame },
    ], { nonceHex: 'b100000000000002' });
    const zeroRes = await dZeroVerifier.verifyArtifact(zeroArt, {
      nowMs: NOW_MS,
      disaggTrain: { currentWeights: new Float32Array(8).fill(1), evaluateHeldoutLoss: () => 1.0 },
    });
    assert.equal(zeroRes.ok, false);
    if (!zeroRes.ok) { assert.equal(zeroRes.stage, 'gate3'); assert.equal(zeroRes.code, 'GradNormOutOfBounds'); }

    // Throwing evaluateHeldoutLoss is caught cleanly as HeldoutLossFailed (not unhandled rejection)
    const validGradFrame = encodePseudoGradient({ values: new Float32Array(8).fill(1), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const throwArt = buildSignedArtifact(d.manifest, d.manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [validGradFrame.byteLength], data: validGradFrame },
    ], { nonceHex: 'b100000000000003' });
    const throwRes = await dVerifier.verifyArtifact(throwArt, {
      nowMs: NOW_MS,
      disaggTrain: {
        currentWeights: new Float32Array(8).fill(1),
        evaluateHeldoutLoss: () => { throw new Error('loss boom Bearer secretToken99 10.20.30.40 sk-livekey123456789'); },
      },
    });
    assert.equal(throwRes.ok, false);
    if (!throwRes.ok) {
      assert.equal(throwRes.stage, 'gate3');
      assert.equal(throwRes.code, 'HeldoutLossFailed');
      assert.equal(throwRes.reason.includes('secretToken99'), false);
      assert.equal(throwRes.reason.includes('10.20.30.40'), false);
      assert.equal(throwRes.reason.includes('sk-livekey'), false);
    }

    // 2. calib_stats: zero trace, Cauchy-Schwarz violation, and large-diag asymmetry masking
    const c = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 3, sampleCount: 32 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1 },
    });
    const cVerifier = new ForgeVerifier({ manifest: c.manifest, verifierSigner: verifierKp });
    const badMatrices = [
      new Float32Array(9), // zero trace
      new Float32Array([1, 5, 0, 5, 1, 0, 0, 0, 1]), // Cauchy-Schwarz violation (5 > sqrt(1*1))
      new Float32Array([1e8, 0, 0, 0, 1, 0.5, 0, -0.5, 1]), // large diag masking (1,2) asymmetry
    ];
    for (let i = 0; i < badMatrices.length; i++) {
      const art = buildSignedArtifact(c.manifest, c.manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [3, 3], data: f32ToBytes(badMatrices[i]!) },
      ], { nonceHex: `c10000000000000${i}` });
      const res = await cVerifier.verifyArtifact(art, { nowMs: NOW_MS });
      assert.equal(res.ok, false);
      if (!res.ok) assert.equal(res.code, 'CovarianceInvalid');
    }

    // 3. synthetic_batch: u8 outputs rejected, 32-bit metric seed fallback removed, single-round roundIndex != 0 rejected
    const s = makeManifest(sponsorKp, {
      workloadKind: 'synthetic_batch',
      slotSpec: { kind: 'synthetic_batch', batchCount: 1, promptsPerBatch: 2, maxTokensPerPrompt: 4, seedPrefixHex: 'deadbeef' },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1 },
    });
    const sVerifier = new ForgeVerifier({ manifest: s.manifest, verifierSigner: verifierKp });
    const seed = computeSyntheticSeedCommitment('deadbeef', s.manifestHash, 0, 0);
    const seedU32 = new DataView(seed.buffer).getUint32(0, false);

    // u8 outputs rejected
    const u8Art = buildSignedArtifact(s.manifest, s.manifestHash, witnessKp, [
      { name: 'outputs', dtype: 'u8', shape: [8], data: new Uint8Array(8).fill(1) },
      { name: 'seed_commitment', dtype: 'u8', shape: [32], data: seed },
    ], { nonceHex: 'd100000000000001', promptTokens: 4, completionTokens: 4 });
    assert.equal((await sVerifier.verifyArtifact(u8Art, { nowMs: NOW_MS })).ok, false);

    // Missing seed_commitment tensor with only metrics.seedCommitmentU32 rejected
    const metricOnlyArt = buildSignedArtifact(s.manifest, s.manifestHash, witnessKp, [
      { name: 'outputs', dtype: 'u32', shape: [4], data: u32ToBytes(new Uint32Array([1, 2, 3, 4])) },
    ], { nonceHex: 'd100000000000002', promptTokens: 4, completionTokens: 4, metrics: { seedCommitmentU32: seedU32 } });
    assert.equal((await sVerifier.verifyArtifact(metricOnlyArt, { nowMs: NOW_MS })).ok, false);

    // Single-round workload with roundIndex=1 rejected at Gate 1
    const r1Art = buildSignedArtifact(s.manifest, s.manifestHash, witnessKp, [
      { name: 'outputs', dtype: 'u32', shape: [4], data: u32ToBytes(new Uint32Array([1, 2, 3, 4])) },
      { name: 'seed_commitment', dtype: 'u8', shape: [32], data: seed },
    ], { roundIndex: 1, nonceHex: 'd100000000000003', promptTokens: 4, completionTokens: 4 });
    const r1Res = await sVerifier.verifyArtifact(r1Art, { nowMs: NOW_MS });
    assert.equal(r1Res.ok, false);
    if (!r1Res.ok) { assert.equal(r1Res.stage, 'gate1'); assert.equal(r1Res.code, 'RoundOutOfBounds'); }
  });

  it('enforces Gate 1 bindings, strict workerAnonId/modelId, nonce TTL, concurrent evmSigner race, grace expiry, and runtime isolation', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1 },
    });

    // Reject nonceCache.ttlMs <= 2 * maxSkewMs (both < and exact equality)
    assert.throws(
      () => new ForgeVerifier({
        manifest, manifestHash, verifierSigner: verifierKp,
        maxSkewMs: 60_000, nonceCache: new BoundedNonceCache({ ttlMs: 100_000 }),
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => new ForgeVerifier({
        manifest, manifestHash, verifierSigner: verifierKp,
        maxSkewMs: 60_000, nonceCache: new BoundedNonceCache({ ttlMs: 120_000 }),
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    const covBytes = f32ToBytes(new Float32Array([2, 0.5, 0.5, 3]));

    // Unbound workerAnonId rejected by default, wrong model segment rejected
    const strictVerifier = new ForgeVerifier({ manifest, manifestHash, verifierSigner: verifierKp });
    const unboundArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { workerAnonId: 'spoofed-anon-id', nonceHex: 'e100000000000001' });
    const unboundRes = await strictVerifier.verifyArtifact(unboundArt, { nowMs: NOW_MS });
    assert.equal(unboundRes.ok, false);
    if (!unboundRes.ok) { assert.equal(unboundRes.stage, 'gate1'); assert.equal(unboundRes.code, 'InvalidWitness'); }

    const wrongModelArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { witnessPath: 'other-model/mlx_tf/tp1/q4_0/text', nonceHex: 'e100000000000002' });
    const wrongModelRes = await strictVerifier.verifyArtifact(wrongModelArt, { nowMs: NOW_MS });
    assert.equal(wrongModelRes.ok, false);
    if (!wrongModelRes.ok) { assert.equal(wrongModelRes.stage, 'gate1'); assert.equal(wrongModelRes.code, 'InvalidWitness'); }

    // Gate 1 expectedWorkerAnonId / expectedSlotIndex / expectedRoundIndex fire BEFORE customHeldoutCheck and nonceCache
    const validArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'e100000000000003' });
    let heldoutInvoked = 0;
    const mismatchRes = await strictVerifier.verifyArtifact(validArt, {
      nowMs: NOW_MS,
      expectedSlotIndex: 3,
      customHeldoutCheck: () => { heldoutInvoked++; return true; },
    });
    assert.equal(mismatchRes.ok, false);
    if (!mismatchRes.ok) { assert.equal(mismatchRes.stage, 'gate1'); assert.equal(mismatchRes.code, 'SlotMismatch'); }
    assert.equal(heldoutInvoked, 0);
    assert.equal(strictVerifier.nonceCache.size, 0);

    // Malformed expectedTeeMeasurementSha256 returns clean Gate 1 failure without RangeError
    const teeManifest = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 16 },
      requiredPrivacyTier: 'hardware_tee',
      requiredTeeMeasurements: ['a'.repeat(64)],
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1 },
    });
    const teeVerifier = new ForgeVerifier({ manifest: teeManifest.manifest, verifierSigner: verifierKp });
    const teeArt = buildSignedArtifact(teeManifest.manifest, teeManifest.manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { teeMeasurementSha256: 'a'.repeat(64), nonceHex: 'e100000000000004' });
    const badTeeLenRes = await teeVerifier.verifyArtifact(teeArt, { nowMs: NOW_MS, expectedTeeMeasurementSha256: 'short' });
    assert.equal(badTeeLenRes.ok, false);
    if (!badTeeLenRes.ok) { assert.equal(badTeeLenRes.stage, 'gate1'); assert.equal(badTeeLenRes.code, 'InvalidWitness'); }

    // Concurrent duplicate verifyArtifact invokes async evmSigner ONLY ONCE and extends expiry into claim grace period
    let evmCalls = 0;
    const nearExpiryMs = (manifest.expiresAtUnix - 10) * 1000;
    const raceVerifier = new ForgeVerifier({
      manifest, manifestHash, verifierSigner: verifierKp,
      attestationTtlSec: 3_600,
      evmSigner: async (digestHex) => {
        evmCalls++;
        await new Promise((r) => setTimeout(r, 25));
        return signEvmDigestSecp256k1(digestHex, TEST_PK_LOW);
      },
    });
    const nearArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { timestampMs: nearExpiryMs, nonceHex: 'e100000000000005' });
    const [rA, rB] = await Promise.all([
      raceVerifier.verifyArtifact(nearArt, { nowMs: nearExpiryMs }),
      raceVerifier.verifyArtifact(nearArt, { nowMs: nearExpiryMs }),
    ]);
    assert.equal(evmCalls, 1, 'evmSigner must be called at most once across concurrent duplicate submissions');
    assert.equal(Number(rA.ok) + Number(rB.ok), 1);
    const winner = rA.ok ? rA : rB;
    assert.equal(winner.ok, true);
    if (winner.ok) {
      assert.equal(winner.attestation.expiry, manifest.expiresAtUnix + 3_600);
      assert.ok(winner.attestation.expiry <= manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC);
    }

    // Runtime: mismatched verifier manifestHash rejected, non-cheating AttestationFailed NOT marked byzantine,
    // per-worker onSlotAttested ctx & roundClosed: false on non-finalizing disagg_train
    const otherManifest = makeManifest(sponsorKp, { jobId: 'other-job-id' });
    const evaluator = createForgeSubmissionEvaluator();
    assert.throws(
      () => evaluator.registerPipeline({ manifest: otherManifest.manifest, verifier: strictVerifier }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    const failingSignerVerifier = new ForgeVerifier({
      manifest, manifestHash, verifierSigner: verifierKp,
      evmSigner: async () => { throw new Error('KMS unreachable'); },
    });
    evaluator.registerPipeline({ manifest, verifier: failingSignerVerifier });
    const coord = new ForgeCoordinator({ now: () => NOW_MS, onEvaluateSubmission: evaluator.evaluate });
    const { jobHash } = coord.registerJob(manifest, Math.floor(NOW_MS / 1000));
    const boundAnon = deriveWorkerAnonId(witnessKp.publicKeyBytes);
    const lease = coord.claimSlot({ jobHash, workerAnonId: boundAnon, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'kms-1', privacyTier: 'zero_log_ephemeral' })!;
    const kmsOut = await coord.submitArtifact({ leaseId: lease.leaseId, workerAnonId: boundAnon, artifactBytes: validArt, nowMs: NOW_MS });
    assert.equal(kmsOut.accepted, false);
    assert.equal(kmsOut.byzantine, false, 'AttestationFailed must NEVER choke an honest worker as byzantine');
    assert.equal(coord.isWorkerChoked(boundAnon), false);

    // Per-worker onSlotAttested context & explicit roundClosed: false for disagg_train
    const dJob = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train', totalParams: 8, innerSteps: 2, targetQuorum: 2, overcommitExtra: 0,
        outerLr: 0.2, outerMomentum: 0.5, maxRounds: 2, byzantineMode: 'trimmed_mean', maxByzantineFraction: 0.25,
      },
      verificationPolicy: { minGradL2Norm: 0.1, maxGradL2Norm: 50, requireHeldoutChallenge: false, requireWitness: true, requireConfidential: true, minQuorumVerifiers: 1 },
    });
    const dAgg = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(1) });
    const dVer = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: verifierKp });
    const seenWorkerCtxIds: string[] = [];
    const dEval = createForgeSubmissionEvaluator([{
      manifest: dJob.manifest,
      verifier: dVer,
      aggregator: dAgg,
      onSlotAttested: (_att, meta) => { seenWorkerCtxIds.push(meta.workerAnonId); },
    }]);
    const dCoord = new ForgeCoordinator({ now: () => NOW_MS, onEvaluateSubmission: dEval.evaluate });
    dCoord.registerJob(dJob.manifest, Math.floor(NOW_MS / 1000));
    const wKp1 = generateWitnessKeyPair();
    const wKp2 = generateWitnessKeyPair();
    const id1 = deriveWorkerAnonId(wKp1.publicKeyBytes);
    const id2 = deriveWorkerAnonId(wKp2.publicKeyBytes);
    const l1 = dCoord.claimSlot({ jobHash: dJob.manifestHash, workerAnonId: id1, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'd-1', privacyTier: 'zero_log_ephemeral' })!;
    const l2 = dCoord.claimSlot({ jobHash: dJob.manifestHash, workerAnonId: id2, backend: 'mlx_tf', freeMemMib: 16384, claimRequestId: 'd-2', privacyTier: 'zero_log_ephemeral' })!;
    const gf = encodePseudoGradient({ values: new Float32Array(8).fill(1), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const a1 = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp1, [{ name: 'grad_frame', dtype: 'u8', shape: [gf.byteLength], data: gf }], { slotIndex: l1.slotIndex, nonceHex: 'f100000000000001' });
    const a2 = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp2, [{ name: 'grad_frame', dtype: 'u8', shape: [gf.byteLength], data: gf }], { slotIndex: l2.slotIndex, nonceHex: 'f100000000000002' });
    const o1 = await dCoord.submitArtifact({ leaseId: l1.leaseId, workerAnonId: id1, artifactBytes: a1, nowMs: NOW_MS });
    assert.equal(o1.accepted, true);
    assert.equal(o1.roundClosed, false);
    const o2 = await dCoord.submitArtifact({ leaseId: l2.leaseId, workerAnonId: id2, artifactBytes: a2, nowMs: NOW_MS });
    assert.equal(o2.accepted, true);
    assert.equal(o2.roundClosed, true);
    o2.postCommitNotify?.();
    assert.deepEqual(new Set(seenWorkerCtxIds), new Set([id1, id2]));
    const roundsSnap = dEval.getCompletedRounds(dJob.manifestHash);
    assert.equal(roundsSnap.length, 1);
    roundsSnap[0]!.weightsSnapshot[0] = 9999;
    assert.notEqual(dEval.getCompletedRounds(dJob.manifestHash)[0]!.weightsSnapshot[0], 9999);
  });

  it('blocks quant_slice all-zero qweight/scales cheat and FP32 smuggling, accepts sparse TOPK_INT8_BLK64, and catches indefinite >=3x3 covariance matrices', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();

    // 1. P1-2: All-zero qweight/scales with small refWeights (<= 1e-3) MUST be rejected as QuantizationMismatch
    const q = makeManifest(sponsorKp, {
      verificationPolicy: {
        maxPlainErr: 0.05,
        maxProxyErr: 0.05,
        maxHeldoutErr: 0.05,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const qVerifier = new ForgeVerifier({ manifest: q.manifest, verifierSigner: verifierKp });
    const smallRef = new Float32Array([5e-4, -5e-4, 3e-4, -3e-4]);
    const idH = new Float32Array([1, 0, 0, 1]);
    const zeroCheatArt = buildSignedArtifact(q.manifest, q.manifestHash, witnessKp, [
      { name: 'weights', dtype: 'f32', shape: [2, 2], data: f32ToBytes(smallRef) },
      { name: 'qweight', dtype: 'i8', shape: [2, 2], data: new Uint8Array(4) },
      { name: 'scales', dtype: 'f32', shape: [2], data: f32ToBytes(new Float32Array(2)) },
    ], { nonceHex: 'a200000000000001' });
    const zeroCheatRes = await qVerifier.verifyArtifact(zeroCheatArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: smallRef, shape: [2, 2], publicHessian: idH, heldoutInputs: idH },
    });
    assert.equal(zeroCheatRes.ok, false);
    if (!zeroCheatRes.ok) {
      assert.equal(zeroCheatRes.stage, 'gate2');
      assert.equal(zeroCheatRes.code, 'QuantizationMismatch');
    }

    // P1-2: FP32-smuggled offset (5e-4 < old 1e-3 absolute tol) on normal weights MUST be rejected
    const normalRef = new Float32Array([1.0, -2.0, 0.5, -1.5]);
    const honestQ = quantizeMatrixTensors(normalRef, 2, 2, 4);
    const smuggledW = new Float32Array(honestQ.dequant);
    smuggledW[0] = Math.fround(smuggledW[0]! + 5e-4);
    const smuggleArt = buildSignedArtifact(q.manifest, q.manifestHash, witnessKp, [
      { name: 'weights', dtype: 'f32', shape: [2, 2], data: f32ToBytes(smuggledW) },
      honestQ.tensors[1]!,
      honestQ.tensors[2]!,
    ], { nonceHex: 'a200000000000002' });
    const smuggleRes = await qVerifier.verifyArtifact(smuggleArt, {
      nowMs: NOW_MS,
      quantSlice: { refWeights: normalRef, shape: [2, 2], publicHessian: idH, heldoutInputs: idH },
    });
    assert.equal(smuggleRes.ok, false);
    if (!smuggleRes.ok) {
      assert.equal(smuggleRes.stage, 'gate2');
      assert.equal(smuggleRes.code, 'QuantizationMismatch');
    }

    // 2. P1-3: Heavily sparse TOPK_INT8_BLK64 (topK=8 of 64 where dropped entries hold >50% of energy) passes ForgeVerifier + StreamingDiLoCoAggregator!
    const sparseManifest = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotCount: 1,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 64,
        innerSteps: 4,
        targetQuorum: 1,
        overcommitExtra: 0,
        outerLr: 0.2,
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
    const initW = new Float32Array(64).fill(1.0);
    for (let i = 0; i < 8; i++) initW[i] = 2.0; // Top-8 energy = 8*4=32, remaining 56 energy = 56 (>63% dropped!)
    const sparseFrame = encodePseudoGradient({
      values: initW,
      mode: TF_GRAD_MODE.TOPK_INT8_BLK64,
      stepIndex: 0,
      innerSteps: 4,
      topK: 8,
    });
    const sparseVer = new ForgeVerifier({ manifest: sparseManifest.manifest, verifierSigner: verifierKp });
    const sparseAgg = new StreamingDiLoCoAggregator({ manifest: sparseManifest.manifest, initialWeights: initW });
    const sparseArt = buildSignedArtifact(sparseManifest.manifest, sparseManifest.manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [sparseFrame.byteLength], data: sparseFrame },
    ], { nonceHex: 'a200000000000003' });
    const sparseRes = await sparseVer.verifyArtifact(sparseArt, {
      nowMs: NOW_MS,
      disaggTrain: {
        expectedRoundIndex: 0,
        currentWeights: initW,
        probeStepSize: 0.2,
        evaluateHeldoutLoss: (w) => 0.5 * w.reduce((acc, v) => acc + v * v, 0),
      },
    });
    assert.equal(sparseRes.ok, true);
    if (sparseRes.ok) {
      assert.ok(sparseRes.decodedGradient);
      const aggRes = sparseAgg.submitVerifiedGradient({
        workerAnonId: deriveWorkerAnonId(witnessKp.publicKeyBytes),
        slotIndex: 0,
        roundIndex: 0,
        delta: sparseRes.decodedGradient.values,
        attestation: sparseRes.attestation,
      });
      assert.equal(aggRes.accepted, true);
      assert.equal(aggRes.finalized, true);
      assert.equal(sparseAgg.roundIndex, 1);
    }

    // 3. P3-4: Indefinite 3x3 symmetric matrices passing pairwise Cauchy-Schwarz MUST fail PSD quadratic-form probes
    const c = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 3, sampleCount: 32 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    });
    const cVerifier = new ForgeVerifier({ manifest: c.manifest, verifierSigner: verifierKp });
    const indefiniteMatrices = [
      new Float32Array([1.0, 0.8, 0.8, 0.8, 1.0, -0.8, 0.8, -0.8, 1.0]),
      new Float32Array([1.0, -0.8, -0.8, -0.8, 1.0, -0.8, -0.8, -0.8, 1.0]),
      new Float32Array([1e-4, 8e-5, 8e-5, 8e-5, 1e-4, -8e-5, 8e-5, -8e-5, 1e-4]),
    ];
    for (let i = 0; i < indefiniteMatrices.length; i++) {
      const art = buildSignedArtifact(c.manifest, c.manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [3, 3], data: f32ToBytes(indefiniteMatrices[i]!) },
      ], { nonceHex: `a20000000000001${i}` });
      const res = await cVerifier.verifyArtifact(art, { nowMs: NOW_MS });
      assert.equal(res.ok, false);
      if (!res.ok) {
        assert.equal(res.stage, 'gate2');
        assert.equal(res.code, 'CovarianceInvalid');
      }
    }
  });

  it('requires sponsor-derived escrowJobIdBytes32 (never falling back to 0x${manifestHash}) and rejects mismatches', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();

    // Manifest WITHOUT escrowSponsorAddress / escrowSaltHex
    const bare = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 16 },
      escrowSponsorAddress: undefined,
      escrowSaltHex: undefined,
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    });

    // Missing both manifest escrow fields and explicit escrowJobIdBytes32 MUST throw InvalidInput
    assert.throws(
      () => new ForgeVerifier({ manifest: bare.manifest, verifierSigner: verifierKp }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Zero escrowJobIdBytes32 MUST throw InvalidInput
    assert.throws(
      () => new ForgeVerifier({
        manifest: bare.manifest,
        verifierSigner: verifierKp,
        escrowJobIdBytes32: `0x${'00'.repeat(32)}`,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Explicit non-zero escrowJobIdBytes32 works for bare manifest and normalizes lowercase
    const explicitId = computeEscrowJobId(SPONSOR_ADDR, `0x${bare.manifestHash}`, ESCROW_SALT);
    const explicitVer = new ForgeVerifier({
      manifest: bare.manifest,
      verifierSigner: verifierKp,
      escrowJobIdBytes32: explicitId.toUpperCase().replace('0X', '0x'),
    });
    assert.equal(explicitVer.escrowJobIdBytes32, explicitId);
    assert.notEqual(explicitVer.escrowJobIdBytes32, `0x${bare.manifestHash}`);

    // Manifest WITH escrowSponsorAddress + escrowSaltHex derives escrowJobIdBytes32 automatically and rejects mismatch
    const sponsored = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    });
    const expectedJobId = deriveManifestEscrowJobId(sponsored.manifest, sponsored.manifestHash)!;
    assert.equal(expectedJobId, computeEscrowJobId(SPONSOR_ADDR, `0x${sponsored.manifestHash}`, ESCROW_SALT));

    const derivedVer = new ForgeVerifier({ manifest: sponsored.manifest, verifierSigner: verifierKp });
    assert.equal(derivedVer.escrowJobIdBytes32, expectedJobId);

    // Explicit mismatch against manifest-derived ID MUST throw InvalidManifest
    assert.throws(
      () => new ForgeVerifier({
        manifest: sponsored.manifest,
        verifierSigner: verifierKp,
        escrowJobIdBytes32: `0x${'ff'.repeat(32)}`,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    // Issued attestation carries sponsor-derived escrowJobIdBytes32 (not 0x${manifestHash})
    const covBytes = f32ToBytes(new Float32Array([2, 0.5, 0.5, 3]));
    const art = buildSignedArtifact(sponsored.manifest, sponsored.manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a300000000000001' });
    const res = await derivedVer.verifyArtifact(art, { nowMs: NOW_MS });
    assert.equal(res.ok, true);
    if (res.ok) {
      assert.equal(res.attestation.jobId, expectedJobId);
      assert.notEqual(res.attestation.jobId, `0x${sponsored.manifestHash}`);
    }
  });

  it('produces identical deterministic receiptExpiryUnix and EIP-712 digest across independent verifiers arriving seconds or minutes apart, and enforces multi-verifier quorum sorting & payoutReady', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const vKp1 = generateWitnessKeyPair();
    const vKp2 = generateWitnessKeyPair();
    const vKp3 = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();

    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 2, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 2,
      },
    });

    // receiptExpiryUnix bounds validation
    assert.throws(
      () => new ForgeVerifier({ manifest, verifierSigner: vKp1, receiptExpiryUnix: manifest.createdAtUnix }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => new ForgeVerifier({
        manifest,
        verifierSigner: vKp1,
        receiptExpiryUnix: manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC + 1,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Two independent verifiers processing identical bytes 10s and 10m apart compute IDENTICAL expiry and eip712DigestHex
    const addr3 = TEST_ADDR_HIGH;
    const addr1 = TEST_ADDR_LOW;
    const addr2 = TEST_ADDR_MID;

    const verTimeA = new ForgeVerifier({
      manifest,
      verifierSigner: vKp1,
      maxSkewMs: 700_000,
      evmSignerAddress: addr3,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
    });
    const verTimeB = new ForgeVerifier({
      manifest,
      verifierSigner: vKp2,
      maxSkewMs: 700_000,
      evmSignerAddress: addr1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    assert.equal(verTimeA.receiptExpiryUnix, manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC);
    assert.equal(verTimeB.receiptExpiryUnix, verTimeA.receiptExpiryUnix);

    const covBytes = f32ToBytes(new Float32Array([2, 0.25, 0.25, 3]));
    const art = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000001' });

    const rT0 = await verTimeA.verifyArtifact(art, { nowMs: NOW_MS });
    const rT10m = await verTimeB.verifyArtifact(art, { nowMs: NOW_MS + 600_000 });
    assert.equal(rT0.ok, true);
    assert.equal(rT10m.ok, true);
    if (rT0.ok && rT10m.ok) {
      assert.equal(rT0.attestation.expiry, rT10m.attestation.expiry);
      assert.equal(rT0.attestation.eip712DigestHex, rT10m.attestation.eip712DigestHex);
    }

    // Fail closed if nowUnix >= custom receiptExpiryUnix
    const customExpiry = manifest.createdAtUnix + 5_000;
    const shortVer = new ForgeVerifier({ manifest, verifierSigner: vKp3, receiptExpiryUnix: customExpiry });
    const expiredArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { timestampMs: customExpiry * 1000, nonceHex: 'a400000000000002' });
    const expiredRes = await shortVer.verifyArtifact(expiredArt, { nowMs: customExpiry * 1000 });
    assert.equal(expiredRes.ok, false);
    if (!expiredRes.ok) assert.equal(expiredRes.code, 'ExpiredManifest');

    // Runtime multi-verifier registration checks: reject < minQuorumVerifiers, duplicate pubkey, mismatched expiry, missing evmSigner
    const vA = new ForgeVerifier({ manifest, verifierSigner: vKp1, evmSignerAddress: addr3, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH) });
    const vB = new ForgeVerifier({ manifest, verifierSigner: vKp2, evmSignerAddress: addr1, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW) });
    const vC = new ForgeVerifier({ manifest, verifierSigner: vKp3, evmSignerAddress: addr2, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_MID) });
    const vNoEvm = new ForgeVerifier({ manifest, verifierSigner: vKp2 });
    const vSamePub = new ForgeVerifier({ manifest, verifierSigner: vKp1, evmSignerAddress: addr1, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW) });
    const vDiffExpiry = new ForgeVerifier({ manifest, verifierSigner: vKp2, receiptExpiryUnix: manifest.expiresAtUnix });
    const vDupEvmAddr = new ForgeVerifier({ manifest, verifierSigner: vKp2, evmSignerAddress: addr3, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH) });

    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifier: vA }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifiers: [] }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifiers: [vA, vSamePub] }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifiers: [vA, vDiffExpiry] }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifiers: [vA, vNoEvm], requireOnChainQuorum: true }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifiers: [vA, vDupEvmAddr], requireOnChainQuorum: true }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Reject mismatched escrowJobIdBytes32 across verifiers on a manifest without sponsor/salt
    const bareQuorum = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 16 },
      escrowSponsorAddress: undefined,
      escrowSaltHex: undefined,
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 2 },
    });
    const bareV1 = new ForgeVerifier({ manifest: bareQuorum.manifest, verifierSigner: vKp1, escrowJobIdBytes32: `0x${'11'.repeat(32)}` });
    const bareV2 = new ForgeVerifier({ manifest: bareQuorum.manifest, verifierSigner: vKp2, escrowJobIdBytes32: `0x${'22'.repeat(32)}` });
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest: bareQuorum.manifest, verifiers: [bareV1, bareV2] }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    // 2-of-3 streaming quorum settles immediately on first 2 compatible verifiers, sorts EVM signatures ascending, and sets payoutReady: true
    const attestedMeta: ForgeAttestedSlotMetadata[] = [];
    const evalQuorum = createForgeSubmissionEvaluator([{
      manifest,
      verifiers: [vA, vB, vC],
      requireOnChainQuorum: true,
      onSlotAttested: (_att, meta) => { attestedMeta.push(meta); },
    }]);
    const workerAnonId = deriveWorkerAnonId(witnessKp.publicKeyBytes);
    const quorumArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000003' });
    const quorumLease = {
      leaseId: '11'.repeat(16),
      jobHash: manifestHash,
      slotIndex: 0,
      roundIndex: 0,
      workloadKind: 'calib_stats' as const,
      workerAnonId,
      leasedAtMs: NOW_MS,
      expiresAtMs: NOW_MS + 60_000,
      maxDeadlineMs: NOW_MS + 60_000,
    };
    const deferredOut = await evalQuorum.evaluate({
      manifest,
      lease: quorumLease,
      artifactBytes: quorumArt,
      nowMs: NOW_MS,
      deferCommit: true,
    });
    assert.equal(deferredOut.accepted, true);
    assert.equal(typeof deferredOut.commit, 'function');
    // Before commit(): neither stored attestations nor notifications have mutated
    assert.equal(evalQuorum.getAcceptedAttestations(manifestHash).length, 0);
    assert.equal(attestedMeta.length, 0);
    // Zero original artifactBytes BEFORE commit() and postCommitNotify() to prove metadata durability!
    secureZero(quorumArt);
    const out = deferredOut.commit!();
    assert.equal(out.accepted, true);
    assert.equal(out.payoutReady, true);
    // Finding #2: onSlotAttested does NOT fire until postCommitNotify() runs!
    assert.equal(attestedMeta.length, 0);
    assert.equal(typeof out.postCommitNotify, 'function');
    out.postCommitNotify!();
    out.postCommitNotify!(); // idempotent second call
    assert.equal(attestedMeta.length, 1);
    assert.equal(attestedMeta[0]!.leaseId, quorumLease.leaseId);
    assert.equal(attestedMeta[0]!.workerAnonId, workerAnonId);
    assert.equal(attestedMeta[0]!.backend, 'mlx_tf');
    assert.equal(attestedMeta[0]!.payoutReady, true);
    assert.equal(attestedMeta[0]!.verifiedAtMs, NOW_MS);
    assert.ok(attestedMeta[0]!.metrics.trace! > 0);
    assert.equal('artifactBytes' in attestedMeta[0]!, false);

    const att = out.attestation as ForgePayoutAttestation;
    assert.deepEqual(att.evmSigners, [addr1, addr3]);
    assert.deepEqual(att.evmSignatures, [
      signEvmDigestSecp256k1(att.eip712DigestHex, TEST_PK_LOW),
      signEvmDigestSecp256k1(att.eip712DigestHex, TEST_PK_HIGH),
    ]);
    assert.equal(att.verifierAttestations?.length, 2);
    assert.equal(verifyPayoutAttestation(att, { expectedDomain: { chainId: 8453, verifyingContract: ESCROW } }), true);

    // Standalone caller (deferCommit omitted) commits and fires notifications automatically inside evaluate()
    const quorumArt2 = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000033' });
    const standaloneOut = await evalQuorum.evaluate({
      manifest,
      lease: quorumLease,
      artifactBytes: quorumArt2,
      nowMs: NOW_MS,
    });
    assert.equal(standaloneOut.accepted, true);
    assert.equal(standaloneOut.payoutReady, true);
    assert.equal(attestedMeta.length, 2);
    standaloneOut.postCommitNotify?.(); // idempotent no-op
    assert.equal(attestedMeta.length, 2);

    // Without requireOnChainQuorum, P-256 quorum succeeds with payoutReady: false
    const vNoEvmA = new ForgeVerifier({ manifest, verifierSigner: vKp1 });
    const vNoEvmB = new ForgeVerifier({ manifest, verifierSigner: vKp2 });
    const evalP256Only = createForgeSubmissionEvaluator([{ manifest, verifiers: [vNoEvmA, vNoEvmB] }]);
    const artP256 = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000004' });
    const outP256 = await evalP256Only.evaluate({ manifest, lease: quorumLease, artifactBytes: artP256, nowMs: NOW_MS });
    assert.equal(outP256.accepted, true);
    assert.equal(outP256.payoutReady, false);

    // 1 of 2 verifiers failing with non-Byzantine AttestationFailed must NOT classify as byzantine
    const vOk = new ForgeVerifier({ manifest, verifierSigner: vKp1 });
    const vKmsFail = new ForgeVerifier({ manifest, verifierSigner: vKp2, evmSigner: async () => { throw new Error('KMS down'); } });
    const evalKms = createForgeSubmissionEvaluator([{ manifest, verifiers: [vOk, vKmsFail] }]);
    const artKms = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000005' });
    const outKms = await evalKms.evaluate({ manifest, lease: quorumLease, artifactBytes: artKms, nowMs: NOW_MS });
    assert.equal(outKms.accepted, false);
    assert.equal(outKms.byzantine, false);
    assert.equal(outKms.infraFailure, true);
    assert.equal(outKms.nonPenalizing, true);
    assert.equal(outKms.payoutReady, false);

    // 2-of-3 with requireOnChainQuorum: 2 P-256 pass (1 EVM + 1 no-EVM) while 2nd EVM signer fails -> rejected for insufficient EVM quorum
    const vEvmOk = new ForgeVerifier({ manifest, verifierSigner: vKp1, evmSignerAddress: addr1, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW) });
    const vEvmFail = new ForgeVerifier({
      manifest,
      verifierSigner: vKp2,
      evmSignerAddress: addr2,
      evmSigner: async () => { throw new Error('signer offline'); },
    });
    const vP256Backup = new ForgeVerifier({ manifest, verifierSigner: vKp3 });
    const evalStrictEvm = createForgeSubmissionEvaluator([{
      manifest,
      verifiers: [vEvmOk, vEvmFail, vP256Backup],
      requireOnChainQuorum: true,
    }]);
    const artStrictEvm = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000006' });
    const outStrictEvm = await evalStrictEvm.evaluate({ manifest, lease: quorumLease, artifactBytes: artStrictEvm, nowMs: NOW_MS });
    assert.equal(outStrictEvm.accepted, false);
    assert.equal(outStrictEvm.byzantine, false);
    assert.equal(outStrictEvm.infraFailure, true);
    assert.equal(outStrictEvm.nonPenalizing, true);
    assert.equal(outStrictEvm.payoutReady, false);
    assert.equal(outStrictEvm.reason, 'Insufficient on-chain EVM quorum signatures');

    // Byzantine failure on quorum (HeldoutChallengeFailed) sets byzantine: true
    const vByz1 = new ForgeVerifier({ manifest, verifierSigner: vKp1 });
    const vByz2 = new ForgeVerifier({ manifest, verifierSigner: vKp2 });
    const evalByz = createForgeSubmissionEvaluator([{
      manifest,
      verifiers: [vByz1, vByz2],
      customHeldoutCheck: () => false,
    }]);
    const artByz = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'a400000000000007' });
    const outByz = await evalByz.evaluate({ manifest, lease: quorumLease, artifactBytes: artByz, nowMs: NOW_MS });
    assert.equal(outByz.accepted, false);
    assert.equal(outByz.byzantine, true);
    assert.equal(outByz.infraFailure, undefined);
    assert.equal(outByz.nonPenalizing, undefined);
    assert.equal(outByz.payoutReady, false);
  });

  it('decouples non-throwing notifications with bounded retry queue, publishes round checkpoints, emits roundReceipts, and omits nextRound on final round', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const vAddr = TEST_ADDR_LOW;

    const dJob = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotCount: 4,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 4,
        overcommitExtra: 0,
        outerLr: 0.2,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.1,
        maxGradL2Norm: 50,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });

    const initWeights = new Float32Array(8).fill(2.0);
    const agg = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: initWeights });
    const ver = new ForgeVerifier({
      manifest: dJob.manifest,
      verifierSigner: verifierKp,
      evmSignerAddress: vAddr,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });

    let failSlotNotify = true;
    let failRoundNotify = true;
    const deliveredSlots: ForgeAttestedSlotMetadata[] = [];
    const deliveredRounds: number[] = [];
    const notificationErrors: ForgeNotificationEvent[] = [];

    const evaluator = createForgeSubmissionEvaluator(
      [{
        manifest: dJob.manifest,
        verifier: ver,
        aggregator: agg,
        onSlotAttested: (_att, meta) => {
          if (failSlotNotify) throw new Error('downstream DB timeout');
          deliveredSlots.push(meta);
        },
        onRoundCompleted: (round) => {
          if (failRoundNotify) throw new Error('webhook unreachable');
          deliveredRounds.push(round.roundIndex);
        },
        onNotificationError: (_err, event) => {
          notificationErrors.push(event);
          // Even if onNotificationError itself throws, postCommitNotify must never throw!
          if (event.kind === 'round_completed') throw new Error('error hook boom');
        },
      }],
      { maxFailedNotifications: 8 },
    );

    // Initial round checkpoint matches aggregator round 0 and is defensively copied
    const cp0 = evaluator.getInitialRoundCheckpoint(dJob.manifestHash);
    assert.ok(cp0);
    assert.equal(cp0.roundIndex, 0);
    assert.equal(cp0.totalParams, 8);
    assert.equal(cp0.checkpointSha256, agg.checkpointSha256);
    cp0.weights[0] = -999;
    assert.equal(evaluator.getInitialRoundCheckpoint(dJob.manifestHash)!.weights[0], 2.0);
    assert.equal(evaluator.getInitialRoundCheckpoint('0'.repeat(64)), undefined);

    const workerKps = [generateWitnessKeyPair(), generateWitnessKeyPair(), generateWitnessKeyPair(), generateWitnessKeyPair()];
    const workerIds = workerKps.map((kp) => deriveWorkerAnonId(kp.publicKeyBytes));

    // Round 0 (non-final): 3 honest + 1 Byzantine sign-flipper (worker 3), using deferCommit: true
    const honestGradR0 = encodePseudoGradient({ values: new Float32Array(8).fill(1.0), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const byzGradR0 = encodePseudoGradient({ values: new Float32Array(8).fill(-1.0), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });

    let r0CloseOutcome: ForgeSubmissionOutcome | undefined;
    for (let i = 0; i < 4; i++) {
      const gradBytes = i < 3 ? honestGradR0 : byzGradR0;
      const art = buildSignedArtifact(
        dJob.manifest,
        dJob.manifestHash,
        workerKps[i]!,
        [{ name: 'grad_frame', dtype: 'u8', shape: [gradBytes.byteLength], data: gradBytes }],
        { slotIndex: i, roundIndex: 0, nonceHex: `aa0000000000000${i}` },
      );
      const deferred = await evaluator.evaluate({
        manifest: dJob.manifest,
        lease: {
          leaseId: `0${i}`.repeat(16),
          jobHash: dJob.manifestHash,
          slotIndex: i,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId: workerIds[i]!,
          leasedAtMs: NOW_MS,
          expiresAtMs: NOW_MS + 60_000,
          maxDeadlineMs: NOW_MS + 60_000,
        },
        artifactBytes: art,
        nowMs: NOW_MS,
        deferCommit: true,
      });
      // Immediately zero submitted artifactBytes BEFORE commit() to verify deferred commit doesn't depend on retained buffers
      secureZero(art);
      assert.equal(deferred.accepted, true);
      assert.equal(typeof deferred.commit, 'function');
      const outcome = deferred.commit!();
      if (i < 3) {
        assert.equal(outcome.accepted, true);
        assert.equal(outcome.roundClosed, false);
        assert.equal(outcome.payoutReady, false);
      } else {
        r0CloseOutcome = outcome;
      }
    }

    assert.ok(r0CloseOutcome);
    // Closing worker (worker 3) was Byzantine -> rejected, yet round closed with 3 honest workers!
    assert.equal(r0CloseOutcome.accepted, false);
    assert.equal(r0CloseOutcome.byzantine, true);
    assert.equal(r0CloseOutcome.roundClosed, true);
    assert.equal(r0CloseOutcome.nextRound, 1);
    assert.equal(r0CloseOutcome.payoutReady, false);
    assert.deepEqual(r0CloseOutcome.rejectedByzantineWorkers, [workerIds[3]]);

    // Checkpoint published for round 1
    assert.ok(r0CloseOutcome.publishedCheckpoint);
    assert.equal(r0CloseOutcome.publishedCheckpoint.roundIndex, 1);
    assert.equal(r0CloseOutcome.publishedCheckpoint.checkpointSha256, agg.checkpointSha256);
    assert.equal(r0CloseOutcome.publishedCheckpoint.totalParams, 8);

    // roundReceipts covers ALL 4 participants (3 accepted + payoutReady, 1 rejected)
    assert.equal(r0CloseOutcome.roundReceipts?.length, 4);
    const acceptedReceipts = r0CloseOutcome.roundReceipts!.filter((r) => r.accepted);
    const rejectedReceipts = r0CloseOutcome.roundReceipts!.filter((r) => !r.accepted);
    assert.equal(acceptedReceipts.length, 3);
    assert.equal(rejectedReceipts.length, 1);
    assert.equal(rejectedReceipts[0]!.workerAnonId, workerIds[3]);
    assert.equal(rejectedReceipts[0]!.payoutReady, false);
    for (const r of acceptedReceipts) {
      assert.equal(r.payoutReady, true);
      assert.ok(r.attestation);
    }

    // postCommitNotify catches all throwing callbacks, queues retries, and NEVER throws
    assert.equal(evaluator.getPendingNotificationCount(), 0);
    assert.doesNotThrow(() => r0CloseOutcome!.postCommitNotify!());
    assert.equal(deliveredSlots.length, 0);
    assert.equal(deliveredRounds.length, 0);
    assert.equal(evaluator.getPendingNotificationCount(), 4); // 3 slot_attested + 1 round_completed
    assert.equal(notificationErrors.length, 4);

    // Partial recovery: slot notifications succeed, round notification still fails
    failSlotNotify = false;
    const retry1 = evaluator.retryFailedNotifications();
    assert.deepEqual(retry1, { dispatched: 4, succeeded: 3, pending: 0, remaining: 1 });
    assert.equal(deliveredSlots.length, 3);
    assert.equal(evaluator.getPendingNotificationCount(), 1);

    // Full recovery: remaining round notification succeeds
    failRoundNotify = false;
    const retry2 = evaluator.retryFailedNotifications();
    assert.deepEqual(retry2, { dispatched: 1, succeeded: 1, pending: 0, remaining: 0 });
    assert.deepEqual(deliveredRounds, [0]);
    assert.equal(evaluator.getPendingNotificationCount(), 0);

    // Round 1 (FINAL round, roundIndex + 1 === maxRounds) in standalone mode: auto-commits, dispatches notifications, and MUST omit nextRound and publishedCheckpoint!
    const honestGradR1 = encodePseudoGradient({ values: new Float32Array(8).fill(0.5), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 1, innerSteps: 2 });
    let r1CloseOutcome: ForgeSubmissionOutcome | undefined;
    for (let i = 0; i < 4; i++) {
      const art = buildSignedArtifact(
        dJob.manifest,
        dJob.manifestHash,
        workerKps[i]!,
        [{ name: 'grad_frame', dtype: 'u8', shape: [honestGradR1.byteLength], data: honestGradR1 }],
        { slotIndex: i, roundIndex: 1, nonceHex: `bb0000000000000${i}` },
      );
      const outcome = await evaluator.evaluate({
        manifest: dJob.manifest,
        lease: {
          leaseId: `1${i}`.repeat(16),
          jobHash: dJob.manifestHash,
          slotIndex: i,
          roundIndex: 1,
          workloadKind: 'disagg_train',
          workerAnonId: workerIds[i]!,
          leasedAtMs: NOW_MS + 1_000,
          expiresAtMs: NOW_MS + 61_000,
          maxDeadlineMs: NOW_MS + 61_000,
        },
        artifactBytes: art,
        nowMs: NOW_MS + 1_000,
      });
      if (i === 3) r1CloseOutcome = outcome;
    }

    assert.ok(r1CloseOutcome);
    assert.equal(r1CloseOutcome.accepted, true);
    assert.equal(r1CloseOutcome.roundClosed, true);
    assert.equal(r1CloseOutcome.payoutReady, true);
    assert.equal(r1CloseOutcome.nextRound, undefined);
    assert.equal('nextRound' in r1CloseOutcome, false);
    assert.equal(r1CloseOutcome.publishedCheckpoint, undefined);
    assert.equal(r1CloseOutcome.roundReceipts?.length, 4);
    assert.deepEqual(deliveredRounds, [0, 1]);
    r1CloseOutcome.postCommitNotify!(); // idempotent no-op
    assert.deepEqual(deliveredRounds, [0, 1]);

    // Bounded failed-notification queue drops oldest entry when maxFailedNotifications is exceeded
    const cJob = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotCount: 4,
      slotSpec: { kind: 'calib_stats', shardCount: 4, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    });
    const cVer = new ForgeVerifier({ manifest: cJob.manifest, verifierSigner: verifierKp });
    let shouldFailBounded = true;
    const boundedDeliveredSlots: number[] = [];
    const boundedEval = createForgeSubmissionEvaluator(
      [{
        manifest: cJob.manifest,
        verifier: cVer,
        onSlotAttested: (_att, meta) => {
          if (shouldFailBounded) throw new Error('still down');
          boundedDeliveredSlots.push(meta.slotIndex);
        },
      }],
      { maxFailedNotifications: 2 },
    );
    const covBytes = f32ToBytes(new Float32Array([2, 0.25, 0.25, 3]));
    for (let sIdx = 0; sIdx < 3; sIdx++) {
      const art = buildSignedArtifact(cJob.manifest, cJob.manifestHash, workerKps[0]!, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { slotIndex: sIdx, nonceHex: `cc0000000000000${sIdx}` });
      await boundedEval.evaluate({
        manifest: cJob.manifest,
        lease: {
          leaseId: `2${sIdx}`.repeat(16),
          jobHash: cJob.manifestHash,
          slotIndex: sIdx,
          roundIndex: 0,
          workloadKind: 'calib_stats',
          workerAnonId: workerIds[0]!,
          leasedAtMs: NOW_MS,
          expiresAtMs: NOW_MS + 60_000,
          maxDeadlineMs: NOW_MS + 60_000,
        },
        artifactBytes: art,
        nowMs: NOW_MS,
      });
    }
    assert.equal(boundedEval.getPendingNotificationCount(), 2);
    shouldFailBounded = false;
    assert.deepEqual(boundedEval.retryFailedNotifications(), { dispatched: 2, succeeded: 2, pending: 0, remaining: 0 });
    assert.deepEqual(boundedDeliveredSlots, [1, 2]);
  });

  it('enforces P1-1 unaddressed EVM key dedup, P1-5 atomic deferred commit/abort, P2-4 async notification retries & destroy(), P2-5 attestation immutability, and P3 quorum/TTL checks', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const vKp1 = generateWitnessKeyPair();
    const vKp2 = generateWitnessKeyPair();
    const wKp1 = generateWitnessKeyPair();
    const wKp2 = generateWitnessKeyPair();
    const wId1 = deriveWorkerAnonId(wKp1.publicKeyBytes);
    const wId2 = deriveWorkerAnonId(wKp2.publicKeyBytes);

    // 1. P3: deterministic attestationTtlSec (honored + capped at FORGE_CLAIM_GRACE_PERIOD_SEC)
    const cJob = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotCount: 4,
      slotSpec: { kind: 'calib_stats', shardCount: 4, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 2 },
    });
    const ttlVerA = new ForgeVerifier({ manifest: cJob.manifest, verifierSigner: vKp1, attestationTtlSec: 1_200, maxSkewMs: 300_000 });
    const ttlVerB = new ForgeVerifier({ manifest: cJob.manifest, verifierSigner: vKp2, attestationTtlSec: 1_200, maxSkewMs: 300_000 });
    const cappedTtlVer = new ForgeVerifier({
      manifest: cJob.manifest,
      verifierSigner: vKp1,
      attestationTtlSec: FORGE_CLAIM_GRACE_PERIOD_SEC + 10_000,
    });
    assert.equal(ttlVerA.receiptExpiryUnix, cJob.manifest.expiresAtUnix + 1_200);
    assert.equal(ttlVerB.receiptExpiryUnix, cJob.manifest.expiresAtUnix + 1_200);
    assert.equal(cappedTtlVer.receiptExpiryUnix, cJob.manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC);

    const covBytes = f32ToBytes(new Float32Array([2, 0.25, 0.25, 3]));
    const ttlArt = buildSignedArtifact(cJob.manifest, cJob.manifestHash, wKp1, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'd500000000000001' });
    const ttlResA = await ttlVerA.verifyArtifact(ttlArt, { nowMs: NOW_MS });
    const ttlResB = await ttlVerB.verifyArtifact(ttlArt, { nowMs: NOW_MS + 120_000 });
    assert.equal(ttlResA.ok, true);
    assert.equal(ttlResB.ok, true);
    if (ttlResA.ok && ttlResB.ok) {
      assert.equal(ttlResA.attestation.expiry, cJob.manifest.expiresAtUnix + 1_200);
      assert.equal(ttlResB.attestation.expiry, ttlResA.attestation.expiry);
      assert.equal(ttlResB.attestation.eip712DigestHex, ttlResA.attestation.eip712DigestHex);
    }

    // 2. P1-1: Two verifiers omitting evmSignerAddress sharing ONE EVM key cannot pass requireOnChainQuorum for minQuorumVerifiers=2
    const sharedKeyV1 = new ForgeVerifier({
      manifest: cJob.manifest,
      verifierSigner: vKp1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
    });
    const sharedKeyV2 = new ForgeVerifier({
      manifest: cJob.manifest,
      verifierSigner: vKp2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
    });
    const sharedKeyEval = createForgeSubmissionEvaluator([{
      manifest: cJob.manifest,
      verifiers: [sharedKeyV1, sharedKeyV2],
      requireOnChainQuorum: true,
    }]);
    const calibLease = {
      leaseId: '33'.repeat(16),
      jobHash: cJob.manifestHash,
      slotIndex: 0,
      roundIndex: 0,
      workloadKind: 'calib_stats' as const,
      workerAnonId: wId1,
      leasedAtMs: NOW_MS,
      expiresAtMs: NOW_MS + 60_000,
      maxDeadlineMs: NOW_MS + 60_000,
    };
    const sharedKeyArt = buildSignedArtifact(cJob.manifest, cJob.manifestHash, wKp1, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'd500000000000002' });
    const sharedKeyOut = await sharedKeyEval.evaluate({ manifest: cJob.manifest, lease: calibLease, artifactBytes: sharedKeyArt, nowMs: NOW_MS });
    assert.equal(sharedKeyOut.accepted, false);
    assert.equal(sharedKeyOut.payoutReady, false);
    assert.equal(sharedKeyOut.reason, 'Insufficient on-chain EVM quorum signatures');

    // Distinct EVM keys omitting evmSignerAddress recover true addresses, sort ascending, and pass P2-5 deep-clone immutability!
    const distinctV1 = new ForgeVerifier({
      manifest: cJob.manifest,
      verifierSigner: vKp1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
    });
    const distinctV2 = new ForgeVerifier({
      manifest: cJob.manifest,
      verifierSigner: vKp2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    const distinctEval = createForgeSubmissionEvaluator([{
      manifest: cJob.manifest,
      verifiers: [distinctV1, distinctV2],
      requireOnChainQuorum: true,
    }]);
    const distinctArt = buildSignedArtifact(cJob.manifest, cJob.manifestHash, wKp1, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { nonceHex: 'd500000000000003' });
    const distinctOut = await distinctEval.evaluate({ manifest: cJob.manifest, lease: calibLease, artifactBytes: distinctArt, nowMs: NOW_MS });
    assert.equal(distinctOut.accepted, true);
    assert.equal(distinctOut.payoutReady, true);
    const snapA = distinctEval.getAcceptedAttestations(cJob.manifestHash);
    const snapB = distinctEval.getAcceptedAttestations(cJob.manifestHash);
    assert.equal(snapA.length, 1);
    assert.deepEqual(snapA[0]!.evmSigners, [TEST_ADDR_LOW, TEST_ADDR_HIGH]);
    assert.notEqual(snapA[0], snapB[0]);
    assert.notEqual(snapA[0]!.evmSignatures, snapB[0]!.evmSignatures);
    assert.notEqual(snapA[0]!.verifierAttestations, snapB[0]!.verifierAttestations);
    assert.throws(() => { (snapA[0]!.evmSignatures as string[]).push('0x00'); }, TypeError);
    assert.throws(() => { (snapA[0]!.evmSigners as string[]).push('0x00'); }, TypeError);
    assert.throws(() => { (snapA[0]!.verifierAttestations![0] as { verifierSigHex: string }).verifierSigHex = '00'; }, TypeError);

    // Wrong-signer synthetic EVM signature when evmSignerAddress is set fails as non-byzantine AttestationFailed
    const badSignerV = new ForgeVerifier({
      manifest: cJob.manifest,
      verifierSigner: vKp1,
      evmSignerAddress: TEST_ADDR_LOW,
      evmSigner: async () => `0x${'aa'.repeat(32)}${'55'.repeat(32)}1b`,
    });
    const badSignerRes = await badSignerV.verifyArtifact(
      buildSignedArtifact(cJob.manifest, cJob.manifestHash, wKp1, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'd500000000000004' }),
      { nowMs: NOW_MS },
    );
    assert.equal(badSignerRes.ok, false);
    if (!badSignerRes.ok) assert.equal(badSignerRes.code, 'AttestationFailed');

    // 3. P3: registerPipeline rejects aggregator.targetQuorum !== manifest.slotSpec.targetQuorum
    const dJob = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train', totalParams: 8, innerSteps: 2, targetQuorum: 2, overcommitExtra: 0,
        outerLr: 0.2, outerMomentum: 0.5, maxRounds: 2, byzantineMode: 'trimmed_mean', maxByzantineFraction: 0.25,
      },
      verificationPolicy: { minGradL2Norm: 0.1, maxGradL2Norm: 50, requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    });
    const badQuorumAgg = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(1.5), targetQuorum: 3 });
    const dVer = new ForgeVerifier({
      manifest: dJob.manifest,
      verifierSigner: vKp1,
      evmSignerAddress: TEST_ADDR_LOW,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest: dJob.manifest, verifier: dVer, aggregator: badQuorumAgg }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // 4. P1-5 atomic deferred commit & abort + P2-4 async promise notifications & destroy()
    const agg = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(1.5) });
    let failAsyncSlot = true;
    let failAsyncRound = true;
    const asyncErrors: ForgeNotificationEvent[] = [];
    const asyncDeliveredSnapshots: Float32Array[] = [];
    const asyncDeliveredSlots: string[] = [];
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown): void => { unhandled.push(reason); };
    process.on('unhandledRejection', onUnhandled);

    try {
      const asyncEval = createForgeSubmissionEvaluator([{
        manifest: dJob.manifest,
        verifier: dVer,
        aggregator: agg,
        onSlotAttested: async (_att, meta) => {
          await new Promise((r) => setTimeout(r, 5));
          if (failAsyncSlot) throw new Error('async slot webhook down');
          asyncDeliveredSlots.push(meta.workerAnonId);
        },
        onRoundCompleted: async (round) => {
          await new Promise((r) => setTimeout(r, 5));
          if (failAsyncRound) throw new Error('async round webhook down');
          asyncDeliveredSnapshots.push(new Float32Array(round.weightsSnapshot));
        },
        onNotificationError: (_err, event) => { asyncErrors.push(event); },
      }]);

      const gradFrame = encodePseudoGradient({ values: new Float32Array(8).fill(0.5), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
      const lease1 = {
        leaseId: '41'.repeat(16),
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train' as const,
        workerAnonId: wId1,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      };
      const lease2 = {
        leaseId: '42'.repeat(16),
        jobHash: dJob.manifestHash,
        slotIndex: 1,
        roundIndex: 0,
        workloadKind: 'disagg_train' as const,
        workerAnonId: wId2,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      };

      // Deferred evaluate + abort via commit(false): zero aggregator mutation, double-invoke rejected
      const artAbort = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp1, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradFrame.byteLength], data: gradFrame },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'd500000000000010' });
      const deferredAbort = await asyncEval.evaluate({
        manifest: dJob.manifest,
        lease: lease1,
        artifactBytes: artAbort,
        nowMs: NOW_MS,
        deferCommit: true,
      });
      assert.equal(deferredAbort.accepted, true);
      assert.equal(agg.pendingSubmissions, 0);
      const abortRes = (deferredAbort.commit as (shouldCommit?: boolean) => ForgeSubmissionOutcome)(false);
      assert.equal(abortRes.accepted, false);
      assert.equal(abortRes.reason, 'Commit aborted');
      assert.equal(agg.pendingSubmissions, 0);
      const secondCall = deferredAbort.commit!();
      assert.equal(secondCall.accepted, false);

      // Deferred evaluate + stale lease rejected at commit time without mutating aggregator
      let leaseActive = true;
      const artStale = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp1, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradFrame.byteLength], data: gradFrame },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'd500000000000011' });
      const deferredStale = await asyncEval.evaluate({
        manifest: dJob.manifest,
        lease: lease1,
        artifactBytes: artStale,
        nowMs: NOW_MS,
        deferCommit: true,
        isLeaseActiveForCommit: () => leaseActive,
      });
      leaseActive = false;
      const staleRes = deferredStale.commit!();
      assert.equal(staleRes.accepted, false);
      assert.equal(staleRes.byzantine, false);
      assert.equal(staleRes.nonPenalizing, true);
      assert.equal(staleRes.payoutReady, false);
      assert.equal(agg.pendingSubmissions, 0);

      // Commit worker 1 + worker 2 to close round 0 and trigger async notifications
      const artW1 = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp1, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradFrame.byteLength], data: gradFrame },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'd500000000000012' });
      const d1 = await asyncEval.evaluate({ manifest: dJob.manifest, lease: lease1, artifactBytes: artW1, nowMs: NOW_MS, deferCommit: true });
      assert.equal(agg.pendingSubmissions, 0);
      const c1 = d1.commit!();
      assert.equal(c1.accepted, true);
      assert.equal(c1.roundClosed, false);
      assert.equal(agg.pendingSubmissions, 1);

      const artW2 = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp2, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradFrame.byteLength], data: gradFrame },
      ], { slotIndex: 1, roundIndex: 0, nonceHex: 'd500000000000013' });
      const d2 = await asyncEval.evaluate({ manifest: dJob.manifest, lease: lease2, artifactBytes: artW2, nowMs: NOW_MS, deferCommit: true });
      assert.equal(agg.roundIndex, 0);
      const c2 = d2.commit!();
      assert.equal(c2.accepted, true);
      assert.equal(c2.roundClosed, true);
      assert.equal(agg.roundIndex, 1);

      // Dispatch async callbacks (all reject first time -> caught cleanly, no UnhandledPromiseRejection, enqueued for retry!)
      c2.postCommitNotify!();
      await new Promise((r) => setTimeout(r, 30));
      assert.equal(unhandled.length, 0);
      assert.equal(asyncErrors.length, 3); // 2 slot_attested + 1 round_completed
      assert.equal(asyncEval.getPendingNotificationCount(), 3);

      // Retry async notifications -> succeed with intact non-zero weightsSnapshot!
      failAsyncSlot = false;
      failAsyncRound = false;
      assert.deepEqual(asyncEval.retryFailedNotifications(), {
        dispatched: 3,
        succeeded: 0,
        pending: 3,
        remaining: 3,
      });
      assert.equal(asyncEval.getPendingNotificationCount(), 3);
      await new Promise((r) => setTimeout(r, 30));
      assert.equal(unhandled.length, 0);
      assert.equal(asyncEval.getPendingNotificationCount(), 0);
      assert.equal(asyncDeliveredSlots.length, 2);
      assert.equal(asyncDeliveredSnapshots.length, 1);
      assert.ok(asyncDeliveredSnapshots[0]!.some((v) => v !== 0), 'retainedSnapshot must NOT be zeroized before async notification succeeds');

      // Enqueue a failing async notification, then destroy() -> empties/zeroizes everything cleanly!
      failAsyncSlot = true;
      failAsyncRound = true;
      const gradR1 = encodePseudoGradient({ values: new Float32Array(8).fill(0.25), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 1, innerSteps: 2 });
      const artR1W1 = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp1, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradR1.byteLength], data: gradR1 },
      ], { slotIndex: 0, roundIndex: 1, nonceHex: 'd500000000000014' });
      const artR1W2 = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKp2, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradR1.byteLength], data: gradR1 },
      ], { slotIndex: 1, roundIndex: 1, nonceHex: 'd500000000000015' });
      await asyncEval.evaluate({ manifest: dJob.manifest, lease: { ...lease1, leaseId: '51'.repeat(16), roundIndex: 1 }, artifactBytes: artR1W1, nowMs: NOW_MS });
      await asyncEval.evaluate({ manifest: dJob.manifest, lease: { ...lease2, leaseId: '52'.repeat(16), roundIndex: 1 }, artifactBytes: artR1W2, nowMs: NOW_MS });
      // Destroy while async notifications are still in-flight!
      asyncEval.destroy();
      await new Promise((r) => setTimeout(r, 30));
      assert.equal(unhandled.length, 0);
      assert.equal(asyncEval.getPendingNotificationCount(), 0);
      assert.deepEqual(asyncEval.getAcceptedAttestations(dJob.manifestHash), []);
      assert.deepEqual(asyncEval.getCompletedRounds(dJob.manifestHash), []);
      assert.equal(asyncEval.getInitialRoundCheckpoint(dJob.manifestHash), undefined);
      assert.deepEqual(asyncEval.retryFailedNotifications(), { dispatched: 0, succeeded: 0, pending: 0, remaining: 0 });
      assert.deepEqual(await asyncEval.retryFailedNotificationsAsync(), { dispatched: 0, succeeded: 0, failed: 0, remaining: 0 });
      assert.throws(
        () => asyncEval.registerPipeline({ manifest: dJob.manifest, verifier: dVer, aggregator: agg }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      const afterDestroyOut = await asyncEval.evaluate({ manifest: dJob.manifest, lease: lease1, artifactBytes: artW1, nowMs: NOW_MS });
      assert.equal(afterDestroyOut.accepted, false);
      assert.equal(afterDestroyOut.byzantine, false);
      assert.equal(afterDestroyOut.infraFailure, true);
      assert.equal(afterDestroyOut.nonPenalizing, true);
      assert.equal(afterDestroyOut.payoutReady, false);
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  });

  it('enforces P2-4 on-chain verifier limit, P1-2 streaming early quorum & timeout zeroization, P1-1 failure classification, and P2-1 async retry accounting', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const workerAnonId = deriveWorkerAnonId(witnessKp.publicKeyBytes);
    const covBytes = f32ToBytes(new Float32Array([2, 0.25, 0.25, 3]));

    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotCount: 4,
      slotSpec: { kind: 'calib_stats', shardCount: 4, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 2,
      },
    });
    const baseLease = {
      leaseId: '77'.repeat(16),
      jobHash: manifestHash,
      slotIndex: 0,
      roundIndex: 0,
      workloadKind: 'calib_stats' as const,
      workerAnonId,
      leasedAtMs: NOW_MS,
      expiresAtMs: NOW_MS + 60_000,
      maxDeadlineMs: NOW_MS + 60_000,
    };

    // 1. P2-4: requireOnChainQuorum accepts up to FORGE_MAX_VERIFIERS (32) and rejects 33, plus verifierTimeoutMs bounds
    const makeVerifierSet = (count: number): ForgeVerifier[] => {
      const list: ForgeVerifier[] = [];
      for (let i = 1; i <= count; i++) {
        const pk = `0x${i.toString(16).padStart(64, '0')}`;
        const addr = deriveEvmAddressFromSecp256k1PrivateKey(pk);
        list.push(
          new ForgeVerifier({
            manifest,
            verifierSigner: generateWitnessKeyPair(),
            evmSignerAddress: addr,
            evmSigner: async (d) => signEvmDigestSecp256k1(d, pk),
          }),
        );
      }
      return list;
    };
    const thirtyTwoVerifiers = makeVerifierSet(FORGE_MAX_VERIFIERS);
    const thirtyThreeVerifiers = [
      ...thirtyTwoVerifiers,
      new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: deriveEvmAddressFromSecp256k1PrivateKey(`0x${(FORGE_MAX_VERIFIERS + 1).toString(16).padStart(64, '0')}`),
        evmSigner: async (d) => signEvmDigestSecp256k1(d, `0x${(FORGE_MAX_VERIFIERS + 1).toString(16).padStart(64, '0')}`),
      }),
    ];
    const eval32 = createForgeSubmissionEvaluator([{
      manifest,
      verifiers: thirtyTwoVerifiers,
      requireOnChainQuorum: true,
      verifierTimeoutMs: 300_000,
    }]);
    eval32.destroy();
    assert.throws(
      () => createForgeSubmissionEvaluator([{
        manifest,
        verifiers: thirtyThreeVerifiers,
        requireOnChainQuorum: true,
      }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    for (const badTimeout of [0, -10, 300_001, 1.5, Number.NaN]) {
      assert.throws(
        () => createForgeSubmissionEvaluator([{
          manifest,
          verifiers: thirtyTwoVerifiers.slice(0, 2),
          verifierTimeoutMs: badTimeout,
        }]),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
    }

    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown): void => { unhandled.push(reason); };
    process.on('unhandledRejection', onUnhandled);
    try {
      // 2. P1-2: 2-of-3 streaming early quorum resolves immediately while Verifier #3 is still pending,
      //    and subsequent late resolution OR late rejection produces zero unhandled rejections and zeroizes late buffers!
      let releaseSlowV3!: () => void;
      const slowV3Artifacts: Uint8Array[] = [];
      const slowV3Results: ForgeVerificationResult[] = [];

      const vFast1 = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_HIGH,
        evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
      });
      const vFast2 = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_LOW,
        evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
      });
      const vSlowInner = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_MID,
        evmSigner: async (d) => {
          await new Promise<void>((r) => { releaseSlowV3 = r; });
          return signEvmDigestSecp256k1(d, TEST_PK_MID);
        },
      });
      const vSlowResolveProxy = Object.create(vSlowInner) as ForgeVerifier;
      vSlowResolveProxy.verifyArtifact = async (bytes, ctx) => {
        slowV3Artifacts.push(bytes);
        const res = await vSlowInner.verifyArtifact(bytes, ctx);
        slowV3Results.push(res);
        return res;
      };

      const earlyEval = createForgeSubmissionEvaluator([{
        manifest,
        verifiers: [vFast1, vFast2, vSlowResolveProxy],
        requireOnChainQuorum: true,
        verifierTimeoutMs: 5_000,
      }]);
      const artEarly1 = buildSignedArtifact(manifest, manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000001' });

      const earlyOut1 = await earlyEval.evaluate({
        manifest,
        lease: baseLease,
        artifactBytes: artEarly1,
        nowMs: NOW_MS,
      });
      // Immediately zero caller's buffer before slow Verifier #3 finishes!
      secureZero(artEarly1);
      assert.equal(earlyOut1.accepted, true);
      assert.equal(earlyOut1.payoutReady, true);
      assert.equal(slowV3Artifacts.length, 1, 'Verifier #3 must have started');
      assert.equal(slowV3Results.length, 0, 'evaluate() must resolve BEFORE Verifier #3 finishes');
      assert.ok(slowV3Artifacts[0]!.some((b) => b !== 0), 'artifactCopy must remain intact while slow Verifier #3 runs');

      // Now let slow Verifier #3 finish late -> late unpacked tensors & shared artifactCopy MUST be zeroized!
      releaseSlowV3();
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(unhandled.length, 0);
      assert.equal(slowV3Results.length, 1);
      const lateRes = slowV3Results[0]!;
      assert.equal(lateRes.ok, true);
      if (lateRes.ok) {
        for (const t of lateRes.unpacked.tensors) {
          assert.ok(t.data.every((b) => b === 0), 'late verifier tensors must be zeroized immediately');
        }
      }
      assert.ok(slowV3Artifacts[0]!.every((b) => b === 0), 'artifactCopy must be zeroized after last verifier settles');

      // Sub-case B: late REJECTION of Verifier #3 produces zero unhandled rejections and still zeroizes artifactCopy
      let rejectSlowV3!: (err: Error) => void;
      const slowRejectState: { artifact?: Uint8Array } = {};
      const vSlowRejectInner = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_MID,
        evmSigner: async () => new Promise<string>((_res, rej) => { rejectSlowV3 = rej; }),
      });
      const vSlowRejectProxy = Object.create(vSlowRejectInner) as ForgeVerifier;
      vSlowRejectProxy.verifyArtifact = async (bytes, ctx) => {
        slowRejectState.artifact = bytes;
        await new Promise<void>((_res, rej) => { rejectSlowV3 = rej; });
        return vSlowRejectInner.verifyArtifact(bytes, ctx);
      };
      const earlyRejEval = createForgeSubmissionEvaluator([{
        manifest,
        verifiers: [
          new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair(), evmSignerAddress: TEST_ADDR_HIGH, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH) }),
          new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair(), evmSignerAddress: TEST_ADDR_LOW, evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW) }),
          vSlowRejectProxy,
        ],
        requireOnChainQuorum: true,
        verifierTimeoutMs: 5_000,
      }]);
      const artEarly2 = buildSignedArtifact(manifest, manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000002' });
      const earlyOut2 = await earlyRejEval.evaluate({
        manifest,
        lease: baseLease,
        artifactBytes: artEarly2,
        nowMs: NOW_MS,
      });
      assert.equal(earlyOut2.accepted, true);
      assert.equal(earlyOut2.payoutReady, true);
      rejectSlowV3(new Error('late verifier transport crash'));
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(unhandled.length, 0);
      assert.ok(slowRejectState.artifact && slowRejectState.artifact.every((b) => b === 0));

      // Sub-case C: requireOnChainQuorum waits for a 3rd EVM-capable verifier when first 2 P-256 verifiers only have 1 EVM sig
      const vWaitEvm1 = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_HIGH,
        evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
      });
      const vWaitP256Only = new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair() });
      const vWaitEvm2Slow = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_LOW,
        evmSigner: async (d) => {
          await new Promise((r) => setTimeout(r, 25));
          return signEvmDigestSecp256k1(d, TEST_PK_LOW);
        },
      });
      const waitEvmEval = createForgeSubmissionEvaluator([{
        manifest,
        verifiers: [vWaitEvm1, vWaitP256Only, vWaitEvm2Slow],
        requireOnChainQuorum: true,
        verifierTimeoutMs: 2_000,
      }]);
      const artWaitEvm = buildSignedArtifact(manifest, manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000003' });
      const waitEvmOut = await waitEvmEval.evaluate({ manifest, lease: baseLease, artifactBytes: artWaitEvm, nowMs: NOW_MS });
      assert.equal(waitEvmOut.accepted, true);
      assert.equal(waitEvmOut.payoutReady, true);
      assert.deepEqual((waitEvmOut.attestation as ForgePayoutAttestation).evmSigners, [TEST_ADDR_LOW, TEST_ADDR_HIGH]);

      // 3. P1-2: Verifier timeout returns infraFailure + nonPenalizing quickly without hanging, and zeroizes late result!
      let releaseHung!: () => void;
      const hungState: { artifact?: Uint8Array; result?: ForgeVerificationResult } = {};
      const singleManifest = makeManifest(sponsorKp, {
        workloadKind: 'calib_stats',
        slotCount: 4,
        slotSpec: { kind: 'calib_stats', shardCount: 4, hiddenDim: 2, sampleCount: 16 },
        verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
      });
      const vHungInner = new ForgeVerifier({
        manifest: singleManifest.manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSignerAddress: TEST_ADDR_LOW,
        evmSigner: async (d) => {
          await new Promise<void>((r) => { releaseHung = r; });
          return signEvmDigestSecp256k1(d, TEST_PK_LOW);
        },
      });
      const vHungProxy = Object.create(vHungInner) as ForgeVerifier;
      vHungProxy.verifyArtifact = async (bytes, ctx) => {
        hungState.artifact = bytes;
        const res = await vHungInner.verifyArtifact(bytes, ctx);
        hungState.result = res;
        return res;
      };
      const timeoutEval = createForgeSubmissionEvaluator([{
        manifest: singleManifest.manifest,
        verifier: vHungProxy,
        verifierTimeoutMs: 40,
      }]);
      const singleLease = { ...baseLease, jobHash: singleManifest.manifestHash };
      const artTimeout = buildSignedArtifact(singleManifest.manifest, singleManifest.manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000004' });
      const tStart = Date.now();
      const timeoutOut = await timeoutEval.evaluate({
        manifest: singleManifest.manifest,
        lease: singleLease,
        artifactBytes: artTimeout,
        nowMs: NOW_MS,
      });
      const elapsedMs = Date.now() - tStart;
      assert.ok(elapsedMs < 1_000, `Expected quick timeout, took ${elapsedMs}ms`);
      assert.equal(timeoutOut.accepted, false);
      assert.equal(timeoutOut.byzantine, false);
      assert.equal(timeoutOut.infraFailure, true);
      assert.equal(timeoutOut.nonPenalizing, true);
      assert.equal(timeoutOut.payoutReady, false);
      assert.ok(hungState.artifact && hungState.artifact.some((b) => b !== 0));
      releaseHung();
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(unhandled.length, 0);
      assert.ok(hungState.result && hungState.result.ok);
      for (const t of hungState.result.unpacked.tensors) {
        assert.ok(t.data.every((b) => b === 0));
      }
      assert.ok(hungState.artifact.every((b) => b === 0));

      // 4. P1-1: 3 consecutive signer outages return infraFailure+nonPenalizing;
      //    Byzantine + signer outage STILL sets byzantine: true without infraFailure/nonPenalizing;
      //    ExpiredManifest sets nonPenalizing without infraFailure; mismatched merge / inactive commit sets infraFailure+nonPenalizing
      const vOutage = new ForgeVerifier({
        manifest: singleManifest.manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSigner: async () => { throw new Error('KMS unreachable'); },
      });
      const outageEval = createForgeSubmissionEvaluator([{ manifest: singleManifest.manifest, verifier: vOutage }]);
      for (let i = 0; i < 3; i++) {
        const artOutage = buildSignedArtifact(singleManifest.manifest, singleManifest.manifestHash, witnessKp, [
          { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
        ], { nonceHex: `e90000000000001${i}` });
        const out = await outageEval.evaluate({ manifest: singleManifest.manifest, lease: singleLease, artifactBytes: artOutage, nowMs: NOW_MS });
        assert.equal(out.accepted, false);
        assert.equal(out.byzantine, false);
        assert.equal(out.infraFailure, true);
        assert.equal(out.nonPenalizing, true);
        assert.equal(out.payoutReady, false);
      }

      // ExpiredManifest alone -> nonPenalizing: true, infraFailure NOT set
      const vExp = new ForgeVerifier({ manifest: singleManifest.manifest, verifierSigner: generateWitnessKeyPair() });
      const expEval = createForgeSubmissionEvaluator([{ manifest: singleManifest.manifest, verifier: vExp }]);
      const expiredNowMs = singleManifest.manifest.expiresAtUnix * 1000;
      const artExp = buildSignedArtifact(singleManifest.manifest, singleManifest.manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { timestampMs: expiredNowMs, nonceHex: 'e900000000000020' });
      const expOut = await expEval.evaluate({ manifest: singleManifest.manifest, lease: singleLease, artifactBytes: artExp, nowMs: expiredNowMs });
      assert.equal(expOut.accepted, false);
      assert.equal(expOut.byzantine, false);
      assert.equal(expOut.infraFailure, undefined);
      assert.equal(expOut.nonPenalizing, true);
      assert.equal(expOut.payoutReady, false);

      // Worker Byzantine failure + signer outage STILL sets byzantine: true (and infraFailure/nonPenalizing NOT set!)
      const vMixedOutage = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        evmSigner: async () => { throw new Error('KMS outage'); },
      });
      const vMixedByz = new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair() });
      const vMixedByzProxy = Object.create(vMixedByz) as ForgeVerifier;
      vMixedByzProxy.verifyArtifact = async () => ({
        ok: false,
        stage: 'gate3',
        code: 'HeldoutChallengeFailed',
        reason: 'Byzantine heldout failure',
      });
      const mixedEval = createForgeSubmissionEvaluator([{
        manifest,
        verifiers: [vMixedOutage, vMixedByzProxy],
      }]);
      const artMixed = buildSignedArtifact(manifest, manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000021' });
      const mixedOut = await mixedEval.evaluate({ manifest, lease: baseLease, artifactBytes: artMixed, nowMs: NOW_MS });
      assert.equal(mixedOut.accepted, false);
      assert.equal(mixedOut.byzantine, true);
      assert.equal(mixedOut.infraFailure, undefined);
      assert.equal(mixedOut.nonPenalizing, undefined);
      assert.equal(mixedOut.payoutReady, false);

      // Mismatched verifier attestation expiry during merge -> infraFailure: true, nonPenalizing: true
      const vMerge1 = new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair() });
      const vMerge2 = new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair() });
      const vMerge2Drifted = Object.create(vMerge2) as ForgeVerifier;
      const vDriftedReal = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        receiptExpiryUnix: manifest.expiresAtUnix,
      });
      vMerge2Drifted.verifyArtifact = async (bytes, ctx) => vDriftedReal.verifyArtifact(bytes, ctx);
      const driftEval = createForgeSubmissionEvaluator([{ manifest, verifiers: [vMerge1, vMerge2Drifted] }]);
      const artDrift = buildSignedArtifact(manifest, manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000022' });
      const driftOut = await driftEval.evaluate({ manifest, lease: baseLease, artifactBytes: artDrift, nowMs: NOW_MS });
      assert.equal(driftOut.accepted, false);
      assert.equal(driftOut.byzantine, false);
      assert.equal(driftOut.infraFailure, true);
      assert.equal(driftOut.nonPenalizing, true);
      assert.equal(driftOut.payoutReady, false);

      // Deferred commit after evaluator destroy() -> infraFailure: true, nonPenalizing: true
      const vCommitDestroy = new ForgeVerifier({ manifest: singleManifest.manifest, verifierSigner: generateWitnessKeyPair() });
      const destroyCommitEval = createForgeSubmissionEvaluator([{ manifest: singleManifest.manifest, verifier: vCommitDestroy }]);
      const artDestroyCommit = buildSignedArtifact(singleManifest.manifest, singleManifest.manifestHash, witnessKp, [
        { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
      ], { nonceHex: 'e900000000000023' });
      const deferredBeforeDestroy = await destroyCommitEval.evaluate({
        manifest: singleManifest.manifest,
        lease: singleLease,
        artifactBytes: artDestroyCommit,
        nowMs: NOW_MS,
        deferCommit: true,
      });
      assert.equal(deferredBeforeDestroy.accepted, true);
      destroyCommitEval.destroy();
      const afterDestroyCommit = deferredBeforeDestroy.commit!();
      assert.equal(afterDestroyCommit.accepted, false);
      assert.equal(afterDestroyCommit.byzantine, false);
      assert.equal(afterDestroyCommit.infraFailure, true);
      assert.equal(afterDestroyCommit.nonPenalizing, true);
      assert.equal(afterDestroyCommit.payoutReady, false);

      // 5. P2-1: Async rejecting onNotificationError produces zero unhandledRejection, and honest async retry accounting
      const dJob = makeManifest(sponsorKp, {
        workloadKind: 'disagg_train',
        slotCount: 1,
        slotSpec: {
          kind: 'disagg_train',
          totalParams: 8,
          innerSteps: 2,
          targetQuorum: 1,
          overcommitExtra: 0,
          outerLr: 0.2,
          outerMomentum: 0.5,
          maxRounds: 2,
          byzantineMode: 'trimmed_mean',
          maxByzantineFraction: 0.25,
        },
        verificationPolicy: {
          minGradL2Norm: 0.1,
          maxGradL2Norm: 50,
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
      });
      const dAgg = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
      const dVer = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
      let shouldFailRound = true;
      let errHookCalls = 0;
      const deliveredRoundSnapshots: Float32Array[] = [];

      const asyncNotifyEval = createForgeSubmissionEvaluator([{
        manifest: dJob.manifest,
        verifier: dVer,
        aggregator: dAgg,
        onRoundCompleted: async (round) => {
          await new Promise((r) => setTimeout(r, 10));
          if (shouldFailRound) throw new Error('async round webhook 503');
          deliveredRoundSnapshots.push(new Float32Array(round.weightsSnapshot));
        },
        onNotificationError: async () => {
          errHookCalls++;
          await new Promise((r) => setTimeout(r, 5));
          throw new Error('async error reporter crashed');
        },
      }]);

      const gradFrame = encodePseudoGradient({
        values: new Float32Array(8).fill(0.5),
        mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
        stepIndex: 0,
        innerSteps: 2,
      });
      const dArt = buildSignedArtifact(dJob.manifest, dJob.manifestHash, witnessKp, [
        { name: 'grad_frame', dtype: 'u8', shape: [gradFrame.byteLength], data: gradFrame },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'e900000000000030' });
      const dOut = await asyncNotifyEval.evaluate({
        manifest: dJob.manifest,
        lease: {
          leaseId: '88'.repeat(16),
          jobHash: dJob.manifestHash,
          slotIndex: 0,
          roundIndex: 0,
          workloadKind: 'disagg_train',
          workerAnonId,
          leasedAtMs: NOW_MS,
          expiresAtMs: NOW_MS + 60_000,
          maxDeadlineMs: NOW_MS + 60_000,
        },
        artifactBytes: dArt,
        nowMs: NOW_MS,
      });
      assert.equal(dOut.accepted, true);
      assert.equal(dOut.roundClosed, true);
      // Still in-flight immediately after evaluate() -> counted in getPendingNotificationCount()!
      assert.equal(asyncNotifyEval.getPendingNotificationCount(), 1);
      await new Promise((r) => setTimeout(r, 30));
      assert.equal(unhandled.length, 0);
      assert.equal(errHookCalls, 1);
      assert.equal(asyncNotifyEval.getPendingNotificationCount(), 1);

      // Sync retryFailedNotifications() while async callback still fails -> honest pending accounting!
      const syncRetry = asyncNotifyEval.retryFailedNotifications();
      assert.deepEqual(syncRetry, { dispatched: 1, succeeded: 0, pending: 1, remaining: 1 });
      assert.equal(asyncNotifyEval.getPendingNotificationCount(), 1);
      await new Promise((r) => setTimeout(r, 30));
      assert.equal(unhandled.length, 0);
      assert.equal(errHookCalls, 2);
      assert.equal(asyncNotifyEval.getPendingNotificationCount(), 1);

      // Async retryFailedNotificationsAsync() while still failing -> { dispatched: 1, succeeded: 0, failed: 1, remaining: 1 }
      const asyncRetryFail = await asyncNotifyEval.retryFailedNotificationsAsync();
      assert.deepEqual(asyncRetryFail, { dispatched: 1, succeeded: 0, failed: 1, remaining: 1 });
      await new Promise((r) => setTimeout(r, 15));
      assert.equal(unhandled.length, 0);
      assert.equal(errHookCalls, 3);
      assert.equal(asyncNotifyEval.getPendingNotificationCount(), 1);

      // Recover and retry via retryFailedNotificationsAsync() -> { dispatched: 1, succeeded: 1, failed: 0, remaining: 0 }
      shouldFailRound = false;
      const asyncRetryOk = await asyncNotifyEval.retryFailedNotificationsAsync();
      assert.deepEqual(asyncRetryOk, { dispatched: 1, succeeded: 1, failed: 0, remaining: 0 });
      assert.equal(asyncNotifyEval.getPendingNotificationCount(), 0);
      assert.equal(deliveredRoundSnapshots.length, 1);
      assert.ok(deliveredRoundSnapshots[0]!.some((v) => v !== 0));
      assert.equal(unhandled.length, 0);
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  });

  it('rejects workerPayoutAddress === manifest.escrowContract in Gate 1 as penalizing worker fault, aborts hung quorum collectors on destroy(), and enforces 32-verifier cap unconditionally', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const workerAnonId = deriveWorkerAnonId(witnessKp.publicKeyBytes);
    const { manifest, manifestHash } = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotCount: 1,
      slotSpec: { kind: 'calib_stats', shardCount: 1, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });

    // P1: workerPayoutAddress === escrowContract MUST fail in Gate 1 as penalizing InvalidHeader BEFORE nonceCache insertion
    const verifier = new ForgeVerifier({
      manifest,
      verifierSigner: generateWitnessKeyPair(),
      evmSignerAddress: TEST_ADDR_LOW,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    const evaluator = createForgeSubmissionEvaluator([{ manifest, verifier, requireOnChainQuorum: true }]);
    const covBytes = f32ToBytes(new Float32Array([2, 0.5, 0.5, 3]));
    const badPayoutArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], {
      slotIndex: 0,
      roundIndex: 0,
      nonceHex: 'f100000000000001',
      workerPayoutAddress: manifest.escrowContract,
    });
    const badRes = await evaluator.evaluate({
      manifest,
      lease: {
        leaseId: '91'.repeat(16),
        jobHash: manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'calib_stats',
        workerAnonId,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: badPayoutArt,
      nowMs: NOW_MS,
    });
    assert.equal(badRes.accepted, false);
    assert.equal(badRes.infraFailure, undefined);
    assert.equal(badRes.nonPenalizing, undefined);
    assert.match(badRes.reason ?? '', /gate1:InvalidHeader/i);
    assert.equal(verifier.nonceCache.size, 0, 'Gate 1 failure must not pollute nonceCache');
    evaluator.destroy();

    // P2-A: destroy() MUST abort active hung quorum collectors immediately (never waiting full verifierTimeoutMs)
    let releaseHung!: () => void;
    const hungGate = new Promise<void>((r) => { releaseHung = r; });
    const hungVerifier = new ForgeVerifier({
      manifest,
      verifierSigner: generateWitnessKeyPair(),
      evmSignerAddress: TEST_ADDR_LOW,
      evmSigner: async (d) => {
        await hungGate;
        return signEvmDigestSecp256k1(d, TEST_PK_LOW);
      },
    });
    const destroyEval = createForgeSubmissionEvaluator([{
      manifest,
      verifier: hungVerifier,
      requireOnChainQuorum: true,
      verifierTimeoutMs: 60_000,
    }]);
    const okArt = buildSignedArtifact(manifest, manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { slotIndex: 0, roundIndex: 0, nonceHex: 'f100000000000002' });
    const startedAt = Date.now();
    const pendingEval = destroyEval.evaluate({
      manifest,
      lease: {
        leaseId: '92'.repeat(16),
        jobHash: manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'calib_stats',
        workerAnonId,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: okArt,
      nowMs: NOW_MS,
    });
    await new Promise((r) => setTimeout(r, 10));
    destroyEval.destroy();
    const destroyedOut = await pendingEval;
    const elapsedMs = Date.now() - startedAt;
    assert.equal(destroyedOut.accepted, false);
    assert.equal(destroyedOut.infraFailure, true);
    assert.equal(destroyedOut.nonPenalizing, true);
    assert.match(destroyedOut.reason ?? '', /destroyed/i);
    assert.ok(elapsedMs < 2_000, `destroy() must abort immediately without waiting 60s (elapsed=${elapsedMs}ms)`);
    releaseHung();
    await new Promise((r) => setTimeout(r, 10));

    // P3-2: registerPipeline enforces FORGE_MAX_VERIFIERS (32) unconditionally (even with requireOnChainQuorum: false)
    const tooManyVerifiers = Array.from({ length: FORGE_MAX_VERIFIERS + 1 }, () =>
      new ForgeVerifier({ manifest, verifierSigner: generateWitnessKeyPair() }),
    );
    assert.throws(
      () => createForgeSubmissionEvaluator([{ manifest, verifiers: tooManyVerifiers, requireOnChainQuorum: false }]),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
  });

  it('prevents exact-ms nonce replay at T + 2*maxSkewMs, rejects float32-absorbed no-op gradients, and enforces runtime pipeline isolation/zeroization/destroy invariants', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const witnessKp = generateWitnessKeyPair();
    const covBytes = f32ToBytes(new Float32Array([2, 0.5, 0.5, 3]));

    // 1. Exact-ms replay regression (maxSkewMs = 150_000): default ttlMs is 2*maxSkewMs + 1_000 = 301_000,
    //    custom ttlMs === 2*maxSkewMs is rejected, and replay at T + 300_000 is caught as ReplayDetected!
    const calib = makeManifest(sponsorKp, {
      workloadKind: 'calib_stats',
      slotCount: 2,
      slotSpec: { kind: 'calib_stats', shardCount: 2, hiddenDim: 2, sampleCount: 16 },
      verificationPolicy: { requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
    });
    assert.throws(
      () => new ForgeVerifier({
        manifest: calib.manifest,
        verifierSigner: verifierKp,
        maxSkewMs: 150_000,
        nonceCache: new BoundedNonceCache({ ttlMs: 300_000 }),
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    const skewVerifier = new ForgeVerifier({
      manifest: calib.manifest,
      verifierSigner: verifierKp,
      maxSkewMs: 150_000,
    });
    assert.equal(skewVerifier.nonceCache.ttlMs, 301_000);
    const T = NOW_MS;
    const edgeArt = buildSignedArtifact(calib.manifest, calib.manifestHash, witnessKp, [
      { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
    ], { timestampMs: T + 150_000, nonceHex: 'ab00000000000001' });
    const firstVerify = await skewVerifier.verifyArtifact(edgeArt, { nowMs: T });
    assert.equal(firstVerify.ok, true);
    const replayAtBoundary = await skewVerifier.verifyArtifact(edgeArt, { nowMs: T + 300_000 });
    assert.equal(replayAtBoundary.ok, false);
    if (!replayAtBoundary.ok) {
      assert.equal(replayAtBoundary.stage, 'gate1');
      assert.equal(replayAtBoundary.code, 'ReplayDetected');
    }

    // 1b. ForgeVerifier constructor rejects requireConfidential / hardware_tee with requireWitness: false
    const confNoWitness = {
      ...calib.manifest,
      verificationPolicy: { ...calib.manifest.verificationPolicy, requireConfidential: true, requireWitness: false },
    };
    const teeNoWitness = {
      ...calib.manifest,
      requiredPrivacyTier: 'hardware_tee' as const,
      verificationPolicy: { ...calib.manifest.verificationPolicy, requireConfidential: false, requireWitness: false },
    };
    assert.throws(
      () => new ForgeVerifier({ manifest: confNoWitness, verifierSigner: verifierKp }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
    assert.throws(
      () => new ForgeVerifier({ manifest: teeNoWitness, verifierSigner: verifierKp }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    // 2. Float32 rounding no-op gradient regression: TOPK [1e-20, 0, 0, 0] against [1, 2, 3, 4]
    //    with requireHeldoutChallenge: true and minGradL2Norm: undefined MUST fail with GradNormOutOfBounds BEFORE evaluateHeldoutLoss!
    const noopDisagg = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotCount: 1,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 4,
        innerSteps: 2,
        targetQuorum: 1,
        overcommitExtra: 0,
        outerLr: 0.2,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        maxGradL2Norm: 50,
        requireHeldoutChallenge: true,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const noopVerifier = new ForgeVerifier({ manifest: noopDisagg.manifest, verifierSigner: verifierKp });
    const tinyTopkFrame = encodePseudoGradient({
      values: new Float32Array([1e-20, 0, 0, 0]),
      mode: TF_GRAD_MODE.TOPK_INT8_BLK64,
      stepIndex: 0,
      innerSteps: 2,
      topK: 1,
    });
    const tinyTopkArt = buildSignedArtifact(noopDisagg.manifest, noopDisagg.manifestHash, witnessKp, [
      { name: 'grad_frame', dtype: 'u8', shape: [tinyTopkFrame.byteLength], data: tinyTopkFrame },
    ], { nonceHex: 'ab00000000000002' });
    let lossEvalCalls = 0;
    const tinyRes = await noopVerifier.verifyArtifact(tinyTopkArt, {
      nowMs: NOW_MS,
      disaggTrain: {
        expectedRoundIndex: 0,
        currentWeights: new Float32Array([1, 2, 3, 4]),
        evaluateHeldoutLoss: (w) => {
          lossEvalCalls++;
          return 0.5 * w.reduce((acc, v) => acc + v * v, 0);
        },
      },
    });
    assert.equal(tinyRes.ok, false);
    if (!tinyRes.ok) {
      assert.equal(tinyRes.stage, 'gate3');
      assert.equal(tinyRes.code, 'GradNormOutOfBounds');
    }
    assert.equal(lossEvalCalls, 0, 'evaluateHeldoutLoss must not run when candidate step is absorbed by float32 rounding');

    // 3. Re-registering pipeline clears stale pendingParticipants (no stale OLD_LEASE_A in roundReceipts)
    const dJob = makeManifest(sponsorKp, {
      workloadKind: 'disagg_train',
      slotCount: 2,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 8,
        innerSteps: 2,
        targetQuorum: 2,
        overcommitExtra: 0,
        outerLr: 0.2,
        outerMomentum: 0.5,
        maxRounds: 2,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      verificationPolicy: {
        minGradL2Norm: 0.1,
        maxGradL2Norm: 50,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const wKpA = generateWitnessKeyPair();
    const wKpB = generateWitnessKeyPair();
    const wKpC = generateWitnessKeyPair();
    const wIdA = deriveWorkerAnonId(wKpA.publicKeyBytes);
    const wIdB = deriveWorkerAnonId(wKpB.publicKeyBytes);
    const wIdC = deriveWorkerAnonId(wKpC.publicKeyBytes);

    const posGrad = encodePseudoGradient({ values: new Float32Array(8).fill(1.0), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });
    const negGrad = encodePseudoGradient({ values: new Float32Array(8).fill(-1.0), mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 2 });

    const aggOld = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
    const verOld = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
    const reregEval = createForgeSubmissionEvaluator([{ manifest: dJob.manifest, verifier: verOld, aggregator: aggOld }]);

    const artOldA = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpA, [
      { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
    ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000010' });
    const oldOutA = await reregEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'OLD_LEASE_A',
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdA,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: artOldA,
      nowMs: NOW_MS,
    });
    assert.equal(oldOutA.accepted, true);
    assert.equal(oldOutA.roundClosed, false);

    // Replace pipeline with a fresh aggregator/verifier; OLD_LEASE_A must be purged!
    const aggNew = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
    const verNew = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
    reregEval.registerPipeline({ manifest: dJob.manifest, verifier: verNew, aggregator: aggNew });

    const artNewB = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpB, [
      { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
    ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000011' });
    const artNewC = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpC, [
      { name: 'grad_frame', dtype: 'u8', shape: [negGrad.byteLength], data: negGrad },
    ], { slotIndex: 1, roundIndex: 0, nonceHex: 'ab00000000000012' });
    const newOutB = await reregEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'NEW_LEASE_B',
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdB,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: artNewB,
      nowMs: NOW_MS,
    });
    assert.equal(newOutB.accepted, true);
    const abortOutC = await reregEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'NEW_LEASE_C',
        jobHash: dJob.manifestHash,
        slotIndex: 1,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdC,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: artNewC,
      nowMs: NOW_MS,
    });
    assert.equal(abortOutC.roundAborted, true);
    const receiptLeases = (abortOutC.roundReceipts ?? []).map((r) => r.leaseId);
    assert.deepEqual(new Set(receiptLeases), new Set(['NEW_LEASE_B', 'NEW_LEASE_C']));
    assert.equal(receiptLeases.includes('OLD_LEASE_A'), false);
    reregEval.destroy();
    aggOld.destroy();
    aggNew.destroy();

    // 4. rollbackCommit() zeroes publishedCheckpoint.weights AND leaves aggregator unmutated
    const aggRb = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
    const verRb = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
    const rbEval = createForgeSubmissionEvaluator([{ manifest: dJob.manifest, verifier: verRb, aggregator: aggRb }]);
    const rbArtA = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpA, [
      { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
    ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000020' });
    await rbEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'rb-lease-a',
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdA,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: rbArtA,
      nowMs: NOW_MS,
    });
    assert.equal(aggRb.pendingSubmissions, 1);
    const rbArtB = buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpB, [
      { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
    ], { slotIndex: 1, roundIndex: 0, nonceHex: 'ab00000000000021' });
    const rbDeferred = await rbEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'rb-lease-b',
        jobHash: dJob.manifestHash,
        slotIndex: 1,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdB,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: rbArtB,
      nowMs: NOW_MS,
      deferCommit: true,
      twoPhaseCommit: true,
    });
    const rbPrepared = rbDeferred.commit!();
    assert.equal(rbPrepared.roundClosed, true);
    assert.ok(rbPrepared.publishedCheckpoint);
    assert.ok(rbPrepared.publishedCheckpoint.weights.some((v) => v !== 0));
    rbPrepared.rollbackCommit!();
    assert.equal(rbPrepared.publishedCheckpoint.weights.every((v) => v === 0), true);
    assert.equal(aggRb.roundIndex, 0);
    assert.equal(aggRb.pendingSubmissions, 1);
    rbEval.destroy();
    aggRb.destroy();

    // 5. Post-destroy() finalizeCommit() calls prep.abort() without mutating external aggregator
    //    (covers non-closing, closing + publishedCheckpoint zeroing, and aborted branches!)
    // 5a. Non-closing branch
    const aggPostNc = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
    const verPostNc = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
    const postNcEval = createForgeSubmissionEvaluator([{ manifest: dJob.manifest, verifier: verPostNc, aggregator: aggPostNc }]);
    const ncDef = await postNcEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'nc-lease-a',
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdA,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpA, [
        { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000030' }),
      nowMs: NOW_MS,
      deferCommit: true,
      twoPhaseCommit: true,
    });
    const ncPrep = ncDef.commit!();
    assert.equal(ncPrep.roundClosed, false);
    postNcEval.destroy();
    ncPrep.finalizeCommit!();
    assert.equal(aggPostNc.pendingSubmissions, 0, 'destroyed finalizeCommit must abort instead of mutating aggregator');
    // Confirm aggregator pendingTransition was released cleanly
    const ncProbe = aggPostNc.prepareVerifiedGradient({
      workerAnonId: wIdA,
      slotIndex: 0,
      roundIndex: 0,
      delta: new Float32Array(8).fill(1.0),
      attestation: (await verPostNc.verifyArtifact(
        buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpB, [
          { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
        ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000031' }),
        { nowMs: NOW_MS },
      ) as Extract<ForgeVerificationResult, { ok: true }>).attestation,
    });
    ncProbe.abort();
    aggPostNc.destroy();

    // 5b. Closing branch
    const aggPostClose = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
    const initialShaClose = aggPostClose.checkpointSha256;
    const verPostClose = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
    const postCloseEval = createForgeSubmissionEvaluator([{ manifest: dJob.manifest, verifier: verPostClose, aggregator: aggPostClose }]);
    await postCloseEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'cl-lease-a',
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdA,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpA, [
        { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000040' }),
      nowMs: NOW_MS,
    });
    const closeDef = await postCloseEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'cl-lease-b',
        jobHash: dJob.manifestHash,
        slotIndex: 1,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdB,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpB, [
        { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
      ], { slotIndex: 1, roundIndex: 0, nonceHex: 'ab00000000000041' }),
      nowMs: NOW_MS,
      deferCommit: true,
      twoPhaseCommit: true,
    });
    const closePrep = closeDef.commit!();
    assert.equal(closePrep.roundClosed, true);
    assert.ok(closePrep.publishedCheckpoint);
    assert.ok(closePrep.publishedCheckpoint.weights.some((v) => v !== 0));
    postCloseEval.destroy();
    closePrep.finalizeCommit!();
    assert.equal(aggPostClose.roundIndex, 0);
    assert.equal(aggPostClose.pendingSubmissions, 1);
    assert.equal(aggPostClose.checkpointSha256, initialShaClose);
    assert.equal(closePrep.publishedCheckpoint.weights.every((v) => v === 0), true);
    aggPostClose.destroy();

    // 5c. Aborted branch
    const aggPostAbort = new StreamingDiLoCoAggregator({ manifest: dJob.manifest, initialWeights: new Float32Array(8).fill(2.0) });
    const verPostAbort = new ForgeVerifier({ manifest: dJob.manifest, verifierSigner: generateWitnessKeyPair() });
    const postAbortEval = createForgeSubmissionEvaluator([{ manifest: dJob.manifest, verifier: verPostAbort, aggregator: aggPostAbort }]);
    await postAbortEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'ab-lease-a',
        jobHash: dJob.manifestHash,
        slotIndex: 0,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdA,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpA, [
        { name: 'grad_frame', dtype: 'u8', shape: [posGrad.byteLength], data: posGrad },
      ], { slotIndex: 0, roundIndex: 0, nonceHex: 'ab00000000000050' }),
      nowMs: NOW_MS,
    });
    const abDef = await postAbortEval.evaluate({
      manifest: dJob.manifest,
      lease: {
        leaseId: 'ab-lease-b',
        jobHash: dJob.manifestHash,
        slotIndex: 1,
        roundIndex: 0,
        workloadKind: 'disagg_train',
        workerAnonId: wIdB,
        leasedAtMs: NOW_MS,
        expiresAtMs: NOW_MS + 60_000,
        maxDeadlineMs: NOW_MS + 60_000,
      },
      artifactBytes: buildSignedArtifact(dJob.manifest, dJob.manifestHash, wKpB, [
        { name: 'grad_frame', dtype: 'u8', shape: [negGrad.byteLength], data: negGrad },
      ], { slotIndex: 1, roundIndex: 0, nonceHex: 'ab00000000000051' }),
      nowMs: NOW_MS,
      deferCommit: true,
      twoPhaseCommit: true,
    });
    const abPrep = abDef.commit!();
    assert.equal(abPrep.roundAborted, true);
    postAbortEval.destroy();
    abPrep.finalizeCommit!();
    assert.equal(aggPostAbort.pendingSubmissions, 1, 'destroyed aborted finalizeCommit must not clear aggregator submissions');
    aggPostAbort.destroy();

    // 6. Mid-batch destroy() inside retryFailedNotifications() and retryFailedNotificationsAsync() stops dispatching remaining tasks
    for (const mode of ['sync', 'async'] as const) {
      let failInitial = true;
      let retryCalls = 0;
      const vRetry = new ForgeVerifier({ manifest: calib.manifest, verifierSigner: generateWitnessKeyPair() });
      let retryEval!: ReturnType<typeof createForgeSubmissionEvaluator>;
      retryEval = createForgeSubmissionEvaluator([{
        manifest: calib.manifest,
        verifier: vRetry,
        onSlotAttested: () => {
          if (failInitial) throw new Error('initial failure');
          retryCalls++;
          retryEval.destroy();
        },
      }]);
      for (let i = 0; i < 2; i++) {
        await retryEval.evaluate({
          manifest: calib.manifest,
          lease: {
            leaseId: `retry-${mode}-${i}`,
            jobHash: calib.manifestHash,
            slotIndex: i,
            roundIndex: 0,
            workloadKind: 'calib_stats',
            workerAnonId: wIdA,
            leasedAtMs: NOW_MS,
            expiresAtMs: NOW_MS + 60_000,
            maxDeadlineMs: NOW_MS + 60_000,
          },
          artifactBytes: buildSignedArtifact(calib.manifest, calib.manifestHash, wKpA, [
            { name: 'covariance', dtype: 'f32', shape: [2, 2], data: covBytes },
          ], { slotIndex: i, nonceHex: `ab000000000000${mode === 'sync' ? '6' : '7'}${i}` }),
          nowMs: NOW_MS,
        });
      }
      assert.equal(retryEval.getPendingNotificationCount(), 2);
      failInitial = false;
      if (mode === 'sync') {
        const res = retryEval.retryFailedNotifications();
        assert.deepEqual(res, { dispatched: 1, succeeded: 1, pending: 0, remaining: 0 });
      } else {
        const res = await retryEval.retryFailedNotificationsAsync();
        assert.deepEqual(res, { dispatched: 1, succeeded: 1, failed: 0, remaining: 0 });
      }
      assert.equal(retryCalls, 1, `mid-batch destroy (${mode}) must skip remaining tasks`);
    }
  });
});
