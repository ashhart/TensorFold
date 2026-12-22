import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  StreamingDiLoCoAggregator,
  aggregateRobustGradient,
  computeCheckpointSha256,
  type ByzantineAggregationMode,
} from '../src/aggregator.js';
import {
  computeSlotHash,
  signPayoutAttestation,
  type ForgePayoutAttestation,
} from '../src/eip712.js';
import {
  computeForgeManifestHash,
  deriveManifestEscrowJobId,
  signForgeManifest,
  type ForgeJobManifest,
} from '../src/manifest.js';
import { ForgeError } from '../src/types.js';

const ESCROW = '0x1111111111111111111111111111111111111111';
const SPONSOR_ADDR = '0x3333333333333333333333333333333333333333';
const ESCROW_SALT = `0x${'0a'.repeat(32)}`;
const COMMIT_SHA = 'a'.repeat(40);
const MERKLE_ROOT = 'b'.repeat(64);
const DIM = 16;

function makeDisaggManifest(
  sponsorKp: ReturnType<typeof generateWitnessKeyPair>,
  mode: ByzantineAggregationMode,
  targetQuorum: number,
  overcommitExtra: number,
): { manifest: ForgeJobManifest; manifestHash: string; escrowJobId: string } {
  const manifest = signForgeManifest(
    {
      version: 1,
      jobId: `forge-diloco-${mode}`,
      modelId: 'Qwen/Qwen3-30B-A3B',
      modelCommitSha: COMMIT_SHA,
      weightsMerkleRoot: MERKLE_ROOT,
      workloadKind: 'disagg_train',
      slotCount: targetQuorum + overcommitExtra,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: DIM,
        innerSteps: 4,
        targetQuorum,
        overcommitExtra,
        outerLr: 0.35,
        outerMomentum: 0.4,
        maxRounds: 8,
        byzantineMode: mode,
        maxByzantineFraction: 0.25,
      },
      bountyPerSlotUsdc: 1_000_000n,
      escrowContract: ESCROW,
      escrowSponsorAddress: SPONSOR_ADDR,
      escrowSaltHex: ESCROW_SALT,
      chainId: 8453,
      maxLeaseMs: 600_000,
      verificationPolicy: {
        minGradL2Norm: 0.001,
        maxGradL2Norm: 1000,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
      allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
      minFreeMemMib: 8_192,
      sponsorPubKeyHex: sponsorKp.publicKeyHex,
      createdAtUnix: 1_700_000_000,
      expiresAtUnix: 1_700_086_400,
    },
    sponsorKp,
  );
  const manifestHash = computeForgeManifestHash(manifest);
  const escrowJobId = deriveManifestEscrowJobId(manifest, manifestHash)!;
  return { manifest, manifestHash, escrowJobId };
}

function quadraticLoss(theta: Float32Array, target: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < theta.length; i++) {
    const diff = theta[i]! - target[i]!;
    sum += diff * diff;
  }
  return 0.5 * sum;
}

function deterministicNoise(workerIdx: number, round: number, coord: number): number {
  const x = Math.sin((workerIdx + 1) * 12.9898 + (round + 1) * 78.233 + (coord + 1) * 37.719) * 43758.5453;
  return (x - Math.floor(x) - 0.5) * 0.04;
}

async function makeAttestation(
  verifierKp: ReturnType<typeof generateWitnessKeyPair>,
  manifestHash: string,
  escrowJobId: string,
  roundIndex: number,
  slotIndex: number,
  workerNum: number,
): Promise<ForgePayoutAttestation> {
  const addrHex = workerNum.toString(16).padStart(40, '0');
  return signPayoutAttestation({
    domain: { chainId: 8453, verifyingContract: ESCROW },
    receipt: {
      jobId: escrowJobId,
      slotHash: computeSlotHash(manifestHash, roundIndex, slotIndex),
      artifactHash: `0x${((roundIndex * 16 + slotIndex + 1) & 0xff).toString(16).padStart(2, '0').repeat(32)}`,
      payoutRecipient: `0x${addrHex}`,
      amountUsdc: 1_000_000n,
      expiry: 1_700_172_800,
    },
    signer: verifierKp,
  });
}

describe('StreamingDiLoCoAggregator Byzantine resilience and quorum convergence', () => {
  for (const mode of ['trimmed_mean', 'krum_median'] as const) {
    it(`converges over 5 rounds under ${mode} while catching sign-flip and 50x scaling attackers`, async () => {
      const sponsorKp = generateWitnessKeyPair();
      const verifierKp = generateWitnessKeyPair();
      const { manifest, manifestHash, escrowJobId } = makeDisaggManifest(sponsorKp, mode, 8, 0);

      const thetaStar = Float32Array.from({ length: DIM }, (_, i) => (i % 2 === 0 ? 1.5 : -1.25) * (1 + i * 0.1));
      const initialWeights = Float32Array.from({ length: DIM }, (_, i) => -2.0 + i * 0.25);
      const initialLoss = quadraticLoss(initialWeights, thetaStar);

      const agg = new StreamingDiLoCoAggregator({
        manifest,
        manifestHash,
        initialWeights,
        byzantineMode: mode,
        maxByzantineFraction: 0.25,
      });
      assert.equal(agg.checkpointSha256, computeCheckpointSha256(0, initialWeights));

      const honestIds = ['honest-0', 'honest-1', 'honest-2', 'honest-3', 'honest-4', 'honest-5'];
      const signFlipId = 'byz-sign-flip';
      const scale50Id = 'byz-scale-50x';

      let prevCheckpoint = agg.checkpointSha256;
      for (let round = 0; round < 5; round++) {
        const w = agg.getWeightsSnapshot();
        const trueGrad = Float32Array.from({ length: DIM }, (_, j) => w[j]! - thetaStar[j]!);

        // Submit 6 honest workers + 2 Byzantine attackers
        for (let h = 0; h < honestIds.length; h++) {
          const delta = Float32Array.from({ length: DIM }, (_, j) => trueGrad[j]! + deterministicNoise(h, round, j));
          const att = await makeAttestation(verifierKp, manifestHash, escrowJobId, round, h, h + 1);
          const sub = agg.submitVerifiedGradient({
            workerAnonId: honestIds[h]!,
            slotIndex: h,
            roundIndex: round,
            delta,
            attestation: att,
          });
          assert.equal(sub.accepted, true);
          assert.equal(sub.finalized, false);
        }

        const flipDelta = Float32Array.from({ length: DIM }, (_, j) => -trueGrad[j]!);
        const flipAtt = await makeAttestation(verifierKp, manifestHash, escrowJobId, round, 6, 99);
        const flipSub = agg.submitVerifiedGradient({
          workerAnonId: signFlipId,
          slotIndex: 6,
          roundIndex: round,
          delta: flipDelta,
          attestation: flipAtt,
        });
        assert.equal(flipSub.accepted, true);
        assert.equal(flipSub.finalized, false);

        const scaleDelta = Float32Array.from({ length: DIM }, (_, j) => 50 * trueGrad[j]!);
        const scaleAtt = await makeAttestation(verifierKp, manifestHash, escrowJobId, round, 7, 100);
        const lastSub = agg.submitVerifiedGradient({
          workerAnonId: scale50Id,
          slotIndex: 7,
          roundIndex: round,
          delta: scaleDelta,
          attestation: scaleAtt,
        });
        assert.equal(lastSub.accepted, true);
        assert.equal(lastSub.finalized, true);
        if (!lastSub.finalized) throw new Error('Expected round finalization');

        const res = lastSub.result;
        assert.equal(res.roundIndex, round);
        assert.equal(agg.roundIndex, round + 1);
        assert.notEqual(res.checkpointSha256, prevCheckpoint);
        assert.equal(res.checkpointSha256, computeCheckpointSha256(round + 1, res.weightsSnapshot));
        prevCheckpoint = res.checkpointSha256;

        // Both Byzantine attackers MUST be caught and excluded from acceptedAttestations
        const rejectedSet = new Set(res.rejectedByzantineWorkers);
        assert.equal(rejectedSet.has(signFlipId), true);
        assert.equal(rejectedSet.has(scale50Id), true);
        assert.equal(res.rejectedByzantineWorkers.length, 2);

        const acceptedSet = new Set(res.acceptedWorkers);
        assert.equal(acceptedSet.size, 6);
        for (const id of honestIds) assert.equal(acceptedSet.has(id), true);
        assert.equal(res.acceptedAttestations.length, 6);
        for (const att of res.acceptedAttestations) {
          assert.notEqual(att.payoutRecipient, flipAtt.payoutRecipient);
          assert.notEqual(att.payoutRecipient, scaleAtt.payoutRecipient);
        }
      }

      const finalLoss = quadraticLoss(agg.getWeightsSnapshot(), thetaStar);
      assert.ok(
        finalLoss < initialLoss * 0.01,
        `${mode} expected >99% loss reduction: initial=${initialLoss}, final=${finalLoss}`,
      );
    });
  }

  it('closes overcommitted quorum (K=6 of 8) cleanly without waiting for stragglers and rejects duplicate/stale submissions', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const { manifest, manifestHash, escrowJobId } = makeDisaggManifest(sponsorKp, 'trimmed_mean', 6, 2);
    const initialWeights = new Float32Array(DIM).fill(3.0);
    const agg = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights });

    const grad = new Float32Array(DIM).fill(1.0);
    for (let i = 0; i < 5; i++) {
      const att = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, i, i + 1);
      const r = agg.submitVerifiedGradient({
        workerAnonId: `worker-${i}`,
        slotIndex: i,
        roundIndex: 0,
        delta: grad,
        attestation: att,
      });
      assert.equal(r.accepted, true);
      assert.equal(r.finalized, false);
    }

    // Duplicate worker in the same round is rejected without inflating quorum count
    const dupAtt = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 0, 1);
    const dupRes = agg.submitVerifiedGradient({
      workerAnonId: 'worker-0',
      slotIndex: 5,
      roundIndex: 0,
      delta: grad,
      attestation: dupAtt,
    });
    assert.equal(dupRes.accepted, false);
    assert.equal(agg.pendingSubmissions, 5);

    // Non-finite gradient rejected cleanly
    const badGrad = new Float32Array(DIM).fill(1.0);
    badGrad[3] = Number.NaN;
    const nanRes = agg.submitVerifiedGradient({
      workerAnonId: 'worker-nan',
      slotIndex: 5,
      roundIndex: 0,
      delta: badGrad,
      attestation: dupAtt,
    });
    assert.equal(nanRes.accepted, false);

    // 6th distinct worker reaches quorum K=6 (out of 8 overcommitted slots) -> round closes immediately
    const att5 = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 5, 6);
    const closeRes = agg.submitVerifiedGradient({
      workerAnonId: 'worker-5',
      slotIndex: 5,
      roundIndex: 0,
      delta: grad,
      attestation: att5,
    });
    assert.equal(closeRes.accepted, true);
    assert.equal(closeRes.finalized, true);
    assert.equal(agg.roundIndex, 1);
    assert.equal(agg.pendingSubmissions, 0);

    // Stragglers 6 and 7 arriving late for round 0 are cleanly rejected as stale
    for (const sIdx of [6, 7]) {
      const stragglerAtt = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, sIdx, sIdx + 1);
      const stale = agg.submitVerifiedGradient({
        workerAnonId: `worker-${sIdx}`,
        slotIndex: sIdx,
        roundIndex: 0,
        delta: grad,
        attestation: stragglerAtt,
      });
      assert.equal(stale.accepted, false);
      assert.equal(stale.finalized, false);
    }
    assert.equal(agg.roundIndex, 1);
    assert.equal(agg.pendingSubmissions, 0);

    // Rejects wrong manifestHash on construction
    assert.throws(
      () => new StreamingDiLoCoAggregator({ manifest, manifestHash: '0'.repeat(64), initialWeights }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
  });

  it('rejects zero, orthogonal, and subnormal gradients and trims spikes in trimmed_mean without choking honest krum_median peers', async () => {
    const base = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1]);
    const zero = new Float32Array(8);
    const ortho = new Float32Array([1, -1, 1, -1, 1, -1, 1, -1]);
    const subnormal = new Float32Array(8).fill(0.01); // normRatio = 0.01 < 0.05

    for (const mode of ['trimmed_mean', 'krum_median'] as const) {
      const entries = [
        { workerAnonId: 'h0', delta: base },
        { workerAnonId: 'h1', delta: base },
        { workerAnonId: 'h2', delta: base },
        { workerAnonId: 'h3', delta: base },
        { workerAnonId: 'h4', delta: base },
        { workerAnonId: 'h5', delta: base },
        { workerAnonId: 'zero-w', delta: zero },
        { workerAnonId: 'ortho-w', delta: ortho },
        { workerAnonId: 'tiny-w', delta: subnormal },
      ];
      const res = aggregateRobustGradient(entries, { mode, maxByzantineFraction: 0.35 });
      assert.equal(res.roundAborted, false);
      assert.deepEqual(new Set(res.rejectedByzantineWorkers), new Set(['zero-w', 'ortho-w', 'tiny-w']));
      assert.equal(res.acceptedWorkers.length, 6);
    }

    // trimmed_mean uses coordinate-wise trimmed mean over honestIdx (filtering subtle single-coord spikes)
    const spiky = new Float32Array([6.0, 1, 1, 1, 1, 1, 1, 1]); // positive cosine & normRatio ~2.29 <= 4.0
    const trimEntries = [
      { workerAnonId: 'h0', delta: base },
      { workerAnonId: 'h1', delta: base },
      { workerAnonId: 'h2', delta: base },
      { workerAnonId: 'h3', delta: base },
      { workerAnonId: 'h4', delta: base },
      { workerAnonId: 'spiky', delta: spiky },
    ];
    const trimRes = aggregateRobustGradient(trimEntries, { mode: 'trimmed_mean', maxByzantineFraction: 0.25 });
    assert.equal(trimRes.roundAborted, false);
    assert.ok(Math.abs(trimRes.aggregate[0]! - 1.0) < 1e-5, `Expected coordinate-wise trimmed value ~1.0, got ${trimRes.aggregate[0]}`);

    // krum_median NEVER chokes honest workers when 100% of workers are honest
    const allHonest = Array.from({ length: 8 }, (_, i) => ({
      workerAnonId: `honest-${i}`,
      delta: Float32Array.from({ length: 8 }, (__, j) => 1 + deterministicNoise(i, 0, j)),
    }));
    const krumHonest = aggregateRobustGradient(allHonest, { mode: 'krum_median', maxByzantineFraction: 0.25 });
    assert.equal(krumHonest.roundAborted, false);
    assert.equal(krumHonest.rejectedByzantineWorkers.length, 0);
    assert.equal(krumHonest.acceptedWorkers.length, 8);

    // krum_median enforces n >= 2f + 3 (n=4 -> effectiveF=0): accepts 4/4 honest, catches 1 sign-flipper
    const smallHonest = allHonest.slice(0, 4);
    const krumSmall = aggregateRobustGradient(smallHonest, { mode: 'krum_median', maxByzantineFraction: 0.25 });
    assert.equal(krumSmall.acceptedWorkers.length, 4);
    assert.equal(krumSmall.rejectedByzantineWorkers.length, 0);

    const krumSmallByz = [
      ...allHonest.slice(0, 3),
      { workerAnonId: 'flip', delta: new Float32Array(8).fill(-1) },
    ];
    const krumSmallByzRes = aggregateRobustGradient(krumSmallByz, { mode: 'krum_median', maxByzantineFraction: 0.25 });
    assert.equal(krumSmallByzRes.roundAborted, false);
    assert.deepEqual(krumSmallByzRes.rejectedByzantineWorkers, ['flip']);
    assert.equal(krumSmallByzRes.acceptedWorkers.length, 3);
  });

  it('aborts rounds cleanly on opposing-gradient cancellation or float32 overflow and supports destroy/zeroize', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const { manifest, manifestHash, escrowJobId } = makeDisaggManifest(sponsorKp, 'trimmed_mean', 4, 0);
    const initialWeights = new Float32Array(DIM).fill(2.0);
    const agg = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights });
    const initialCheckpoint = agg.checkpointSha256;

    // 2 workers submit +1, 2 workers submit -1 -> robust reference cancels to 0 -> roundAborted with empty rejected list
    const pos = new Float32Array(DIM).fill(1.0);
    const neg = new Float32Array(DIM).fill(-1.0);
    for (let i = 0; i < 4; i++) {
      const att = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, i, i + 1);
      const r = agg.submitVerifiedGradient({
        workerAnonId: `w-${i}`,
        slotIndex: i,
        roundIndex: 0,
        delta: i < 2 ? pos : neg,
        attestation: att,
      });
      if (i < 3) {
        assert.equal(r.accepted, true);
        assert.equal(r.finalized, false);
      } else {
        assert.equal(r.accepted, false);
        assert.equal(r.finalized, false);
        if (!r.accepted) {
          assert.equal(r.aborted, true);
          assert.deepEqual(r.rejectedByzantineWorkers, []);
        }
      }
    }
    assert.equal(agg.roundIndex, 0);
    assert.equal(agg.pendingSubmissions, 0);
    assert.equal(agg.checkpointSha256, initialCheckpoint);
    assert.deepEqual(Array.from(agg.getWeightsSnapshot()), Array.from(initialWeights));

    // Float32 overflow in outer step aborts safely without mutating weights or roundIndex
    const hugeWeights = new Float32Array(DIM).fill(3e38);
    const overflowAgg = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights: hugeWeights, targetQuorum: 1 });
    const hugeGrad = new Float32Array(DIM).fill(-3e38);
    const ovAtt = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 0, 1);
    const ovRes = overflowAgg.submitVerifiedGradient({
      workerAnonId: 'w-ov', slotIndex: 0, roundIndex: 0, delta: hugeGrad, attestation: ovAtt,
    });
    assert.equal(ovRes.accepted, false);
    assert.equal(overflowAgg.roundIndex, 0);
    assert.equal(overflowAgg.pendingSubmissions, 0);
    assert.deepEqual(Array.from(overflowAgg.getWeightsSnapshot()), Array.from(hugeWeights));

    // destroy() wipes weights, velocity, and pending submissions
    const attPending = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 0, 1);
    agg.submitVerifiedGradient({ workerAnonId: 'w-p', slotIndex: 0, roundIndex: 0, delta: pos, attestation: attPending });
    assert.equal(agg.pendingSubmissions, 1);
    agg.destroy();
    assert.equal(agg.pendingSubmissions, 0);
    assert.equal(agg.getWeightsSnapshot().every((v) => v === 0), true);
    const afterDestroy = agg.submitVerifiedGradient({ workerAnonId: 'w-p2', slotIndex: 0, roundIndex: 0, delta: pos, attestation: attPending });
    assert.equal(afterDestroy.accepted, false);
  });

  it('supports two-phase prepareVerifiedGradient commit/abort without mutating weights or roundIndex on abort', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const { manifest, manifestHash, escrowJobId } = makeDisaggManifest(sponsorKp, 'trimmed_mean', 2, 0);
    const initialWeights = new Float32Array(DIM).fill(2.0);
    const agg = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights });
    const initialSha = agg.checkpointSha256;

    const grad = new Float32Array(DIM).fill(0.5);
    const att0 = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 0, 1);
    const att1 = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 1, 2);

    // Non-closing prepare + abort leaves pendingSubmissions = 0
    const p0Abort = agg.prepareVerifiedGradient({
      workerAnonId: 'w-0', slotIndex: 0, roundIndex: 0, delta: grad, attestation: att0,
    });
    assert.equal(p0Abort.outcome.accepted, true);
    assert.equal(p0Abort.outcome.finalized, false);
    assert.equal(agg.pendingSubmissions, 0);
    assert.throws(
      () => agg.prepareVerifiedGradient({ workerAnonId: 'w-1', slotIndex: 1, roundIndex: 0, delta: grad, attestation: att1 }),
      (e: unknown) => e instanceof Error && (e as { code?: string }).code === 'InvalidInput',
    );
    p0Abort.abort();
    assert.equal(agg.pendingSubmissions, 0);

    // Non-closing prepare + commit stores w-0
    const p0Commit = agg.prepareVerifiedGradient({
      workerAnonId: 'w-0', slotIndex: 0, roundIndex: 0, delta: grad, attestation: att0,
    });
    p0Commit.commit();
    assert.equal(agg.pendingSubmissions, 1);

    // Closing prepare + abort leaves roundIndex = 0, weights unchanged, and w-0 still pending, while zeroizing snapshot
    const p1Abort = agg.prepareVerifiedGradient({
      workerAnonId: 'w-1', slotIndex: 1, roundIndex: 0, delta: grad, attestation: att1,
    });
    assert.equal(p1Abort.outcome.accepted, true);
    assert.equal(p1Abort.outcome.finalized, true);
    assert.equal(agg.roundIndex, 0);
    assert.equal(agg.pendingSubmissions, 1);
    p1Abort.abort();
    assert.equal(agg.roundIndex, 0);
    assert.equal(agg.checkpointSha256, initialSha);
    assert.equal(agg.pendingSubmissions, 1);
    assert.deepEqual(Array.from(agg.getWeightsSnapshot()), Array.from(initialWeights));
    if (p1Abort.outcome.accepted && p1Abort.outcome.finalized) {
      assert.equal(p1Abort.outcome.result.weightsSnapshot.every((v) => v === 0), true);
    }

    // Re-preparing w-1 and committing advances round cleanly
    const p1Commit = agg.prepareVerifiedGradient({
      workerAnonId: 'w-1', slotIndex: 1, roundIndex: 0, delta: grad, attestation: att1,
    });
    p1Commit.commit();
    assert.equal(agg.roundIndex, 1);
    assert.equal(agg.pendingSubmissions, 0);
    assert.notEqual(agg.checkpointSha256, initialSha);
    agg.destroy();
  });

  it('rejects cosineThreshold >= 1 (half-open [-1, 1)) in aggregateRobustGradient and StreamingDiLoCoAggregator', () => {
    const sponsorKp = generateWitnessKeyPair();
    const { manifest, manifestHash } = makeDisaggManifest(sponsorKp, 'trimmed_mean', 2, 0);
    const initialWeights = new Float32Array(DIM).fill(1.0);
    const entries = [
      { workerAnonId: 'w-0', delta: new Float32Array(DIM).fill(1.0) },
      { workerAnonId: 'w-1', delta: new Float32Array(DIM).fill(1.0) },
    ];

    for (const badCosine of [1, 1.0001, -1.0001, Number.NaN, Infinity]) {
      assert.throws(
        () => aggregateRobustGradient(entries, { mode: 'trimmed_mean', maxByzantineFraction: 0.25, cosineThreshold: badCosine }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights, cosineThreshold: badCosine }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
    }

    // Valid endpoints inside [-1, 1) succeed
    for (const okCosine of [-1, 0, 0.99]) {
      const res = aggregateRobustGradient(entries, { mode: 'trimmed_mean', maxByzantineFraction: 0.25, cosineThreshold: okCosine });
      assert.equal(res.roundAborted, false);
      assert.equal(res.acceptedWorkers.length, 2);
      const agg = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights, cosineThreshold: okCosine });
      assert.equal(agg.cosineThreshold, okCosine);
      agg.destroy();
    }
  });

  it('produces identical weights and checkpointSha256 between prepareVerifiedGradient/commit and finalizeRound', async () => {
    const sponsorKp = generateWitnessKeyPair();
    const verifierKp = generateWitnessKeyPair();
    const { manifest, manifestHash, escrowJobId } = makeDisaggManifest(sponsorKp, 'trimmed_mean', 2, 1);
    const initialWeights = new Float32Array(DIM);
    for (let i = 0; i < DIM; i++) initialWeights[i] = (i - 7) * 0.25;
    const g0 = new Float32Array(DIM);
    const g1 = new Float32Array(DIM);
    for (let i = 0; i < DIM; i++) {
      g0[i] = Math.sin(i * 0.5) * 0.4;
      g1[i] = Math.sin(i * 0.5) * 0.42 + 0.01;
    }
    const att0 = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 0, 1);
    const att1 = await makeAttestation(verifierKp, manifestHash, escrowJobId, 0, 1, 2);

    // Path A: auto-finalizing prepareVerifiedGradient -> commit at targetQuorum = 2
    const aggAuto = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights, targetQuorum: 2 });
    aggAuto.submitVerifiedGradient({ workerAnonId: 'w-0', slotIndex: 0, roundIndex: 0, delta: g0, attestation: att0 });
    const autoOut = aggAuto.submitVerifiedGradient({ workerAnonId: 'w-1', slotIndex: 1, roundIndex: 0, delta: g1, attestation: att1 });
    assert.equal(autoOut.accepted && autoOut.finalized, true);

    // Path B: explicit finalizeRound with targetQuorum = 3 and 2 staged submissions
    const aggManual = new StreamingDiLoCoAggregator({ manifest, manifestHash, initialWeights, targetQuorum: 3 });
    aggManual.submitVerifiedGradient({ workerAnonId: 'w-0', slotIndex: 0, roundIndex: 0, delta: g0, attestation: att0 });
    aggManual.submitVerifiedGradient({ workerAnonId: 'w-1', slotIndex: 1, roundIndex: 0, delta: g1, attestation: att1 });
    const manualRes = aggManual.finalizeRound();

    assert.equal(aggAuto.checkpointSha256, aggManual.checkpointSha256);
    assert.equal(aggAuto.checkpointSha256, manualRes.checkpointSha256);
    assert.deepEqual(Array.from(aggAuto.getWeightsSnapshot()), Array.from(aggManual.getWeightsSnapshot()));
    aggAuto.destroy();
    aggManual.destroy();
  });
});
