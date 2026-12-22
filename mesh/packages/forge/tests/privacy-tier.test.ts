import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  ForgeCoordinator,
  ForgeCoordinatorError,
  ForgeError,
  ForgeVerifier,
  ForgeWorkerDaemon,
  canWorkerSatisfyPrivacyTier,
  computeForgeManifestHash,
  createForgeSubmissionEvaluator,
  createLocalForgeClient,
  createReferenceForgeExecutor,
  deriveTeeEnclaveBindingHex,
  deriveWorkerAnonId,
  effectiveRequiredPrivacyTier,
  evaluatePrivacyTierMatch,
  parseForgeManifest,
  serializeForgeManifest,
  signForgeManifest,
  validateTeeAttestationQuote,
  type ForgePrivacyTier,
  type ForgeTeeAttestationQuote,
} from '../src/index.js';

const ESCROW = '0x1111111111111111111111111111111111111111';
const PAYOUT = '0x2222222222222222222222222222222222222222';
const SPONSOR_ADDR = '0x3333333333333333333333333333333333333333';
const ESCROW_SALT = `0x${'0b'.repeat(32)}`;
const MEAS_OK = 'a'.repeat(64);
const MEAS_BAD = 'b'.repeat(64);

function makeQuote(overrides: Partial<ForgeTeeAttestationQuote> = {}, nowUnix = Math.floor(Date.now() / 1000)): ForgeTeeAttestationQuote {
  const raw = Buffer.from('nvidia-cc-tdx-quote-v1-test-payload', 'utf8');
  return {
    platform: 'nvidia_cc_tdx',
    measurementSha256: MEAS_OK,
    enclavePubKeyHex: 'c'.repeat(64),
    quoteHashHex: createHash('sha256').update(raw).digest('hex'),
    quoteBase64: raw.toString('base64'),
    issuedAtUnix: nowUnix - 10,
    expiresAtUnix: nowUnix + 600,
    ...overrides,
  };
}

describe('Forge privacy tiers and fail-closed hardware TEE enforcement', () => {
  it('validates hardware TEE quotes and rejects tampered hashes, expired quotes, and non-TEE platforms', () => {
    const nowUnix = Math.floor(Date.now() / 1000);
    const q = makeQuote({}, nowUnix);
    assert.equal(validateTeeAttestationQuote(q, nowUnix).platform, 'nvidia_cc_tdx');

    // Tampered quoteHashHex must fail closed.
    assert.throws(() => validateTeeAttestationQuote({ ...q, quoteHashHex: '0'.repeat(64) }, nowUnix));
    // Expired quote must fail closed.
    assert.throws(() => validateTeeAttestationQuote({ ...q, expiresAtUnix: nowUnix - 1 }, nowUnix));
    // macOS SIP or arbitrary string is NEVER accepted as a hardware TEE platform.
    assert.throws(() => validateTeeAttestationQuote({ ...q, platform: 'macos_sip' as unknown as ForgeTeeAttestationQuote['platform'] }, nowUnix));
  });

  it('rejects requiredTeeMeasurements unless requiredPrivacyTier is hardware_tee', () => {
    const sponsor = generateWitnessKeyPair();
    const nowUnix = Math.floor(Date.now() / 1000);
    assert.throws(() => signForgeManifest({
      version: 1,
      jobId: 'bad-tee-manifest',
      modelId: 'org/model',
      modelCommitSha: '1'.repeat(40),
      weightsMerkleRoot: '2'.repeat(64),
      workloadKind: 'calib_stats',
      slotCount: 1,
      slotSpec: { shardCount: 1, hiddenDim: 16, sampleCount: 8 },
      bountyPerSlotUsdc: 100_000n,
      escrowContract: ESCROW,
      chainId: 8453,
      maxLeaseMs: 60_000,
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
      allowedBackends: ['cuda'],
      minFreeMemMib: 1024,
      requiredPrivacyTier: 'zero_log_ephemeral',
      requiredTeeMeasurements: [MEAS_OK],
      sponsorPubKeyHex: sponsor.publicKeyHex,
      createdAtUnix: nowUnix - 5,
      expiresAtUnix: nowUnix + 3600,
    }, sponsor));
  });

  it('enforces exact tier satisfaction matrix with zero silent downgrade and fail-closed TEE verification', () => {
    const nowUnix = Math.floor(Date.now() / 1000);
    const quote = makeQuote({}, nowUnix);

    assert.equal(evaluatePrivacyTierMatch({ requiredTier: 'public_open', workerTier: 'public_open', nowUnix }).ok, true);
    assert.equal(evaluatePrivacyTierMatch({ requiredTier: 'zero_log_ephemeral', workerTier: 'public_open', nowUnix }).ok, false);
    assert.equal(evaluatePrivacyTierMatch({ requiredTier: 'zero_log_ephemeral', workerTier: 'zero_log_ephemeral', nowUnix }).ok, true);
    assert.equal(evaluatePrivacyTierMatch({ requiredTier: 'federated_local_data', workerTier: 'zero_log_ephemeral', nowUnix }).ok, false);
    assert.equal(evaluatePrivacyTierMatch({ requiredTier: 'federated_local_data', workerTier: 'federated_local_data', nowUnix }).ok, true);

    // hardware_tee MUST fail closed when verifier is omitted!
    const noVerifier = evaluatePrivacyTierMatch({
      requiredTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_OK],
      workerTier: 'hardware_tee',
      teeAttestation: quote,
      nowUnix,
    });
    assert.equal(noVerifier.ok, false);

    // hardware_tee MUST reject measurement mismatch.
    const wrongMeas = evaluatePrivacyTierMatch({
      requiredTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_BAD],
      workerTier: 'hardware_tee',
      teeAttestation: quote,
      verifyTeeQuote: () => true,
      nowUnix,
    });
    assert.equal(wrongMeas.ok, false);

    // hardware_tee MUST succeed when measurement matches and verifier approves.
    const ok = evaluatePrivacyTierMatch({
      requiredTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_OK],
      workerTier: 'hardware_tee',
      teeAttestation: quote,
      verifyTeeQuote: (candidate) => candidate.quoteHashHex === quote.quoteHashHex,
      nowUnix,
    });
    assert.equal(ok.ok, true);
    if (ok.ok) {
      assert.equal(ok.verifiedTeeMeasurement, MEAS_OK);
      assert.equal(ok.verifiedEnclavePubKeyHex, quote.enclavePubKeyHex);
    }
  });

  it('fails closed on unknown tiers, all-zero enclave key, non-canonical base64, empty allowlist, expired worker quotes, and nonce mismatch', () => {
    const nowUnix = Math.floor(Date.now() / 1000);
    const nonce = '1a2b3c4d'.repeat(8);
    const quote = makeQuote({ challengeNonceHex: nonce }, nowUnix);

    // Unknown requiredTier or workerTier MUST fail closed in both evaluators.
    assert.equal(
      evaluatePrivacyTierMatch({
        requiredTier: 'unknown_tier' as ForgePrivacyTier,
        workerTier: 'hardware_tee',
        nowUnix,
      }).ok,
      false,
    );
    assert.equal(
      evaluatePrivacyTierMatch({
        requiredTier: 'public_open',
        workerTier: 'unknown_tier' as ForgePrivacyTier,
        nowUnix,
      }).ok,
      false,
    );
    assert.equal(canWorkerSatisfyPrivacyTier('unknown_tier' as ForgePrivacyTier, undefined, 'hardware_tee', quote, nowUnix), false);
    assert.equal(canWorkerSatisfyPrivacyTier('public_open', undefined, 'unknown_tier' as ForgePrivacyTier, quote, nowUnix), false);

    // All-zero enclavePubKeyHex MUST be rejected.
    assert.throws(() => validateTeeAttestationQuote({ ...quote, enclavePubKeyHex: '0'.repeat(64) }, nowUnix));

    // Non-canonical base64 padding (sets unused trailing bit in last char before '=') MUST be rejected.
    const rawOneByte = Buffer.from([0x41]); // canonical base64 is 'QQ=='
    const nonCanonicalB64 = 'QR=='; // decodes to [0x41] too, non-canonical padding bits!
    assert.equal(Buffer.from(nonCanonicalB64, 'base64').equals(rawOneByte), true);
    assert.throws(() => validateTeeAttestationQuote({
      ...quote,
      quoteBase64: nonCanonicalB64,
      quoteHashHex: createHash('sha256').update(rawOneByte).digest('hex'),
    }, nowUnix));

    // Empty requiredTeeMeasurements: [] MUST fail closed (never wildcard!).
    assert.equal(
      evaluatePrivacyTierMatch({
        requiredTier: 'hardware_tee',
        requiredTeeMeasurements: [],
        workerTier: 'hardware_tee',
        teeAttestation: quote,
        verifyTeeQuote: () => true,
        nowUnix,
      }).ok,
      false,
    );
    assert.equal(canWorkerSatisfyPrivacyTier('hardware_tee', [], 'hardware_tee', quote, nowUnix), false);

    // canWorkerSatisfyPrivacyTier MUST validate quote structure and expiry.
    assert.equal(canWorkerSatisfyPrivacyTier('hardware_tee', [MEAS_OK], 'hardware_tee', quote, nowUnix), true);
    assert.equal(canWorkerSatisfyPrivacyTier('hardware_tee', [MEAS_OK], 'hardware_tee', quote, quote.expiresAtUnix), false);
    assert.equal(
      canWorkerSatisfyPrivacyTier('hardware_tee', [MEAS_OK], 'hardware_tee', { ...quote, enclavePubKeyHex: '0'.repeat(64) }, nowUnix),
      false,
    );

    // Anti-replay challengeNonceHex binding.
    const nonceOk = evaluatePrivacyTierMatch({
      requiredTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_OK],
      workerTier: 'hardware_tee',
      teeAttestation: quote,
      expectedChallengeNonceHex: nonce,
      verifyTeeQuote: () => true,
      nowUnix,
    });
    assert.equal(nonceOk.ok, true);
    if (nonceOk.ok) {
      assert.equal(nonceOk.verifiedEnclavePubKeyHex, quote.enclavePubKeyHex);
    }

    const nonceMismatch = evaluatePrivacyTierMatch({
      requiredTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_OK],
      workerTier: 'hardware_tee',
      teeAttestation: quote,
      expectedChallengeNonceHex: 'ff'.repeat(32),
      verifyTeeQuote: () => true,
      nowUnix,
    });
    assert.equal(nonceMismatch.ok, false);

    const missingNonce = evaluatePrivacyTierMatch({
      requiredTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_OK],
      workerTier: 'hardware_tee',
      teeAttestation: makeQuote({}, nowUnix),
      expectedChallengeNonceHex: nonce,
      verifyTeeQuote: () => true,
      nowUnix,
    });
    assert.equal(missingNonce.ok, false);
    assert.throws(() => validateTeeAttestationQuote({ ...quote, challengeNonceHex: 'short' }, nowUnix));
  });

  it('blocks unattested workers on coordinator and verifies teeMeasurementSha256 and cryptographic enclavePubKeyHex binding end-to-end', async () => {
    const sponsor = generateWitnessKeyPair();
    const verifierKey = generateWitnessKeyPair();
    const teeWorkerKey = generateWitnessKeyPair();
    const attackerKey = generateWitnessKeyPair();
    const nowUnix = Math.floor(Date.now() / 1000);
    const quote = makeQuote({ enclavePubKeyHex: deriveTeeEnclaveBindingHex(teeWorkerKey.publicKeyBytes) }, nowUnix);

    const manifest = signForgeManifest({
      version: 1,
      jobId: 'tee-private-calib',
      modelId: 'org/private-model',
      modelCommitSha: '3'.repeat(40),
      weightsMerkleRoot: '4'.repeat(64),
      workloadKind: 'calib_stats',
      slotCount: 1,
      slotSpec: { shardCount: 1, hiddenDim: 16, sampleCount: 8 },
      bountyPerSlotUsdc: 200_000n,
      escrowContract: ESCROW,
      escrowSponsorAddress: SPONSOR_ADDR,
      escrowSaltHex: ESCROW_SALT,
      chainId: 8453,
      maxLeaseMs: 60_000,
      verificationPolicy: {
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
      allowedBackends: ['cuda'],
      minFreeMemMib: 1024,
      requiredPrivacyTier: 'hardware_tee',
      requiredTeeMeasurements: [MEAS_OK],
      sponsorPubKeyHex: sponsor.publicKeyHex,
      createdAtUnix: nowUnix - 10,
      expiresAtUnix: nowUnix + 3600,
    }, sponsor);

    // Round-trip serialization preserves requiredPrivacyTier & requiredTeeMeasurements.
    const parsed = parseForgeManifest(serializeForgeManifest(manifest));
    assert.equal(parsed.requiredPrivacyTier, 'hardware_tee');
    assert.deepEqual(parsed.requiredTeeMeasurements, [MEAS_OK]);

    const jobHash = computeForgeManifestHash(manifest);
    const verifier = new ForgeVerifier({ manifest, manifestHash: jobHash, verifierSigner: verifierKey });
    const evaluator = createForgeSubmissionEvaluator([{ manifest, verifier }]);

    // Coordinator without verifyTeeQuote fails closed.
    const unconfiguredCoord = new ForgeCoordinator({ onEvaluateSubmission: evaluator.evaluate });
    unconfiguredCoord.registerJob(manifest);
    assert.throws(
      () => unconfiguredCoord.claimSlot({
        jobHash,
        workerAnonId: 'tee-worker-1',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'claim-1',
        privacyTier: 'hardware_tee',
        teeAttestation: quote,
      }),
      (err: unknown) => err instanceof ForgeCoordinatorError && err.code === 'PrivacyTierNotSatisfied',
    );

    // Coordinator WITH verifyTeeQuote rejects consumer zero_log_ephemeral worker, rejects quote-replaying attacker at Gate 1, and accepts bound TEE worker.
    const coordinator = new ForgeCoordinator({
      verifyTeeQuote: (candidate) => candidate.platform === 'nvidia_cc_tdx' && candidate.quoteHashHex === quote.quoteHashHex,
      onEvaluateSubmission: evaluator.evaluate,
    });
    coordinator.registerJob(manifest);

    assert.throws(
      () => coordinator.claimSlot({
        jobHash,
        workerAnonId: 'consumer-linux-root',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'claim-2',
        privacyTier: 'zero_log_ephemeral',
      }),
      (err: unknown) => err instanceof ForgeCoordinatorError && err.code === 'PrivacyTierNotSatisfied',
    );

    // P1-4A negative test: non-TEE attacker replays valid quote with a DIFFERENT P-256 witness key -> REJECTED at Gate 1 and choked!
    const quoteReplayer = new ForgeWorkerDaemon({
      backend: 'cuda',
      payoutAddress: PAYOUT,
      witnessKeyPair: attackerKey,
      client: createLocalForgeClient(coordinator),
      executor: createReferenceForgeExecutor('cuda'),
      allowSimulatedExecutor: true,
      privacyTier: 'hardware_tee',
      teeAttestation: quote,
    });
    const replayRes = await quoteReplayer.runOnce(jobHash);
    assert.equal(replayRes.status, 'submitted');
    if (replayRes.status === 'submitted') {
      assert.equal(replayRes.outcome.accepted, false);
      assert.ok(replayRes.outcome.reason?.startsWith('gate1:InvalidWitness'));
    }
    assert.equal(coordinator.isWorkerChoked(quoteReplayer.workerAnonId), true);
    assert.equal(evaluator.getAcceptedAttestations(jobHash).length, 0);

    // Legitimate TEE worker whose witnessKeyPair binds cryptographically to quote.enclavePubKeyHex succeeds!
    const teeWorker = new ForgeWorkerDaemon({
      backend: 'cuda',
      payoutAddress: PAYOUT,
      witnessKeyPair: teeWorkerKey,
      client: createLocalForgeClient(coordinator),
      executor: createReferenceForgeExecutor('cuda'),
      allowSimulatedExecutor: true,
      privacyTier: 'hardware_tee',
      teeAttestation: quote,
    });
    const res = await teeWorker.runOnce(jobHash);
    assert.equal(res.status, 'submitted');
    if (res.status === 'submitted') {
      assert.equal(res.outcome.accepted, true);
    }
    assert.equal(evaluator.getAcceptedAttestations(jobHash).length, 1);

    // hardware_tee manifest with requireWitness: false MUST fail closed upfront at manifest validation (never registering a poison-pill manifest)
    assert.throws(
      () =>
        signForgeManifest({
          ...manifest,
          jobId: 'tee-no-witness',
          verificationPolicy: {
            requireHeldoutChallenge: false,
            requireWitness: false,
            requireConfidential: false,
            minQuorumVerifiers: 1,
          },
          signatureHex: undefined,
        }, sponsor),
      (err: unknown) => err instanceof ForgeError && err.code === 'InvalidManifest',
    );

    // P1-4A: Coordinator requireTeeChallengeNonce enforces single-use fresh challenge nonces
    const nonceCoord = new ForgeCoordinator({
      verifyTeeQuote: () => true,
      requireTeeChallengeNonce: true,
      now: () => nowUnix * 1000,
    });
    const nonceManifest = signForgeManifest({ ...manifest, jobId: 'tee-nonce-job', slotCount: 2, signatureHex: undefined }, sponsor);
    const { jobHash: nonceJobHash } = nonceCoord.registerJob(nonceManifest, nowUnix);
    const teeAnon = deriveWorkerAnonId(teeWorkerKey.publicKeyBytes);
    // Missing challengeNonceHex rejected
    assert.throws(
      () => nonceCoord.claimSlot({
        jobHash: nonceJobHash, workerAnonId: teeAnon, backend: 'cuda', freeMemMib: 8192,
        claimRequestId: 'n-1', privacyTier: 'hardware_tee', teeAttestation: quote,
      }),
      (err: unknown) => err instanceof ForgeCoordinatorError && err.code === 'PrivacyTierNotSatisfied',
    );
    const freshNonce = nonceCoord.issueTeeChallengeNonce(teeAnon, nowUnix * 1000);
    const boundQuote = makeQuote({
      enclavePubKeyHex: deriveTeeEnclaveBindingHex(teeWorkerKey.publicKeyBytes),
      challengeNonceHex: freshNonce,
    }, nowUnix);
    const nonceLease = nonceCoord.claimSlot({
      jobHash: nonceJobHash, workerAnonId: teeAnon, backend: 'cuda', freeMemMib: 8192,
      claimRequestId: 'n-2', privacyTier: 'hardware_tee', teeAttestation: boundQuote,
    });
    assert.ok(nonceLease);
    // Reusing the same single-use challengeNonceHex on a new claim fails closed!
    assert.throws(
      () => nonceCoord.claimSlot({
        jobHash: nonceJobHash, workerAnonId: teeAnon, backend: 'cuda', freeMemMib: 8192,
        claimRequestId: 'n-3', privacyTier: 'hardware_tee', teeAttestation: boundQuote,
      }),
      (err: unknown) => err instanceof ForgeCoordinatorError && err.code === 'PrivacyTierNotSatisfied',
    );

    // P1-4B: requireConfidential: true with omitted requiredPrivacyTier NEVER downgrades to public_open
    const confManifest = signForgeManifest({
      ...manifest,
      jobId: 'conf-default-tier',
      requiredPrivacyTier: undefined,
      requiredTeeMeasurements: undefined,
      signatureHex: undefined,
    }, sponsor);
    assert.equal(effectiveRequiredPrivacyTier(confManifest), 'zero_log_ephemeral');
    const confCoord = new ForgeCoordinator({ now: () => nowUnix * 1000 });
    const { jobHash: confHash } = confCoord.registerJob(confManifest, nowUnix);
    assert.throws(
      () => confCoord.claimSlot({
        jobHash: confHash, workerAnonId: 'pub-worker', backend: 'cuda', freeMemMib: 8192,
        claimRequestId: 'pub-1', privacyTier: 'public_open',
      }),
      (err: unknown) => err instanceof ForgeCoordinatorError && err.code === 'PrivacyTierNotSatisfied',
    );
    assert.throws(
      () => confCoord.claimSlot({
        jobHash: confHash, workerAnonId: 'default-worker', backend: 'cuda', freeMemMib: 8192,
        claimRequestId: 'pub-2',
      }),
      (err: unknown) => err instanceof ForgeCoordinatorError && err.code === 'PrivacyTierNotSatisfied',
    );
    assert.ok(
      confCoord.claimSlot({
        jobHash: confHash, workerAnonId: 'ephem-worker', backend: 'cuda', freeMemMib: 8192,
        claimRequestId: 'ephem-1', privacyTier: 'zero_log_ephemeral',
      }),
    );
  });
});
