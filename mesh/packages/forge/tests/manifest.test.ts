import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  FORGE_MANIFEST_WIRE_OVERHEAD_BYTES,
  FORGE_MAX_CHECKPOINT_PARAMS,
  FORGE_MAX_FRAME_BYTES,
  FORGE_MAX_HEADER_BYTES,
  FORGE_MAX_VERIFIERS,
  ForgeCoordinator,
  ForgeError,
  TF_GRAD_MAX_PARAMS,
  canonicalJson,
  cancelBodyQuietly,
  computeEscrowJobId,
  computeForgeManifestHash,
  deriveManifestEscrowJobId,
  effectiveRequiredPrivacyTier,
  formatForgeMagnet,
  parseForgeMagnet,
  parseForgeManifest,
  parseJsonStrict,
  secureZero,
  serializeForgeManifest,
  signForgeManifest,
  validateForgeManifest,
  verifyForgeManifest,
  verifyManifestMatchesMagnet,
  type ForgeJobManifest,
} from '../src/index.js';

const COMMIT_SHA = 'a'.repeat(40);
const MERKLE_ROOT = 'b'.repeat(64);
const ESCROW = '0x1111111111111111111111111111111111111111';
const SPONSOR_ADDR = '0x3333333333333333333333333333333333333333';
const ESCROW_SALT = `0x${'07'.repeat(32)}`;

function makeBaseManifest(
  sponsorPubKeyHex: string,
  overrides: Partial<ForgeJobManifest> = {},
): ForgeJobManifest {
  return {
    version: 1,
    jobId: 'forge-job-001',
    modelId: 'Qwen/Qwen3-30B-A3B',
    modelCommitSha: COMMIT_SHA,
    weightsMerkleRoot: MERKLE_ROOT,
    workloadKind: 'quant_slice',
    slotCount: 16,
    slotSpec: {
      kind: 'quant_slice',
      layerStart: 0,
      layerEnd: 31,
      expertsPerLayer: 8,
      targetBitWidths: [2, 3, 4],
    },
    bountyPerSlotUsdc: 2_500_000n,
    escrowContract: ESCROW,
    chainId: 8453,
    maxLeaseMs: 600_000,
    verificationPolicy: {
      maxProxyErr: 0.02,
      maxPlainErr: 0.05,
      maxHeldoutErr: 0.04,
      requireHeldoutChallenge: true,
      requireWitness: true,
      requireConfidential: true,
      minQuorumVerifiers: 2,
    },
    allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
    minFreeMemMib: 16_384,
    sponsorPubKeyHex,
    createdAtUnix: 1_700_000_000,
    expiresAtUnix: 1_700_086_400,
    ...overrides,
  };
}

describe('types utilities (canonicalJson, secureZero, cancelBodyQuietly, parseJsonStrict)', () => {
  it('canonicalJson sorts keys deterministically and tags bigints explicitly', () => {
    const a = canonicalJson({ z: 100n, a: '100', nested: { b: true, a: -0 } });
    const b = canonicalJson({ nested: { a: 0, b: true }, a: '100', z: 100n });
    assert.equal(a, b);
    assert.equal(a, '{"a":"100","nested":{"a":0,"b":true},"z":{"$bigint":"100"}}');
    assert.notEqual(canonicalJson(100n), canonicalJson('100'));
  });

  it('canonicalJson fails closed on non-finite numbers, unsupported types, cycles, and prototype pollution', () => {
    assert.throws(() => canonicalJson(Number.NaN), (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber');
    assert.throws(() => canonicalJson(Infinity), (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber');
    assert.throws(() => canonicalJson(undefined), (e: unknown) => e instanceof ForgeError && e.code === 'UnsupportedType');
    assert.throws(() => canonicalJson([undefined]), (e: unknown) => e instanceof ForgeError && e.code === 'UnsupportedType');
    assert.throws(() => canonicalJson(new Date()), (e: unknown) => e instanceof ForgeError && e.code === 'UnsupportedType');
    assert.throws(() => canonicalJson({ $bigint: '1' }), (e: unknown) => e instanceof ForgeError && e.code === 'UnsupportedType');

    const polluted = Object.create(null) as Record<string, unknown>;
    polluted.__proto__ = { admin: true };
    assert.throws(() => canonicalJson(polluted), (e: unknown) => e instanceof ForgeError && e.code === 'PrototypePollution');

    const cyc: Record<string, unknown> = {};
    cyc.self = cyc;
    assert.throws(() => canonicalJson(cyc), (e: unknown) => e instanceof ForgeError && e.code === 'CircularReference');
  });

  it('parseJsonStrict rejects prototype-pollution keys and returns null-prototype objects', () => {
    const parsed = parseJsonStrict('{"a":1,"nested":{"b":2}}') as Record<string, unknown>;
    assert.equal(Object.getPrototypeOf(parsed), null);
    assert.equal(Object.getPrototypeOf(parsed.nested), null);
    assert.throws(() => parseJsonStrict('{"__proto__":{"p":1}}'), (e: unknown) => e instanceof ForgeError && e.code === 'PrototypePollution');
    assert.throws(() => parseJsonStrict('{"constructor":{"prototype":{"p":1}}}'), (e: unknown) => e instanceof ForgeError && e.code === 'PrototypePollution');
  });

  it('secureZero zeroes only the exact ArrayBufferView slice in place', () => {
    const backing = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const slice = backing.subarray(2, 6);
    secureZero(slice);
    assert.deepEqual(Array.from(backing), [1, 2, 0, 0, 0, 0, 7, 8]);
  });

  it('cancelBodyQuietly never throws and never awaits non-settling or rejecting cancel promises', async () => {
    let calls = 0;
    cancelBodyQuietly(null);
    cancelBodyQuietly(undefined);
    cancelBodyQuietly({ cancel: () => { calls++; return new Promise(() => {}); } });
    cancelBodyQuietly({ cancel: () => { calls++; return Promise.reject(new Error('cancel failed')); } });
    cancelBodyQuietly({ cancel: () => { calls++; throw new Error('sync throw'); } });
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(calls, 3);
  });
});

describe('ForgeJobManifest validation, signing, serialization, and magnets', () => {
  it('validates, hashes, signs, verifies, and round-trips all 4 workload kinds', () => {
    const kp = generateWitnessKeyPair();
    const cases: ForgeJobManifest[] = [
      makeBaseManifest(kp.publicKeyHex),
      makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'calib_stats',
        slotSpec: { shardCount: 8, hiddenDim: 1024, sampleCount: 512 },
      }),
      makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'disagg_train',
        slotSpec: {
          totalParams: 65_536,
          innerSteps: 50,
          targetQuorum: 8,
          overcommitExtra: 2,
          outerLr: 0.7,
          outerMomentum: 0.9,
          maxRounds: 20,
          byzantineMode: 'trimmed_mean',
          maxByzantineFraction: 0.2,
        },
        verificationPolicy: {
          minGradL2Norm: 0.001,
          maxGradL2Norm: 100,
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
      }),
      makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'synthetic_batch',
        slotSpec: {
          batchCount: 10,
          promptsPerBatch: 32,
          maxTokensPerPrompt: 1024,
          seedPrefixHex: '0123456789abcdef',
        },
      }),
    ];

    for (const m of cases) {
      validateForgeManifest(m);
      const unsignedHash = computeForgeManifestHash(m);
      const signed = signForgeManifest(m, kp);
      assert.equal(computeForgeManifestHash(signed), unsignedHash);

      const verified = verifyForgeManifest(signed, m.createdAtUnix + 10);
      assert.equal(verified.ok, true);
      if (verified.ok) assert.equal(verified.manifestHash, unsignedHash);

      const wire = serializeForgeManifest(signed);
      const parsed = parseForgeManifest(wire);
      assert.equal(parsed.bountyPerSlotUsdc, m.bountyPerSlotUsdc);
      assert.equal(computeForgeManifestHash(parsed), unsignedHash);
      const reVerified = verifyForgeManifest(parsed, m.createdAtUnix + 10);
      assert.deepEqual(reVerified, { ok: true, manifestHash: unsignedHash });

      const magnet = formatForgeMagnet(signed);
      const link = parseForgeMagnet(magnet);
      assert.deepEqual(link, {
        manifestHash: unsignedHash,
        workloadKind: m.workloadKind,
        slotCount: m.slotCount,
      });
      assert.equal(verifyManifestMatchesMagnet(signed, magnet), true);
    }
  });

  it('verifies schema, expiry, and P-256 signature strictly before returning hash', () => {
    const kp = generateWitnessKeyPair();
    const otherKp = generateWitnessKeyPair();
    const base = makeBaseManifest(kp.publicKeyHex);
    const signed = signForgeManifest(base, kp);

    assert.throws(() => signForgeManifest(base, otherKp), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature');

    const unsignedRes = verifyForgeManifest(base, base.createdAtUnix + 1);
    assert.equal(unsignedRes.ok, false);
    if (!unsignedRes.ok) assert.equal(unsignedRes.code, 'InvalidSignature');

    const expiredRes = verifyForgeManifest(signed, signed.expiresAtUnix);
    assert.equal(expiredRes.ok, false);
    if (!expiredRes.ok) assert.equal(expiredRes.code, 'ExpiredManifest');

    const tampered = { ...signed, bountyPerSlotUsdc: signed.bountyPerSlotUsdc + 1n };
    const tamperedRes = verifyForgeManifest(tampered, signed.createdAtUnix + 1);
    assert.equal(tamperedRes.ok, false);
    if (!tamperedRes.ok) assert.equal(tamperedRes.code, 'InvalidSignature');

    const wrongKey = { ...signed, sponsorPubKeyHex: otherKp.publicKeyHex };
    const wrongKeyRes = verifyForgeManifest(wrongKey, signed.createdAtUnix + 1);
    assert.equal(wrongKeyRes.ok, false);
    if (!wrongKeyRes.ok) assert.equal(wrongKeyRes.code, 'InvalidSignature');
  });

  it('rejects malformed USDC amounts, schema violations, and unsafe magnet URIs', () => {
    const kp = generateWitnessKeyPair();
    const signed = signForgeManifest(makeBaseManifest(kp.publicKeyHex), kp);
    const wireObj = JSON.parse(serializeForgeManifest(signed)) as Record<string, unknown>;

    for (const badBounty of ['0', '1.5', '-100', '01', '1e6', '', 1000, Number.NaN]) {
      assert.throws(
        () => parseForgeManifest({ ...wireObj, bountyPerSlotUsdc: badBounty }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidUsdcAmount',
      );
    }
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, { bountyPerSlotUsdc: 0n })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidUsdcAmount',
    );

    // P1-4B: requireConfidential=true conflicts with public_open and defaults effective tier to zero_log_ephemeral
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, { requiredPrivacyTier: 'public_open' })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
    assert.equal(effectiveRequiredPrivacyTier(makeBaseManifest(kp.publicKeyHex)), 'zero_log_ephemeral');
    assert.equal(
      effectiveRequiredPrivacyTier(makeBaseManifest(kp.publicKeyHex, {
        verificationPolicy: {
          requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1,
        },
      })),
      'public_open',
    );

    assert.throws(
      () => parseForgeManifest('{"__proto__":{"polluted":true}}'),
      (e: unknown) => e instanceof ForgeError && e.code === 'PrototypePollution',
    );
    assert.throws(
      () => parseForgeManifest(' '.repeat(FORGE_MAX_HEADER_BYTES + 1)),
      (e: unknown) => e instanceof ForgeError && e.code === 'HeaderTooLarge',
    );
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, { escrowContract: `0x${'0'.repeat(40)}` })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'disagg_train',
        slotSpec: {
          totalParams: 100, innerSteps: 1, targetQuorum: 2, overcommitExtra: 0,
          outerLr: 0.1, outerMomentum: 0.5, maxRounds: 5, byzantineMode: 'krum_median', maxByzantineFraction: 0.5,
        },
      })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    const validMagnet = formatForgeMagnet(signed);
    const hash = computeForgeManifestHash(signed);
    for (const badUri of [
      `${validMagnet}&extra=1`,
      `antseed://forge/${hash}?kind=quant_slice&slots=16&slots=16`,
      `antseed://forge/${hash}?kind=quant_slice`,
      `antseed://forge/${hash}?kind=quant_slice&slots=0`,
      `antseed://forge/${hash}?kind=quant_slice&slots=16#frag`,
      `antseed://forge/${hash}/../escape?kind=quant_slice&slots=16`,
      `antseed://user:pass@forge/${hash}?kind=quant_slice&slots=16`,
      `antseed://forge/${hash.toUpperCase()}?kind=quant_slice&slots=16`,
      `antseed://forge/${hash}?kind=quant_slice%20&slots=16`,
    ]) {
      assert.throws(() => parseForgeMagnet(badUri), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidMagnetUri');
    }

    const wrongSlotsMagnet = `antseed://forge/${hash}?kind=quant_slice&slots=15`;
    assert.equal(verifyManifestMatchesMagnet(signed, wrongSlotsMagnet), false);

    // Reject non-plain class instance and prototype pollution in slotSpec before reading kind
    class EvilSpec {
      get kind(): string { throw new Error('getter must not run before plain-object check'); }
    }
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, { slotSpec: new EvilSpec() as unknown as ForgeJobManifest['slotSpec'] })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
  });

  it('enforces wire-format feasibility bounds for calib_stats, disagg_train, and synthetic_batch on both sides of the boundary', () => {
    const kp = generateWitnessKeyPair();
    assert.equal(FORGE_MANIFEST_WIRE_OVERHEAD_BYTES, 4096);
    assert.equal(FORGE_MAX_FRAME_BYTES, 16_777_216);

    // calib_stats: hiddenDim = 2047 fits inside 16 MiB including overhead; 2048 and 4096 fail with FrameTooLarge
    const calibMaxOk = signForgeManifest(
      makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'calib_stats',
        slotSpec: { shardCount: 4, hiddenDim: 2047, sampleCount: 64 },
      }),
      kp,
    );
    assert.equal(verifyForgeManifest(calibMaxOk, calibMaxOk.createdAtUnix + 1).ok, true);
    assert.equal(parseForgeManifest(serializeForgeManifest(calibMaxOk)).workloadKind, 'calib_stats');

    for (const oversizeDim of [2048, 4096]) {
      const oversizeCalib = makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'calib_stats',
        slotSpec: { shardCount: 4, hiddenDim: oversizeDim, sampleCount: 64 },
      });
      assert.throws(
        () => validateForgeManifest(oversizeCalib),
        (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
      );
      assert.throws(
        () => signForgeManifest(oversizeCalib, kp),
        (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
      );
      const wireObj = JSON.parse(serializeForgeManifest(calibMaxOk)) as Record<string, unknown>;
      wireObj.slotSpec = { shardCount: 4, hiddenDim: oversizeDim, sampleCount: 64 };
      assert.throws(
        () => parseForgeManifest(wireObj),
        (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
      );
      const verRes = verifyForgeManifest(oversizeCalib, oversizeCalib.createdAtUnix + 1);
      assert.equal(verRes.ok, false);
      if (!verRes.ok) assert.equal(verRes.code, 'FrameTooLarge');
      const coord = new ForgeCoordinator();
      assert.throws(
        () => coord.registerJob(oversizeCalib, oversizeCalib.createdAtUnix + 1),
        (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
      );
    }

    // disagg_train: totalParams = 4_194_261 (FORGE_MAX_CHECKPOINT_PARAMS) passes; +1 and TF_GRAD_MAX_PARAMS fail
    assert.equal(FORGE_MAX_CHECKPOINT_PARAMS, 4_194_261);
    assert.ok(FORGE_MAX_CHECKPOINT_PARAMS < TF_GRAD_MAX_PARAMS);
    const baseDisaggSpec = {
      totalParams: FORGE_MAX_CHECKPOINT_PARAMS,
      innerSteps: 4,
      targetQuorum: 2,
      overcommitExtra: 0,
      outerLr: 0.5,
      outerMomentum: 0.5,
      maxRounds: 2,
      byzantineMode: 'trimmed_mean' as const,
      maxByzantineFraction: 0.25,
    };
    const disaggMaxOk = signForgeManifest(
      makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'disagg_train',
        slotSpec: baseDisaggSpec,
      }),
      kp,
    );
    assert.equal(verifyForgeManifest(disaggMaxOk, disaggMaxOk.createdAtUnix + 1).ok, true);
    assert.equal(parseForgeManifest(serializeForgeManifest(disaggMaxOk)).workloadKind, 'disagg_train');

    for (const oversizeParams of [FORGE_MAX_CHECKPOINT_PARAMS + 1, TF_GRAD_MAX_PARAMS]) {
      const oversizeDisagg = makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'disagg_train',
        slotSpec: { ...baseDisaggSpec, totalParams: oversizeParams },
      });
      assert.throws(
        () => validateForgeManifest(oversizeDisagg),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
      );
      assert.throws(
        () => signForgeManifest(oversizeDisagg, kp),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
      );
      const verRes = verifyForgeManifest(oversizeDisagg, oversizeDisagg.createdAtUnix + 1);
      assert.equal(verRes.ok, false);
      if (!verRes.ok) assert.equal(verRes.code, 'InvalidManifest');
      const coord = new ForgeCoordinator();
      assert.throws(
        () => coord.registerJob(oversizeDisagg, oversizeDisagg.createdAtUnix + 1),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
      );
    }

    // synthetic_batch: exact boundary 4 * 1_048_318 * 4 + 32 + 4096 === 16_777_216 passes; +1 token fails with FrameTooLarge
    const synthExactOk = signForgeManifest(
      makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'synthetic_batch',
        slotSpec: {
          batchCount: 2,
          promptsPerBatch: 4,
          maxTokensPerPrompt: 1_048_318,
          seedPrefixHex: 'deadbeef01020304',
        },
      }),
      kp,
    );
    assert.equal(verifyForgeManifest(synthExactOk, synthExactOk.createdAtUnix + 1).ok, true);

    for (const [promptsPerBatch, maxTokensPerPrompt] of [[4, 1_048_319], [64, 65_536]] as const) {
      const badSynth = makeBaseManifest(kp.publicKeyHex, {
        workloadKind: 'synthetic_batch',
        slotSpec: {
          batchCount: 2,
          promptsPerBatch,
          maxTokensPerPrompt,
          seedPrefixHex: 'deadbeef01020304',
        },
      });
      assert.throws(
        () => validateForgeManifest(badSynth),
        (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
      );
      assert.throws(
        () => signForgeManifest(badSynth, kp),
        (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
      );
    }
  });

  it('validates escrowSponsorAddress + escrowSaltHex pair and derives exact ForgeEscrow jobId', () => {
    const kp = generateWitnessKeyPair();
    const mixedSponsor = '0xAbCdEf0123456789AbCdEf0123456789AbCdEf01';

    // Omitting both returns undefined from deriveManifestEscrowJobId
    const withoutEscrow = makeBaseManifest(kp.publicKeyHex);
    assert.equal(deriveManifestEscrowJobId(withoutEscrow), undefined);

    // Providing only one fails closed with InvalidManifest
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, { escrowSponsorAddress: SPONSOR_ADDR })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, { escrowSaltHex: ESCROW_SALT })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    // Invalid sponsor address or non-lowercase / malformed salt fails closed
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, {
        escrowSponsorAddress: `0x${'0'.repeat(40)}`,
        escrowSaltHex: ESCROW_SALT,
      })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, {
        escrowSponsorAddress: SPONSOR_ADDR,
        escrowSaltHex: `0x${'AB'.repeat(32)}`,
      })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
    assert.throws(
      () => validateForgeManifest(makeBaseManifest(kp.publicKeyHex, {
        escrowSponsorAddress: SPONSOR_ADDR,
        escrowSaltHex: '07'.repeat(32),
      })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );

    // Both present: normalizes sponsor lowercase, round-trips through JSON, and matches computeEscrowJobId
    const signed = signForgeManifest(
      makeBaseManifest(kp.publicKeyHex, {
        escrowSponsorAddress: mixedSponsor,
        escrowSaltHex: ESCROW_SALT,
      }),
      kp,
    );
    assert.equal(signed.escrowSponsorAddress, mixedSponsor.toLowerCase());
    assert.equal(signed.escrowSaltHex, ESCROW_SALT);
    const hash = computeForgeManifestHash(signed);
    const parsed = parseForgeManifest(serializeForgeManifest(signed));
    assert.equal(parsed.escrowSponsorAddress, mixedSponsor.toLowerCase());
    assert.equal(parsed.escrowSaltHex, ESCROW_SALT);
    assert.equal(verifyForgeManifest(parsed, parsed.createdAtUnix + 1).ok, true);

    const derived = deriveManifestEscrowJobId(parsed, hash);
    assert.equal(derived, computeEscrowJobId(mixedSponsor, `0x${hash}`, ESCROW_SALT));
    assert.equal(deriveManifestEscrowJobId(parsed), derived);
    assert.throws(
      () => deriveManifestEscrowJobId(parsed, '0'.repeat(64)),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
    );
  });

  it('enforces FORGE_MAX_VERIFIERS = 32 parity with ForgeEscrow.MAX_VERIFIERS for minQuorumVerifiers', () => {
    const kp = generateWitnessKeyPair();
    assert.equal(FORGE_MAX_VERIFIERS, 32);

    const basePolicy = makeBaseManifest(kp.publicKeyHex).verificationPolicy;
    const maxOk = signForgeManifest(
      makeBaseManifest(kp.publicKeyHex, {
        verificationPolicy: { ...basePolicy, minQuorumVerifiers: FORGE_MAX_VERIFIERS },
      }),
      kp,
    );
    validateForgeManifest(maxOk);
    assert.equal(verifyForgeManifest(maxOk, maxOk.createdAtUnix + 1).ok, true);
    assert.equal(
      parseForgeManifest(serializeForgeManifest(maxOk)).verificationPolicy.minQuorumVerifiers,
      FORGE_MAX_VERIFIERS,
    );

    for (const invalidQuorum of [0, FORGE_MAX_VERIFIERS + 1, 64, 1024]) {
      const bad = makeBaseManifest(kp.publicKeyHex, {
        verificationPolicy: { ...basePolicy, minQuorumVerifiers: invalidQuorum },
      });
      assert.throws(
        () => validateForgeManifest(bad),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
      );
      assert.throws(
        () => signForgeManifest(bad, kp),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
      );
      const verRes = verifyForgeManifest(bad, bad.createdAtUnix + 1);
      assert.equal(verRes.ok, false);
      if (!verRes.ok) assert.equal(verRes.code, 'InvalidManifest');
      const wireObj = JSON.parse(serializeForgeManifest(maxOk)) as Record<string, unknown>;
      wireObj.verificationPolicy = { ...basePolicy, minQuorumVerifiers: invalidQuorum };
      assert.throws(
        () => parseForgeManifest(wireObj),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest',
      );
    }
  });

  it('rejects requireConfidential or hardware_tee manifests when verificationPolicy.requireWitness is false', () => {
    const kp = generateWitnessKeyPair();
    const expectedMsg = 'requireConfidential and hardware_tee require verificationPolicy.requireWitness: true';
    const validSigned = signForgeManifest(makeBaseManifest(kp.publicKeyHex), kp);

    const badCases: readonly ForgeJobManifest[] = [
      makeBaseManifest(kp.publicKeyHex, {
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: false,
          requireConfidential: true,
          minQuorumVerifiers: 1,
        },
      }),
      makeBaseManifest(kp.publicKeyHex, {
        requiredPrivacyTier: 'hardware_tee',
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: false,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
      }),
      makeBaseManifest(kp.publicKeyHex, {
        requiredPrivacyTier: 'hardware_tee',
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: false,
          requireConfidential: true,
          minQuorumVerifiers: 1,
        },
      }),
    ];

    for (const bad of badCases) {
      assert.throws(
        () => validateForgeManifest(bad),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest' && e.message === expectedMsg,
      );
      assert.throws(
        () => signForgeManifest(bad, kp),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest' && e.message === expectedMsg,
      );
      const verRes = verifyForgeManifest(bad, bad.createdAtUnix + 1);
      assert.equal(verRes.ok, false);
      if (!verRes.ok) {
        assert.equal(verRes.code, 'InvalidManifest');
        assert.equal(verRes.reason, expectedMsg);
      }
      const wireObj = JSON.parse(serializeForgeManifest(validSigned)) as Record<string, unknown>;
      wireObj.verificationPolicy = bad.verificationPolicy;
      if (bad.requiredPrivacyTier !== undefined) {
        wireObj.requiredPrivacyTier = bad.requiredPrivacyTier;
      }
      assert.throws(
        () => parseForgeManifest(wireObj),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidManifest' && e.message === expectedMsg,
      );
    }

    // public_open + requireConfidential: false + requireWitness: false remains valid
    const publicNoWitness = signForgeManifest(
      makeBaseManifest(kp.publicKeyHex, {
        requiredPrivacyTier: 'public_open',
        verificationPolicy: {
          requireHeldoutChallenge: false,
          requireWitness: false,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
      }),
      kp,
    );
    assert.equal(verifyForgeManifest(publicNoWitness, publicNoWitness.createdAtUnix + 1).ok, true);
  });
});
