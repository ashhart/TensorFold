import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  MemorySpentVoucherStore,
  SpentVoucherStore,
  VoucherAlreadySpentError,
  VoucherError,
  assertDistinctScopedKeys,
  createBlindedVoucherRequest,
  gcd,
  generateVoucherIssuerKeys,
  hashVoucherToGroup,
  modInverse,
  modPow,
  signBlindedVoucher,
  unblindVoucherSignature,
  verifyVoucher,
  voucherNullifier,
} from '../src/blind-vouchers.js';

describe('RSA-FDH Blind Compute Vouchers', () => {
  const issuer = generateVoucherIssuerKeys(2048);

  it('implements exact modular arithmetic primitives (gcd, modPow, modInverse)', () => {
    assert.equal(gcd(1071n, 462n), 21n);
    assert.equal(gcd(17n, 31n), 1n);
    assert.equal(modPow(4n, 13n, 497n), 445n);
    const inv = modInverse(17n, 3120n);
    assert.equal((17n * inv) % 3120n, 1n);
    assert.throws(() => modInverse(6n, 9n), RangeError);
    assert.throws(() => modPow(2n, -1n, 7n), RangeError);
  });

  it('runs end-to-end blind -> sign -> unblind -> verify, rejects double-spend, and auto-prunes expired epochs at capacity', () => {
    const spentStore = new SpentVoucherStore({ maxEntries: 100 });
    const req = createBlindedVoucherRequest(issuer.publicKey, 'gpu-h100-1k', 42);
    const blindSig = signBlindedVoucher(issuer.privateKey, req.blinded);
    const voucher = unblindVoucherSignature(req.state, blindSig);
    req.state.zeroize();
    assert.deepEqual(req.state.token, new Uint8Array(32));
    assert.throws(() => req.state.getBlindingFactor(), VoucherError);

    const result = verifyVoucher({
      voucher, issuerPub: issuer.publicKey, spentStore, expectedTierId: 'gpu-h100-1k', currentEpoch: 42,
    });
    assert.equal(result.valid, true);
    assert.equal(result.nullifier, voucherNullifier(voucher.token));
    assert.equal(spentStore.size, 1);

    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, expectedTierId: 'gpu-h100-1k', currentEpoch: 42 }),
      (err: unknown) => err instanceof VoucherAlreadySpentError && err.nullifier === result.nullifier,
    );

    assert.equal(spentStore.pruneEpochsBefore(43), 1);
    assert.equal(spentStore.size, 0);

    // Bounded MemorySpentVoucherStore fails closed when full with active-epoch entries
    const tinyStore = new MemorySpentVoucherStore({ maxEntries: 1 });
    verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore: tinyStore, currentEpoch: 42 });
    const req2 = createBlindedVoucherRequest(issuer.publicKey, 'gpu-h100-1k', 42);
    const v2 = unblindVoucherSignature(req2.state, signBlindedVoucher(issuer.privateKey, req2.blinded));
    req2.state.zeroize();
    assert.throws(
      () => verifyVoucher({ voucher: v2, issuerPub: issuer.publicKey, spentStore: tinyStore, currentEpoch: 42 }),
      (err: unknown) => err instanceof VoucherError && err.code === 'StoreFull',
    );

    // When a newer epoch arrives at capacity, expired epoch < minEpoch is auto-pruned before throwing StoreFull
    const req3 = createBlindedVoucherRequest(issuer.publicKey, 'gpu-h100-1k', 43);
    const v3 = unblindVoucherSignature(req3.state, signBlindedVoucher(issuer.privateKey, req3.blinded));
    req3.state.zeroize();
    const ok3 = verifyVoucher({ voucher: v3, issuerPub: issuer.publicKey, spentStore: tinyStore, currentEpoch: 43 });
    assert.equal(ok3.valid, true);
    assert.equal(tinyStore.size, 1);
    assert.equal(tinyStore.has(result.nullifier), false);
    assert.equal(tinyStore.has(ok3.nullifier), true);
  });

  it('rejects oversized RSA keys (>4096 bits), undersized keys, huge/even exponents, and mismatched keyBits', () => {
    const req = createBlindedVoucherRequest(issuer.publicKey, 'tier-standard', 1);
    const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
    req.state.zeroize();

    assert.throws(
      () => generateVoucherIssuerKeys(1024),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );
    assert.throws(
      () => generateVoucherIssuerKeys(4097),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );

    // Oversized modulus (4097 bits / 8192 bits)
    const oversizedN = (1n << 4096n) + 1n;
    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: { n: oversizedN, e: 65537n, keyBits: 4097 } }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );
    assert.throws(
      () => hashVoucherToGroup((1n << 8191n) + 1n, 'tier-standard', 1, voucher.token),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );

    // Huge exponent > 65537 or even exponent or < 3
    for (const badE of [1n, 2n, 4n, 65536n, 65539n, (1n << 128n) + 1n]) {
      assert.throws(
        () => verifyVoucher({ voucher, issuerPub: { ...issuer.publicKey, e: badE } }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
      );
    }

    // Mismatched keyBits vs actual bitLength(n)
    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: { ...issuer.publicKey, keyBits: issuer.publicKey.keyBits + 1 } }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );
    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: { ...issuer.publicKey, keyBits: 4096 } }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );
  });

  it('rejects wrong epoch, wrong tier, tampered signature, and invalid inputs BEFORE mutating spentStore', () => {
    const spentStore = new SpentVoucherStore({ maxEntries: 10 });
    const req = createBlindedVoucherRequest(issuer.publicKey, 'tier-standard', 100);
    const blindSig = signBlindedVoucher(issuer.privateKey, req.blinded);
    const voucher = unblindVoucherSignature(req.state, blindSig);
    req.state.zeroize();

    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, expectedTierId: 'tier-pro', currentEpoch: 100 }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidTier',
    );
    assert.throws(
      () => verifyVoucher({ voucher: { ...voucher, tierId: 'tier-pro' }, issuerPub: issuer.publicKey, spentStore }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidSignature',
    );
    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, minEpoch: 101 }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidEpoch',
    );
    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, maxEpoch: 99 }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidEpoch',
    );
    assert.throws(
      () => verifyVoucher({ voucher: { ...voucher, epoch: 101 }, issuerPub: issuer.publicKey, spentStore }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidSignature',
    );
    assert.throws(
      () => verifyVoucher({ voucher: { ...voucher, signature: voucher.signature ^ 1n }, issuerPub: issuer.publicKey, spentStore }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidSignature',
    );

    assert.equal(spentStore.size, 0);
    const ok = verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, currentEpoch: 100 });
    assert.equal(ok.valid, true);
    assert.equal(spentStore.size, 1);

    for (const bad of [0n, 1n, issuer.publicKey.n - 1n, issuer.publicKey.n, issuer.publicKey.n + 5n, -1n]) {
      assert.throws(
        () => signBlindedVoucher(issuer.privateKey, bad),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidBlindedInput',
      );
    }
    if (issuer.privateKey.p) {
      assert.throws(
        () => signBlindedVoucher(issuer.privateKey, issuer.privateKey.p!),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidBlindedInput',
      );
    }
  });

  it('proves blinded request is unlinkable, matches native PEM and JWK CRT signing to m^d mod n, and enforces scoped key separation', () => {
    const req1 = createBlindedVoucherRequest(issuer.publicKey, 'tier-anon', 7);
    const req2 = createBlindedVoucherRequest(issuer.publicKey, 'tier-anon', 7, req1.state.token);

    assert.notEqual(req1.blinded, req2.blinded);
    const m = hashVoucherToGroup(issuer.publicKey.n, 'tier-anon', 7, req1.state.token);
    assert.notEqual(req1.blinded, m);
    assert.notEqual(req2.blinded, m);

    const privJwkCrtOnly = {
      n: issuer.privateKey.n, e: issuer.privateKey.e, d: issuer.privateKey.d,
      p: issuer.privateKey.p, q: issuer.privateKey.q, dp: issuer.privateKey.dp,
      dq: issuer.privateKey.dq, qi: issuer.privateKey.qi, keyBits: issuer.privateKey.keyBits,
    };
    const blindSig1 = signBlindedVoucher(issuer.privateKey, req1.blinded);
    const blindSig1Jwk = signBlindedVoucher(privJwkCrtOnly, req1.blinded);
    assert.equal(blindSig1, blindSig1Jwk);
    assert.equal(blindSig1, modPow(req1.blinded, issuer.privateKey.d, issuer.privateKey.n));

    const blindSig2 = signBlindedVoucher(privJwkCrtOnly, req2.blinded);
    assert.notEqual(blindSig1, blindSig2);

    const privNoCrt = {
      n: issuer.privateKey.n, e: issuer.privateKey.e, d: issuer.privateKey.d, keyBits: issuer.privateKey.keyBits,
    };
    assert.throws(
      () => signBlindedVoucher(privNoCrt, req2.blinded),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );

    const v1 = unblindVoucherSignature(req1.state, blindSig1);
    const v2 = unblindVoucherSignature(req2.state, blindSig2);
    assert.equal(v1.signature, v2.signature);
    assert.notEqual(v1.signature, blindSig1);
    assert.notEqual(v1.signature, req1.blinded);
    assert.equal(modPow(v1.signature, issuer.publicKey.e, issuer.publicKey.n), m);

    req1.state.zeroize();
    req2.state.zeroize();

    const issuer2 = generateVoucherIssuerKeys(2048);
    assert.doesNotThrow(() =>
      assertDistinctScopedKeys([
        { tierId: 'tier-basic', epoch: 1, publicKey: issuer.publicKey },
        { tierId: 'tier-pro', epoch: 1, publicKey: issuer2.publicKey },
      ]),
    );
    assert.throws(
      () => assertDistinctScopedKeys([
        { tierId: 'tier-basic', epoch: 1, publicKey: issuer.publicKey },
        { tierId: 'tier-pro', epoch: 1, publicKey: issuer.publicKey },
      ]),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );
    assert.throws(
      () => assertDistinctScopedKeys([
        { tierId: 'tier-basic', epoch: 1, publicKey: issuer.publicKey },
        { tierId: 'tier-basic', epoch: 2, publicKey: issuer.publicKey },
      ]),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidKey',
    );
  });

  it('rejects NaN, non-integer, negative, and inverted epoch bounds in verifyVoucher without mutating spentStore', () => {
    const spentStore = new SpentVoucherStore({ maxEntries: 10 });
    const req = createBlindedVoucherRequest(issuer.publicKey, 'tier-standard', 100);
    const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
    req.state.zeroize();

    for (const badEpoch of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -1, 100.5]) {
      assert.throws(
        () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, minEpoch: badEpoch }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidEpoch',
        `expected minEpoch=${String(badEpoch)} (no spentStore) to fail`,
      );
      assert.throws(
        () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, minEpoch: badEpoch }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidEpoch',
        `expected minEpoch=${String(badEpoch)} to fail`,
      );
      assert.throws(
        () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, maxEpoch: badEpoch }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidEpoch',
        `expected maxEpoch=${String(badEpoch)} to fail`,
      );
      assert.throws(
        () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, currentEpoch: badEpoch }),
        (err: unknown) => err instanceof VoucherError && err.code === 'InvalidEpoch',
        `expected currentEpoch=${String(badEpoch)} to fail`,
      );
    }

    assert.throws(
      () => verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, minEpoch: 105, maxEpoch: 95 }),
      (err: unknown) => err instanceof VoucherError && err.code === 'InvalidConfig',
    );
    assert.equal(spentStore.size, 0);

    const ok = verifyVoucher({ voucher, issuerPub: issuer.publicKey, spentStore, minEpoch: 95, maxEpoch: 105 });
    assert.equal(ok.valid, true);
    assert.equal(spentStore.size, 1);
  });
});
