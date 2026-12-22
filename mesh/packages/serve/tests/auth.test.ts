import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  createBlindedVoucherRequest,
  generateVoucherIssuerKeys,
  signBlindedVoucher,
  solveChallenge,
  unblindVoucherSignature,
} from '@tensorfold/privacy';
import {
  PRIVACY_BOUNDARY_STATEMENT,
  ServeAuthenticator,
  ServeConfigError,
  encodePowHeader,
  encodeVoucherHeader,
  evaluateOperatorPreflight,
  formatOperatorPreflightNotice,
  parseServeConfig,
} from '../src/index.js';

const BASE_BACKEND = {
  id: 'cuda-1',
  kind: 'http' as const,
  baseUrl: 'http://127.0.0.1:9001',
  allowPrivateAddresses: true,
  models: ['llama-70b'],
};

describe('config validation & fail-closed public bind', () => {
  it('fails closed on non-loopback bind without auth', () => {
    assert.throws(
      () => parseServeConfig({ host: '0.0.0.0', port: 8080, auth: {}, backends: [BASE_BACKEND] }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'AuthRequiredForPublicBind',
    );
    assert.throws(
      () => parseServeConfig({ host: '192.168.1.25', port: 8080, auth: { bearerKeys: [] }, backends: [BASE_BACKEND] }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'AuthRequiredForPublicBind',
    );
    assert.throws(
      () => parseServeConfig({ host: '0.0.0.0', port: 8080, unixSocketPath: '/tmp/a.sock', auth: {}, backends: [BASE_BACKEND] }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'AuthRequiredForPublicBind',
    );
  });

  it('permits loopback, unix-socket-only, or explicitly authenticated public binds', () => {
    const lo4 = parseServeConfig({ host: '127.0.0.1', port: 8080, auth: {}, backends: [BASE_BACKEND] });
    assert.equal(lo4.host, '127.0.0.1');
    const lo6 = parseServeConfig({ host: '::1', port: 8080, auth: {}, backends: [BASE_BACKEND] });
    assert.equal(lo6.host, '::1');
    const unixOnly = parseServeConfig({ unixSocketPath: '/tmp/tf-test.sock', auth: {}, backends: [BASE_BACKEND] });
    assert.equal(unixOnly.host, '');
    assert.equal(unixOnly.unixSocketPath, '/tmp/tf-test.sock');
    const pubWithAuth = parseServeConfig({
      host: '0.0.0.0',
      port: 8080,
      auth: { bearerKeys: ['tf-secret-key-01'] },
      backends: [BASE_BACKEND],
    });
    assert.equal(pubWithAuth.host, '0.0.0.0');
  });

  it('rejects prototype pollution, malformed URLs, invalid ports, and bad compute windows', () => {
    assert.throws(
      () => parseServeConfig('{"host":"127.0.0.1","__proto__":{"pwned":true},"backends":[]}'),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'PrototypePollution',
    );
    assert.throws(
      () => parseServeConfig({ host: '127.0.0.1', port: 70000, backends: [BASE_BACKEND] }),
      (err: unknown) => err instanceof ServeConfigError && err.field === 'port',
    );
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        backends: [{ ...BASE_BACKEND, baseUrl: 'http://user:pass@127.0.0.1:9001' }],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidBackend',
    );
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        computeWindows: [{ days: [1], start: '25:00', end: '17:00', mode: 'full', timezone: 'utc' }],
        backends: [BASE_BACKEND],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidComputeWindow',
    );
  });

  it('generates defense-in-depth operator preflight report & notice', () => {
    const cfg = parseServeConfig({
      host: '0.0.0.0',
      port: 8080,
      auth: { bearerKeys: ['key-alpha'] },
      backends: [BASE_BACKEND],
    });
    const report = evaluateOperatorPreflight(cfg);
    assert.equal(report.publicBind, true);
    assert.deepEqual(report.authModes, ['bearer']);
    assert.equal(report.privacyBoundary, PRIVACY_BOUNDARY_STATEMENT);
    assert.equal(report.checks.length, 6);
    const notice = formatOperatorPreflightNotice(report);
    assert.match(notice, /WireGuard/i);
    assert.match(notice, /VLAN/i);
    assert.match(notice, /Zero Personal Data/i);
    assert.match(notice, /0600/);
    assert.match(notice, /Confidential Computing TEEs/);
    assert.ok(!notice.includes('key-alpha'));
  });
});

describe('ServeAuthenticator zero-IP authentication modes', () => {
  it('verifies bearer tokens with timing-safe SHA-256 comparison', () => {
    const auth = new ServeAuthenticator({ bearerKeys: ['tf-key-one', 'tf-key-two'] });
    assert.deepEqual(auth.authenticate({ authorization: 'Bearer tf-key-one' }), { ok: true, method: 'bearer' });
    assert.deepEqual(auth.authenticate({ authorization: 'Bearer tf-key-two' }), { ok: true, method: 'bearer' });
    const bad = auth.authenticate({ authorization: 'Bearer tf-key-wrong' });
    assert.ok(!bad.ok);
    assert.equal(bad.statusCode, 401);
    const missing = auth.authenticate({});
    assert.ok(!missing.ok);
    assert.equal(missing.code, 'authentication_required');
  });

  it('issues, solves, accepts, and rejects replay of Hashcash PoW challenges', () => {
    let nowMs = 1_700_000_000_000;
    const auth = new ServeAuthenticator(
      { hashcash: { secret: 'super-secret-hmac-key-for-pow-32bytes', difficultyBits: 8, ttlMs: 30_000 } },
      { now: () => nowMs },
    );
    const challenge = auth.issuePowChallenge();
    if (!challenge) assert.fail('Expected Hashcash challenge');
    const solved = solveChallenge(challenge, 200_000);

    const forged = auth.authenticate({ 'x-tensorfold-pow': encodePowHeader(challenge, solved.counter + 999999) });
    assert.ok(!forged.ok);
    assert.equal(forged.code, 'invalid_pow');

    const accepted = auth.authenticate({ 'x-tensorfold-pow': encodePowHeader(challenge, solved.counter) });
    assert.deepEqual(accepted, { ok: true, method: 'hashcash' });

    const replay = auth.authenticate({ 'x-tensorfold-pow': encodePowHeader(challenge, solved.counter) });
    assert.ok(!replay.ok);
    assert.equal(replay.code, 'pow_replay_detected');

    const challenge2 = auth.issuePowChallenge();
    if (!challenge2) assert.fail('Expected second Hashcash challenge');
    const solved2 = solveChallenge(challenge2, 200_000);
    nowMs += 31_000;
    const expired = auth.authenticate({ 'x-tensorfold-pow': encodePowHeader(challenge2, solved2.counter) });
    assert.ok(!expired.ok);
    assert.equal(expired.code, 'invalid_pow');
  });

  it('verifies RSA blind vouchers, enforces tier/epoch, and blocks double-spend without polluting store on forgery', () => {
    const issuer = generateVoucherIssuerKeys(2048);
    const auth = new ServeAuthenticator({
      blindVouchers: {
        issuerPublicKey: issuer.publicKey,
        acceptedTiers: ['pro'],
        acceptedEpochs: [7],
      },
    });

    const req = createBlindedVoucherRequest(issuer.publicKey, 'pro', 7);
    const blindSig = signBlindedVoucher(issuer.privateKey, req.blinded);
    const voucher = unblindVoucherSignature(req.state, blindSig);
    req.state.zeroize();

    const forgedVoucher = { ...voucher, signature: voucher.signature + 1n };
    const forgedRes = auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(forgedVoucher) });
    assert.ok(!forgedRes.ok);
    assert.equal(forgedRes.code, 'invalid_voucher');
    assert.equal(auth.spentVoucherCount, 0);

    const wrongTierReq = createBlindedVoucherRequest(issuer.publicKey, 'free', 7);
    const wrongTierVoucher = unblindVoucherSignature(
      wrongTierReq.state,
      signBlindedVoucher(issuer.privateKey, wrongTierReq.blinded),
    );
    const tierRes = auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(wrongTierVoucher) });
    assert.ok(!tierRes.ok);
    assert.equal(tierRes.statusCode, 401);
    assert.equal(tierRes.code, 'voucher_scope_rejected');
    assert.equal(auth.spentVoucherCount, 0);

    const okRes = auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(voucher) });
    assert.deepEqual(okRes, { ok: true, method: 'blind_voucher', tierId: 'pro', epoch: 7 });
    assert.equal(auth.spentVoucherCount, 1);

    const dupRes = auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(voucher) });
    assert.ok(!dupRes.ok);
    assert.equal(dupRes.statusCode, 401);
    assert.equal(dupRes.code, 'voucher_already_spent');
  });

  it('enforces 1 distinct RSA keypair per (tierId, epoch) scope and blocks cross-tier forgery', () => {
    const keyFree = generateVoucherIssuerKeys(2048);
    const keyPro = generateVoucherIssuerKeys(2048);

    // Reject single issuerPublicKey paired with >1 tier
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        auth: {
          blindVouchers: {
            issuerPublicKey: keyFree.publicKey,
            acceptedTiers: ['free', 'pro'],
            acceptedEpochs: [1],
          },
        },
        backends: [BASE_BACKEND],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
    );

    // Reject single issuerPublicKey paired with >1 epoch
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        auth: {
          blindVouchers: {
            issuerPublicKey: keyFree.publicKey,
            acceptedTiers: ['free'],
            acceptedEpochs: [1, 2],
          },
        },
        backends: [BASE_BACKEND],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
    );

    // Reject single issuerPublicKey with missing scope
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        auth: { blindVouchers: { issuerPublicKey: keyFree.publicKey } },
        backends: [BASE_BACKEND],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
    );

    // Reject scopedKeys reusing the same RSA keypair across (tierA, 1) and (tierB, 1)
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        auth: {
          blindVouchers: {
            scopedKeys: [
              { tierId: 'tierA', epoch: 1, publicKey: keyFree.publicKey },
              { tierId: 'tierB', epoch: 1, publicKey: keyFree.publicKey },
            ],
          },
        },
        backends: [BASE_BACKEND],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
    );

    // Reject duplicate (tierId, epoch) entries in scopedKeys
    assert.throws(
      () => parseServeConfig({
        host: '127.0.0.1',
        port: 8080,
        auth: {
          blindVouchers: {
            scopedKeys: [
              { tierId: 'free', epoch: 1, publicKey: keyFree.publicKey },
              { tierId: 'free', epoch: 1, publicKey: keyPro.publicKey },
            ],
          },
        },
        backends: [BASE_BACKEND],
      }),
      (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
    );

    // Single-scope { issuerPublicKey, tierId, epoch } shorthand normalizes cleanly
    const shorthandCfg = parseServeConfig({
      host: '127.0.0.1',
      port: 8080,
      auth: { blindVouchers: { issuerPublicKey: keyFree.publicKey, tierId: 'free', epoch: 1 } },
      backends: [BASE_BACKEND],
    });
    assert.equal(shorthandCfg.auth.blindVouchers?.scopedKeys?.length, 1);

    // Two distinct RSA keypairs: keyFree for ('free', 1), keyPro for ('pro', 1)
    const cfg = parseServeConfig({
      host: '127.0.0.1',
      port: 8080,
      auth: {
        blindVouchers: {
          scopedKeys: [
            { tierId: 'free', epoch: 1, publicKey: keyFree.publicKey },
            { tierId: 'pro', epoch: 1, publicKey: keyPro.publicKey },
          ],
        },
      },
      backends: [BASE_BACKEND],
    });
    const auth = new ServeAuthenticator(cfg.auth);

    // Valid 'free' voucher signed by keyFree -> accepted
    const freeReq = createBlindedVoucherRequest(keyFree.publicKey, 'free', 1);
    const freeVoucher = unblindVoucherSignature(freeReq.state, signBlindedVoucher(keyFree.privateKey, freeReq.blinded));
    freeReq.state.zeroize();
    assert.deepEqual(
      auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(freeVoucher) }),
      { ok: true, method: 'blind_voucher', tierId: 'free', epoch: 1 },
    );

    // Valid 'pro' voucher signed by keyPro -> accepted
    const proReq = createBlindedVoucherRequest(keyPro.publicKey, 'pro', 1);
    const proVoucher = unblindVoucherSignature(proReq.state, signBlindedVoucher(keyPro.privateKey, proReq.blinded));
    proReq.state.zeroize();
    assert.deepEqual(
      auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(proVoucher) }),
      { ok: true, method: 'blind_voucher', tierId: 'pro', epoch: 1 },
    );

    // Cross-tier forgery: 'pro' voucher signed by keyFree -> MUST BE REJECTED (401)!
    const forgedProReq = createBlindedVoucherRequest(keyFree.publicKey, 'pro', 1);
    const forgedProVoucher = unblindVoucherSignature(
      forgedProReq.state,
      signBlindedVoucher(keyFree.privateKey, forgedProReq.blinded),
    );
    forgedProReq.state.zeroize();
    const forgedRes = auth.authenticate({ 'x-tensorfold-voucher': encodeVoucherHeader(forgedProVoucher) });
    assert.ok(!forgedRes.ok);
    assert.equal(forgedRes.statusCode, 401);
    assert.equal(forgedRes.code, 'invalid_voucher');
    assert.equal(auth.spentVoucherCount, 2);
  });
});
