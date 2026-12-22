import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import {
  ANTSEED_E2E_V4_PREFIX,
  E2E_V4_KEY_MSG_LEN,
  E2eV4Error,
  TENSORFOLD_E2E_V4_PREFIX,
  X25519_LOW_ORDER_POINTS,
  deriveResponseSessionKey,
  deriveSessionKeys,
  encodeKeyAnnouncementMessage,
  generateE2eKeyPair,
  nonceFor,
  openRequest,
  openResponse,
  sealRequest,
  sealResponse,
  signEngineE2eKeyAnnouncement,
  verifyEngineE2eKeyAnnouncement,
  zeroize,
} from '../src/index.js';
import { generateWitnessKeyPair } from '../src/witness.js';

const WITNESS_HEX = 'a'.repeat(64);
const INSTANCE_HEX = 'b'.repeat(32);

describe('E2E v4 codec and key announcement', () => {
  it('seals and opens request + multi-chunk SSE response with end binding (both prefixes)', () => {
    for (const prefix of [TENSORFOLD_E2E_V4_PREFIX, ANTSEED_E2E_V4_PREFIX]) {
      const buyer = generateE2eKeyPair();
      const engine = generateE2eKeyPair();
      const route = '/v1/chat/completions';
      const model = 'qwen3-8b';
      const reqPt = new Uint8Array(Buffer.from('{"messages":[{"role":"user","content":"hello"}]}', 'utf8'));

      const { sealed, keys: buyerKeys } = sealRequest(
        buyer.privateKey, buyer.publicKey, engine.publicKey, route, model, WITNESS_HEX, reqPt, prefix,
      );
      const { plaintext: openedReq, keys: engineKeys } = openRequest(
        engine.privateKey, engine.publicKey, buyer.publicKey, route, model, WITNESS_HEX, sealed, prefix,
      );
      assert.deepEqual(openedReq, reqPt);
      assert.deepEqual(buyerKeys.reqKey, engineKeys.reqKey);
      assert.deepEqual(buyerKeys.respKey, engineKeys.respKey);

      const respSalt = new Uint8Array(randomBytes(16));
      const engineRespKey = deriveResponseSessionKey(engineKeys.respKey, respSalt, prefix);
      const buyerRespKey = deriveResponseSessionKey(buyerKeys.respKey, respSalt, prefix);
      assert.deepEqual(engineRespKey, buyerRespKey);

      const chunks = [
        { seq: 0, end: false, data: new Uint8Array(Buffer.from('data: {"delta":"Hel"}\n\n')) },
        { seq: 1, end: false, data: new Uint8Array(Buffer.from('data: {"delta":"lo"}\n\n')) },
        { seq: 2, end: true, data: new Uint8Array(Buffer.from('data: [DONE]\n\n')) },
      ];
      for (const c of chunks) {
        const ct = sealResponse(engineRespKey, 200, c.seq, c.end, c.data, prefix);
        const pt = openResponse(buyerRespKey, 200, c.seq, c.end, ct, prefix);
        assert.deepEqual(pt, c.data);
      }

      // Cross-prefix isolation
      const otherPrefix = prefix === TENSORFOLD_E2E_V4_PREFIX ? ANTSEED_E2E_V4_PREFIX : TENSORFOLD_E2E_V4_PREFIX;
      assert.throws(
        () => openRequest(engine.privateKey, engine.publicKey, buyer.publicKey, route, model, WITNESS_HEX, sealed, otherPrefix),
        (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed',
      );

      buyer.zeroize();
      engine.zeroize();
      buyerKeys.zeroize();
      engineKeys.zeroize();
      zeroize(engineRespKey);
      zeroize(buyerRespKey);
      assert.ok(buyer.privateKey.every((b) => b === 0));
      assert.ok(buyerKeys.reqKey.every((b) => b === 0));
      assert.ok(buyerKeys.respKey.every((b) => b === 0));
      assert.ok(engineRespKey.every((b) => b === 0));
    }
  });

  it('rejects tamper, AAD mismatch, sequence replay, low-order keys, and invalid inputs', () => {
    const buyer = generateE2eKeyPair();
    const engine = generateE2eKeyPair();
    const { sealed, keys } = sealRequest(
      buyer.privateKey, buyer.publicKey, engine.publicKey, '/v1/chat/completions', 'qwen3', WITNESS_HEX, Buffer.from('hi'),
    );

    // Tampered ciphertext
    const bad = sealed.slice();
    bad[0]! ^= 0xff;
    assert.throws(
      () => openRequest(engine.privateKey, engine.publicKey, buyer.publicKey, '/v1/chat/completions', 'qwen3', WITNESS_HEX, bad),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed',
    );
    // Wrong route / model / witness AAD
    assert.throws(
      () => openRequest(engine.privateKey, engine.publicKey, buyer.publicKey, '/v1/completions', 'qwen3', WITNESS_HEX, sealed),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed',
    );
    assert.throws(
      () => openRequest(engine.privateKey, engine.publicKey, buyer.publicKey, '/v1/chat/completions', 'other', WITNESS_HEX, sealed),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed',
    );

    // Response seq replay & end-flag mismatch & status mismatch
    const respKey = deriveResponseSessionKey(keys.respKey, randomBytes(16));
    const chunk0 = sealResponse(respKey, 200, 0, false, Buffer.from('chunk0'));
    assert.throws(() => openResponse(respKey, 200, 1, false, chunk0), (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed');
    assert.throws(() => openResponse(respKey, 200, 0, true, chunk0), (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed');
    assert.throws(() => openResponse(respKey, 500, 0, false, chunk0), (e: unknown) => e instanceof E2eV4Error && e.code === 'AuthenticationFailed');
    assert.throws(() => openResponse(respKey, 200, 0, false, new Uint8Array(15)), (e: unknown) => e instanceof E2eV4Error && e.code === 'CiphertextTooShort');

    // Low-order / all-zero X25519 point -> IdentityElement
    assert.throws(
      () => deriveSessionKeys(buyer.privateKey, new Uint8Array(32), buyer.publicKey, new Uint8Array(32), 'm', WITNESS_HEX),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'IdentityElement',
    );

    // Pipe chars, bad witness hex, invalid status
    assert.throws(
      () => sealRequest(buyer.privateKey, buyer.publicKey, engine.publicKey, '/v1|bad', 'm', WITNESS_HEX, Buffer.from('x')),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'InvalidRoute',
    );
    assert.throws(
      () => sealRequest(buyer.privateKey, buyer.publicKey, engine.publicKey, '/v1', 'm|bad', WITNESS_HEX, Buffer.from('x')),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'InvalidModel',
    );
    assert.throws(
      () => sealRequest(buyer.privateKey, buyer.publicKey, engine.publicKey, '/v1', 'm', 'A'.repeat(64), Buffer.from('x')),
      (e: unknown) => e instanceof E2eV4Error && e.code === 'InvalidWitnessHex',
    );
    assert.throws(() => sealResponse(respKey, 99, 0, false, Buffer.from('x')), (e: unknown) => e instanceof E2eV4Error && e.code === 'InvalidStatus');
    assert.throws(() => sealResponse(respKey, 600, 0, false, Buffer.from('x')), (e: unknown) => e instanceof E2eV4Error && e.code === 'InvalidStatus');

    // Exact big-endian nonce layout check
    const n = nonceFor(0x0102030405060708n);
    assert.equal(Buffer.from(n).toString('hex'), '000000000102030405060708');
  });

  it('signs and verifies GET /v1/e2e/key P-256 announcements matching e2e_v4.zig', () => {
    const signing = generateWitnessKeyPair();
    const e2e = generateE2eKeyPair();
    const now = 1_750_000_000;
    const expiresAt = now + 3600;

    const msg = encodeKeyAnnouncementMessage(WITNESS_HEX, e2e.publicKeyHex, INSTANCE_HEX, 7, expiresAt);
    assert.equal(msg.byteLength, E2E_V4_KEY_MSG_LEN);

    const ann = signEngineE2eKeyAnnouncement(signing, {
      e2e_pubkey: e2e.publicKeyHex,
      witness: WITNESS_HEX,
      instance: INSTANCE_HEX,
      epoch: 7,
      expires_at: expiresAt,
    });

    const ok = verifyEngineE2eKeyAnnouncement(ann, {
      expectedWitness: WITNESS_HEX,
      expectedSigningPubkey: signing.publicKeyHex,
      nowSeconds: now,
    });
    assert.equal(ok.ok, true);
    if (ok.ok) assert.deepEqual(ok.e2ePublicKey, e2e.publicKey);

    // Expired announcement rejected
    const expired = verifyEngineE2eKeyAnnouncement(ann, { nowSeconds: expiresAt });
    assert.equal(expired.ok, false);

    // Tampered epoch or e2e_pubkey rejected
    const badEpoch = verifyEngineE2eKeyAnnouncement({ ...ann, epoch: 8 }, { nowSeconds: now });
    assert.equal(badEpoch.ok, false);
    const otherE2e = generateE2eKeyPair();
    const badPub = verifyEngineE2eKeyAnnouncement({ ...ann, e2e_pubkey: otherE2e.publicKeyHex }, { nowSeconds: now });
    assert.equal(badPub.ok, false);

    // Wrong expected witness rejected
    const wrongWitness = verifyEngineE2eKeyAnnouncement(ann, { expectedWitness: 'c'.repeat(64), nowSeconds: now });
    assert.equal(wrongWitness.ok, false);

    // Excessive expires_at (e.g. Number.MAX_SAFE_INTEGER or beyond horizon) rejected
    const farFuture = signEngineE2eKeyAnnouncement(signing, {
      e2e_pubkey: e2e.publicKeyHex,
      witness: WITNESS_HEX,
      instance: INSTANCE_HEX,
      epoch: 7,
      expires_at: Number.MAX_SAFE_INTEGER,
    });
    assert.equal(verifyEngineE2eKeyAnnouncement(farFuture, { nowSeconds: now }).ok, false);
    assert.equal(verifyEngineE2eKeyAnnouncement(ann, { nowSeconds: now, maxHorizonSeconds: 60 }).ok, false);

    // All 12 RFC 7748 low-order X25519 points rejected in announcements and session derivation
    for (const lowHex of X25519_LOW_ORDER_POINTS) {
      const lowAnn = signEngineE2eKeyAnnouncement(signing, {
        e2e_pubkey: lowHex,
        witness: WITNESS_HEX,
        instance: INSTANCE_HEX,
        epoch: 7,
        expires_at: expiresAt,
      });
      assert.equal(verifyEngineE2eKeyAnnouncement(lowAnn, { nowSeconds: now }).ok, false);
      const lowBytes = new Uint8Array(Buffer.from(lowHex, 'hex'));
      assert.throws(
        () => deriveSessionKeys(e2e.privateKey, lowBytes, e2e.publicKey, lowBytes, 'm', WITNESS_HEX),
        (e: unknown) => e instanceof E2eV4Error && e.code === 'IdentityElement',
      );
    }
  });

  it('matches exact golden byte vectors from e2e_v4.zig wire spec', () => {
    const buyerPriv = Uint8Array.from({ length: 32 }, (_, i) => i + 1);
    const enginePriv = Uint8Array.from({ length: 32 }, (_, i) => i + 0x21);
    const buyerPub = new Uint8Array(Buffer.from('07a37cbc142093c8b755dc1b10e86cb426374ad16aa853ed0bdfc0b2b86d1c7c', 'hex'));
    const enginePub = new Uint8Array(Buffer.from('5869aff450549732cbaaed5e5df9b30a6da31cb0e5742bad5ad4a1a768f1a67b', 'hex'));
    const route = 'POST /v1/chat/completions';
    const model = 'qwen3-32b';
    const reqPt = new Uint8Array(Buffer.from('{"model":"qwen3-32b","prompt":"hi"}', 'utf8'));

    const sealedReq = sealRequest(
      buyerPriv, buyerPub, enginePub, route, model, WITNESS_HEX, reqPt, ANTSEED_E2E_V4_PREFIX,
    );
    assert.equal(Buffer.from(sealedReq.keys.reqKey).toString('hex'), '4a03fc82ee263dc9b9227b032c3f0d1295adff94c881c32464bb99e7ced7d4f9');
    assert.equal(Buffer.from(sealedReq.keys.respKey).toString('hex'), '2f210d1bf75315912c6390818dd3e5d7942588576dbd78d13a58455804869f18');
    assert.equal(
      Buffer.from(sealedReq.sealed).toString('hex'),
      'eae58d6d96f8039da4a9b6b208e0731a6ff4dae7dc1180a5afe884f9e45e5d748fc5ba82f72a82e7d55f63348ddc0054f9e71f',
    );

    const opened = openRequest(
      enginePriv, enginePub, buyerPub, route, model, WITNESS_HEX, sealedReq.sealed, ANTSEED_E2E_V4_PREFIX,
    );
    assert.deepEqual(opened.plaintext, reqPt);

    const respSalt = Uint8Array.from([
      0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87,
      0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f,
    ]);
    const respKey = deriveResponseSessionKey(opened.keys.respKey, respSalt, ANTSEED_E2E_V4_PREFIX);
    assert.equal(Buffer.from(respKey).toString('hex'), '95c55be981730f68cdf12fa6af93d759424c35f1d01370175ac04d47993069e5');
    const c0 = sealResponse(respKey, 200, 0, false, Buffer.from('data: {"delta":"hello"}', 'utf8'), ANTSEED_E2E_V4_PREFIX);
    const c1 = sealResponse(respKey, 200, 1, true, new Uint8Array(0), ANTSEED_E2E_V4_PREFIX);
    assert.equal(Buffer.from(c0).toString('hex'), '06b9654d71f2c6efbbb42939d1d65c9bcfa2b2dab952af5d7a5fa5c33f6e43cb869eb5455c2908');
    assert.equal(Buffer.from(c1).toString('hex'), 'a73a6bb75d1e1ddd98f7c69fde2ca0bb');

    // Verify Zig-signed P-256 GET /v1/e2e/key announcement golden signature
    const zigKeyAnn = verifyEngineE2eKeyAnnouncement(
      {
        version: 4,
        e2e_pubkey: '5869aff450549732cbaaed5e5df9b30a6da31cb0e5742bad5ad4a1a768f1a67b',
        witness: WITNESS_HEX,
        instance: 'c'.repeat(32),
        epoch: 3,
        expires_at: 1700003600,
        signing_pubkey: '042ca00e33928e5b66cc63a70e91c78f5d9e0db34711f9108778151912d389c589c6c886572fd6dad9d01e0b98c5fec3276e9a2e4b89705140f564f7eb65016b95',
        signature: '720182c4962deff5efeb8df531925720ebf43d67e8139bd974c37af4799e149343623f962e13aebba0777b5398a7d9c55a5cfee3f1f0ce426e8fd2f7be0bbccd',
      },
      { nowSeconds: 1700000000 },
    );
    assert.equal(zigKeyAnn.ok, true);
  });
});
