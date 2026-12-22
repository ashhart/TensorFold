import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  WITNESS_RECEIPT_MSG_LEN,
  WitnessError,
  ZERO_TOPK_HEX,
  buildWitnessReceiptMessage,
  compareShadowLogits,
  encodeReceiptMessage,
  generateWitnessKeyPair,
  hashEmittedTokens,
  hashTopkLogits,
  receiptDigest,
  signWitnessReceipt,
  validateCanonicalWitnessPath,
  verifyWitnessDocument,
  verifyWitnessReceipt,
  type WitnessReceiptFields,
} from '../src/index.js';

const HEX_A = 'a'.repeat(64);
const HEX_B = 'b'.repeat(64);
const INST_HEX = 'c'.repeat(32);

describe('Execution witness receipts, top-k logits, document & shadow verification', () => {
  it('signs and verifies IEEE-P1363 P-256 receipts matching witness_receipt.zig', () => {
    const kp = generateWitnessKeyPair();
    assert.equal(kp.publicKeyHex.length, 130);
    assert.ok(kp.publicKeyHex.startsWith('04'));

    const topk = hashTopkLogits([
      [{ tokenId: 42, logit: -0.25 }, { tokenId: 7, logit: -1.5 }],
      [{ tokenId: 100, logit: -0.0 }],
    ]);
    assert.equal(topk.length, 64);

    const fields: WitnessReceiptFields = {
      witnessHex: HEX_A,
      bindingHex: HEX_B,
      promptTokens: 128,
      completionTokens: 64,
      topkLogitSha256: topk,
      instanceHex: INST_HEX,
      epoch: 3,
    };

    const msg = encodeReceiptMessage(fields);
    assert.equal(msg.byteLength, WITNESS_RECEIPT_MSG_LEN);
    assert.deepEqual(receiptDigest(fields), new Uint8Array(createHash('sha256').update(msg).digest()));

    const sig = signWitnessReceipt(kp, fields);
    assert.equal(sig.length, 128);
    assert.match(sig, /^[0-9a-f]{128}$/);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, sig, fields), true);

    // Tampered token count, epoch, topk, or wrong key fails closed
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, sig, { ...fields, completionTokens: 65 }), false);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, sig, { ...fields, epoch: 4 }), false);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, sig, { ...fields, topkLogitSha256: ZERO_TOPK_HEX }), false);
    assert.equal(verifyWitnessReceipt(generateWitnessKeyPair().publicKeyHex, sig, fields), false);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, sig.toUpperCase(), fields), false);

    // Golden byte-for-byte parity vector from witness_receipt.zig wire spec
    const zigFields: WitnessReceiptFields = {
      witnessHex: HEX_A,
      bindingHex: HEX_B,
      promptTokens: 42,
      completionTokens: 17,
      topkLogitSha256: ZERO_TOPK_HEX,
      instanceHex: INST_HEX,
      epoch: 3,
    };
    assert.equal(
      Buffer.from(receiptDigest(zigFields)).toString('hex'),
      'fc2c58d290c3657fe524709df5f7364bfef8ad7945573b2078903f3292fedc3e',
    );
    assert.equal(
      verifyWitnessReceipt(
        '042ca00e33928e5b66cc63a70e91c78f5d9e0db34711f9108778151912d389c589c6c886572fd6dad9d01e0b98c5fec3276e9a2e4b89705140f564f7eb65016b95',
        '28b9d0bf8c75f65a21b553e7d048d637a0c5d43a2b1082cd2c8a41affb61a4832ee00bb9d1760eea74300a391acb950c5606df318b987098110ca8531b50805b',
        zigFields,
      ),
      true,
    );
  });

  it('hashes emitted tokens canonically and cryptographically binds them to witness receipts', () => {
    const manualHash = (tokens: readonly string[]): string => {
      const chunks: Buffer[] = [];
      const countBuf = Buffer.alloc(4);
      countBuf.writeUInt32BE(tokens.length, 0);
      chunks.push(countBuf);
      for (const tok of tokens) {
        const utf8 = Buffer.from(tok, 'utf8');
        const lenBuf = Buffer.alloc(4);
        lenBuf.writeUInt32BE(utf8.byteLength, 0);
        chunks.push(lenBuf, utf8);
      }
      return createHash('sha256').update(Buffer.concat(chunks)).digest('hex');
    };

    for (const sample of [[], [''], ['Hello', ' world'], ['🚀', 'é', '日本語']]) {
      const digest = hashEmittedTokens(sample);
      assert.match(digest, /^[0-9a-f]{64}$/);
      assert.equal(digest, manualHash(sample));
    }

    // Length-prefixed encoding prevents token boundary collisions
    assert.notEqual(hashEmittedTokens(['ab', 'c']), hashEmittedTokens(['a', 'bc']));
    assert.notEqual(hashEmittedTokens([]), hashEmittedTokens(['']));
    assert.notEqual(hashEmittedTokens(['a']), hashEmittedTokens(['a', '']));

    // Non-array and non-string elements fail closed with WitnessError('InvalidInput')
    const sparse = new Array<string>(2);
    sparse[0] = 'ok';
    for (const bad of [
      null,
      'not-an-array',
      ['ok', 123],
      ['ok', null],
      ['ok', undefined],
      ['ok', {}],
      sparse,
    ]) {
      assert.throws(
        () => hashEmittedTokens(bad as unknown as string[]),
        (e: unknown) => e instanceof WitnessError && e.code === 'InvalidInput',
      );
    }

    const kp = generateWitnessKeyPair();
    const baseFields: WitnessReceiptFields = {
      witnessHex: HEX_A,
      bindingHex: HEX_B,
      promptTokens: 16,
      completionTokens: 2,
      topkLogitSha256: ZERO_TOPK_HEX,
      instanceHex: INST_HEX,
      epoch: 7,
    };
    const tokensHash = hashEmittedTokens(['Hello', ' world']);
    const boundFields: WitnessReceiptFields = { ...baseFields, emittedTokensSha256: tokensHash };

    const baseMsg = encodeReceiptMessage(baseFields);
    const boundMsg = buildWitnessReceiptMessage(boundFields);
    assert.equal(baseMsg.byteLength, WITNESS_RECEIPT_MSG_LEN);
    assert.equal(boundMsg.byteLength, WITNESS_RECEIPT_MSG_LEN + 8 + 64);
    assert.deepEqual(boundMsg.subarray(0, WITNESS_RECEIPT_MSG_LEN), baseMsg);
    assert.equal(Buffer.from(boundMsg.subarray(WITNESS_RECEIPT_MSG_LEN)).toString('utf8'), `|tokens=${tokensHash}`);

    const boundSig = signWitnessReceipt(kp, boundFields);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, boundSig, boundFields), true);

    // Swapping any token, boundary-shifting, or stripping emittedTokensSha256 invalidates signature
    assert.equal(
      verifyWitnessReceipt(kp.publicKeyHex, boundSig, {
        ...baseFields,
        emittedTokensSha256: hashEmittedTokens(['Hello', ' World']),
      }),
      false,
    );
    assert.equal(
      verifyWitnessReceipt(kp.publicKeyHex, boundSig, {
        ...baseFields,
        emittedTokensSha256: hashEmittedTokens(['Hell', 'o world']),
      }),
      false,
    );
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, boundSig, baseFields), false);

    // Legacy signature (without emittedTokensSha256) cannot be verified with an attached emittedTokensSha256
    const legacySig = signWitnessReceipt(kp, baseFields);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, legacySig, baseFields), true);
    assert.equal(verifyWitnessReceipt(kp.publicKeyHex, legacySig, boundFields), false);

    // Invalid emittedTokensSha256 values fail closed
    for (const badHex of [
      '',
      'A'.repeat(64),
      'a'.repeat(63),
      'a'.repeat(65),
      'g'.repeat(64),
      null as unknown as string,
      42 as unknown as string,
    ]) {
      const badFields: WitnessReceiptFields = { ...baseFields, emittedTokensSha256: badHex };
      assert.throws(
        () => encodeReceiptMessage(badFields),
        (e: unknown) => e instanceof WitnessError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => signWitnessReceipt(kp, badFields),
        (e: unknown) => e instanceof WitnessError && e.code === 'InvalidInput',
      );
      assert.equal(verifyWitnessReceipt(kp.publicKeyHex, boundSig, badFields), false);
    }
  });

  it('hashes top-k logits deterministically across permutations and rejects non-finite values', () => {
    assert.equal(hashTopkLogits([]), ZERO_TOPK_HEX);
    const h1 = hashTopkLogits([
      [{ tokenId: 20, logit: -1.25 }, { tokenId: 5, logit: -0.0 }, { tokenId: 10, logit: 2.5 }],
    ]);
    const h2 = hashTopkLogits([
      [{ tokenId: 10, logit: 2.5 }, { tokenId: 20, logit: -1.25 }, { tokenId: 5, logit: 0.0 }],
    ]);
    assert.equal(h1, h2);
    assert.throws(() => hashTopkLogits([[{ tokenId: 1, logit: Number.NaN }]]));
    assert.throws(() => hashTopkLogits([[{ tokenId: 1, logit: Infinity }]]));
  });

  it('validates canonical witness paths strictly', () => {
    for (const backend of ['mlx_tf', 'cuda', 'vulkan_tf', 'cpu']) {
      const res = validateCanonicalWitnessPath(`qwen3-8b/${backend}/tp2/q4_0/text`);
      assert.equal(res.valid, true);
      if (res.valid) assert.equal(res.parts.backend, backend);
    }
    assert.equal(validateCanonicalWitnessPath('llama3/cuda/tp2_pp2/bf16/multimodal').valid, true);
    assert.equal(validateCanonicalWitnessPath('qwen3/metal/tp1/q4_0/text').valid, false);
    assert.equal(validateCanonicalWitnessPath('qwen3/cuda/tp0/q4_0/text').valid, false);
    assert.equal(validateCanonicalWitnessPath('qwen3/cuda/tp1/q4_0').valid, false);
    assert.equal(validateCanonicalWitnessPath('../qwen3/cuda/tp1/q4_0/text').valid, false);
    assert.equal(validateCanonicalWitnessPath('qwen3/cuda/tp1/q4_0/invalid').valid, false);
  });

  it('verifies witness documents and fails closed on files_changed or missing confidentiality', () => {
    const kp = generateWitnessKeyPair();
    const validDoc = {
      schema: 1,
      state: 'known',
      confidential: true,
      files_changed: false,
      witness: HEX_A,
      content: HEX_B,
      instance: INST_HEX,
      epoch: 1,
      path: 'qwen3-8b/mlx_tf/tp1/bf16/text',
      signing_pubkey: kp.publicKeyHex,
      components: {
        engine: HEX_A,
        binary: HEX_A,
        text: HEX_A,
        preparation: HEX_A,
        environment: HEX_A,
      },
    };
    const ok = verifyWitnessDocument(validDoc);
    assert.equal(ok.ok, true);

    // files_changed: true MUST fail closed
    const fc = verifyWitnessDocument({ ...validDoc, files_changed: true });
    assert.equal(fc.ok, false);
    if (!fc.ok) assert.equal(fc.reason, 'files_changed');

    // state: unknown with reason files_changed MUST fail closed
    const unk = verifyWitnessDocument({ ...validDoc, state: 'unknown', reason: 'files_changed', files_changed: false });
    assert.equal(unk.ok, false);

    // confidential: false fails closed by default, allowed when opted out
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: false }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: {} }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: { enabled: false, keep_seconds: 0 } }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: { enabled: false, keep_seconds: 60 } }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: { enabled: 'true', keep_seconds: 60 } }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: { enabled: true, keep_seconds: 60 } }).ok, true);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: { keep_seconds: 60 } }).ok, true);
    assert.equal(verifyWitnessDocument({ ...validDoc, confidential: false }, { requireConfidential: false }).ok, true);

    // schema validation (1..1_000_000 finite safe integer)
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: 2 }).ok, true);
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: 0 }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: -1 }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: 1.5 }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: Number.NaN }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: 1_000_001 }).ok, false);
    assert.equal(verifyWitnessDocument({ ...validDoc, schema: '1' }).ok, false);

    // missing state rejected by default (requireKnownState: true), allowed only with explicit opt-out
    const withoutState: Record<string, unknown> = { ...validDoc };
    delete withoutState.state;
    assert.equal(verifyWitnessDocument(withoutState).ok, false);
    assert.equal(verifyWitnessDocument(withoutState, { requireKnownState: false }).ok, true);
    assert.equal(verifyWitnessDocument({ ...validDoc, state: 'invalid' }, { requireKnownState: false }).ok, false);

    // Off-curve P-256 signing_pubkey rejected
    const badCurvePub = '04' + '00'.repeat(64);
    assert.equal(verifyWitnessDocument({ ...validDoc, signing_pubkey: badCurvePub }).ok, false);

    // Bad component SHA-256 rejected
    assert.equal(
      verifyWitnessDocument({ ...validDoc, components: { ...validDoc.components, binary: 'not-hex' } }).ok,
      false,
    );
  });

  it('detects shadow-replica logit divergence deterministically', () => {
    const primary = new Float32Array([2.5, -1.2, 0.4, 5.1, -3.0]);
    const close = new Float32Array([2.51, -1.19, 0.41, 5.09, -3.01]);
    const ok = compareShadowLogits(primary, close);
    assert.equal(ok.passed, true);
    assert.ok(ok.cosineSimilarity > 0.9999);
    assert.ok(ok.maxAbsDiff < 0.02);

    const diverged = new Float32Array([-2.5, 1.2, 0.4, 5.1, -3.0]);
    const bad = compareShadowLogits(primary, diverged);
    assert.equal(bad.passed, false);

    const shifted = new Float32Array([2.8, -1.2, 0.4, 5.1, -3.0]);
    assert.equal(compareShadowLogits(primary, shifted, { maxAbsDiff: 0.05 }).passed, false);
    assert.equal(compareShadowLogits(primary, new Float32Array([1, 2])).passed, false);
    assert.equal(compareShadowLogits(primary, new Float32Array([2.5, Number.NaN, 0.4, 5.1, -3.0])).passed, false);
  });
});
