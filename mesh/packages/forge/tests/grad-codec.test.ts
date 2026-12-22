import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { describe, it } from 'node:test';
import { TfActError } from '@tensorfold/core';
import {
  FORGE_MAX_FRAME_BYTES,
  ForgeError,
  TF_GRAD_DIGEST_OFFSET,
  TF_GRAD_HEADER_BYTES,
  TF_GRAD_MAX_PARAMS,
  TF_GRAD_MODE,
  decodePseudoGradient,
  encodePseudoGradient,
} from '../src/index.js';

function reSignGradFrame(frame: Uint8Array): Uint8Array {
  const copy = frame.slice();
  const digest = createHash('sha256')
    .update(copy.subarray(0, TF_GRAD_DIGEST_OFFSET))
    .update(copy.subarray(TF_GRAD_HEADER_BYTES))
    .digest();
  copy.set(digest, TF_GRAD_DIGEST_OFFSET);
  return copy;
}

describe('TF-GRAD/v1 binary pseudo-gradient codec', () => {
  it('round-trips DENSE_INT8_BLK64 across exact and non-multiple block sizes', () => {
    for (const len of [1, 7, 64, 65, 130]) {
      const vals = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        vals[i] = Math.sin(i * 0.37) * (i % 2 === 0 ? 1.5 : -0.75);
      }
      const encoded = encodePseudoGradient({
        values: vals,
        mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
        stepIndex: 42,
        innerSteps: 100,
      });
      const expectedBlocks = Math.ceil(len / 64);
      assert.equal(encoded.byteLength, TF_GRAD_HEADER_BYTES + expectedBlocks * 4 + len);
      for (let i = 30; i < 36; i++) assert.equal(encoded[i], 0);

      const decoded = decodePseudoGradient(encoded);
      assert.equal(decoded.version, 1);
      assert.equal(decoded.mode, TF_GRAD_MODE.DENSE_INT8_BLK64);
      assert.equal(decoded.totalParams, len);
      assert.equal(decoded.nonZeroCount, len);
      assert.equal(decoded.stepIndex, 42);
      assert.equal(decoded.innerSteps, 100);
      assert.equal(decoded.values.length, len);

      for (let i = 0; i < len; i++) {
        assert.ok(Math.abs(decoded.values[i]! - vals[i]!) < 0.03, `index ${i} drift too large`);
      }
    }
  });

  it('round-trips all-zero dense gradient cleanly', () => {
    const encoded = encodePseudoGradient({
      values: new Float32Array(70),
      mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
      stepIndex: 0,
      innerSteps: 1,
    });
    const decoded = decodePseudoGradient(encoded);
    assert.equal(decoded.l2Norm, 0);
    assert.ok(decoded.values.every((v) => v === 0));
  });

  it('round-trips TOPK_INT8_BLK64 with deterministic lower-index tie breaking and ascending indices', () => {
    const vals = new Float32Array([0.5, -2.0, 2.0, -2.0, 5.0, 0.1, -5.0, 2.0]);
    // Magnitudes: idx 4 (5.0), idx 6 (5.0), idx 1 (2.0), idx 2 (2.0), idx 3 (2.0), idx 7 (2.0)
    // Top-3 must pick 4, 6, and lowest tied 2.0 => index 1 -> sorted ascending [1, 4, 6].
    const encoded = encodePseudoGradient({
      values: vals,
      mode: TF_GRAD_MODE.TOPK_INT8_BLK64,
      stepIndex: 9,
      innerSteps: 25,
      topK: 3,
    });
    const decoded = decodePseudoGradient(encoded);
    assert.equal(decoded.mode, TF_GRAD_MODE.TOPK_INT8_BLK64);
    assert.equal(decoded.totalParams, 8);
    assert.equal(decoded.nonZeroCount, 3);
    assert.deepEqual(Array.from(decoded.indices ?? []), [1, 4, 6]);
    assert.ok(Math.abs(decoded.values[1]! - -2.0) < 0.05);
    assert.ok(Math.abs(decoded.values[4]! - 5.0) < 0.05);
    assert.ok(Math.abs(decoded.values[6]! - -5.0) < 0.05);
    for (const zeroIdx of [0, 2, 3, 5, 7]) assert.equal(decoded.values[zeroIdx], 0);
    // P1-3: TOPK_INT8_BLK64 header l2Norm MUST reflect the transmitted Top-K vector (sqrt(4+25+25) = sqrt(54)), NOT pre-truncation norm!
    const expectedTopKNorm = Math.fround(Math.sqrt(2 * 2 + 5 * 5 + 5 * 5));
    assert.equal(decoded.l2Norm, expectedTopKNorm);
    const decodedNorm = Math.sqrt(decoded.values.reduce((acc, v) => acc + v * v, 0));
    assert.ok(Math.abs(decoded.l2Norm - decodedNorm) < decodedNorm * 0.02);
  });

  it('matches naive reference Top-K selection across 40 deterministic vectors with heavy ties', () => {
    let seed = 0x12345678;
    const nextRand = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
    for (let trial = 0; trial < 40; trial++) {
      const n = 1 + (trial % 35);
      const k = 1 + ((trial * 7) % n);
      const vals = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        // Quantized bucket values guarantee frequent magnitude ties.
        const bucket = Math.floor(nextRand() * 7) - 3;
        vals[i] = bucket * 0.5;
      }
      const expected = Array.from({ length: n }, (_, idx) => ({ idx, abs: Math.abs(Math.fround(vals[idx]!)) }))
        .sort((a, b) => (b.abs !== a.abs ? b.abs - a.abs : a.idx - b.idx))
        .slice(0, k)
        .map((x) => x.idx)
        .sort((a, b) => a - b);
      const frame = encodePseudoGradient({ values: vals, mode: TF_GRAD_MODE.TOPK_INT8_BLK64, stepIndex: trial, innerSteps: 1, topK: k });
      const dec = decodePseudoGradient(frame);
      assert.deepEqual(Array.from(dec.indices ?? []), expected);
    }
  });

  it('rejects NaN, Infinity, empty arrays, and invalid encode inputs', () => {
    assert.throws(
      () => encodePseudoGradient({ values: [], mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 1 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidHeader',
    );
    assert.throws(
      () => encodePseudoGradient({ values: [1, Number.NaN, 2], mode: TF_GRAD_MODE.TOPK_INT8_BLK64, stepIndex: 0, innerSteps: 1, topK: 1 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber',
    );
    assert.throws(
      () => encodePseudoGradient({ values: [1, Infinity], mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 1 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber',
    );
    assert.throws(
      () => encodePseudoGradient({ values: [1, 2], mode: TF_GRAD_MODE.DENSE_INT8_BLK64, stepIndex: 0, innerSteps: 0 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidHeader',
    );
  });

  it('rejects non-zero reserved bytes, bad digest before allocation, trailing garbage, and malformed Top-K indices', () => {
    const valid = encodePseudoGradient({
      values: new Float32Array([1, -2, 3, -4, 5, -6]),
      mode: TF_GRAD_MODE.TOPK_INT8_BLK64,
      stepIndex: 1,
      innerSteps: 4,
      topK: 3,
    });

    for (let off = 30; off < 36; off++) {
      const badRes = valid.slice();
      badRes[off] = 0x01;
      assert.throws(() => decodePseudoGradient(reSignGradFrame(badRes)), (e: unknown) => e instanceof ForgeError && e.code === 'NonZeroReserved');
    }

    const badDigest = valid.slice();
    badDigest[badDigest.length - 1] = badDigest[badDigest.length - 1]! ^ 0x01;
    assert.throws(() => decodePseudoGradient(badDigest), (e: unknown) => e instanceof ForgeError && e.code === 'ChecksumMismatch');

    // Verify-before-allocate: claim 16M params with bad digest must fail ChecksumMismatch without OOM.
    const hugeClaim = valid.slice();
    new DataView(hugeClaim.buffer, hugeClaim.byteOffset, hugeClaim.byteLength).setUint32(6, TF_GRAD_MAX_PARAMS, false);
    assert.throws(() => decodePseudoGradient(hugeClaim), (e: unknown) => e instanceof ForgeError && e.code === 'ChecksumMismatch');

    const trailing = new Uint8Array(valid.byteLength + 1);
    trailing.set(valid, 0);
    assert.throws(() => decodePseudoGradient(trailing), (e: unknown) => e instanceof ForgeError && e.code === 'TrailingGarbage');

    assert.throws(
      () => decodePseudoGradient(valid.subarray(0, valid.byteLength - 1)),
      (e: unknown) => e instanceof ForgeError && e.code === 'LengthMismatch',
    );

    // Unsorted indices (re-signed)
    const unsorted = valid.slice();
    const uView = new DataView(unsorted.buffer, unsorted.byteOffset, unsorted.byteLength);
    uView.setUint32(TF_GRAD_HEADER_BYTES + 0, 4, true);
    uView.setUint32(TF_GRAD_HEADER_BYTES + 4, 2, true);
    uView.setUint32(TF_GRAD_HEADER_BYTES + 8, 5, true);
    assert.throws(() => decodePseudoGradient(reSignGradFrame(unsorted)), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidIndices');

    // Duplicate indices (re-signed)
    const dup = valid.slice();
    const dView = new DataView(dup.buffer, dup.byteOffset, dup.byteLength);
    dView.setUint32(TF_GRAD_HEADER_BYTES + 0, 2, true);
    dView.setUint32(TF_GRAD_HEADER_BYTES + 4, 2, true);
    dView.setUint32(TF_GRAD_HEADER_BYTES + 8, 5, true);
    assert.throws(() => decodePseudoGradient(reSignGradFrame(dup)), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidIndices');

    // Out-of-range index (re-signed)
    const oob = valid.slice();
    const oView = new DataView(oob.buffer, oob.byteOffset, oob.byteLength);
    oView.setUint32(TF_GRAD_HEADER_BYTES + 8, 6, true);
    assert.throws(() => decodePseudoGradient(reSignGradFrame(oob)), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidIndices');

    // Oversized frame > 16 MiB
    assert.throws(
      () => decodePseudoGradient(new Uint8Array(FORGE_MAX_FRAME_BYTES + 1)),
      (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
    );
  });

  it('blocks Top-K memory amplification DoS via expectedTotalParams and maxTotalParams before allocating', () => {
    // Craft a tiny valid re-signed TOP-1 frame (77 bytes) claiming 16,777,216 totalParams (64 MiB dense output).
    const base = encodePseudoGradient({
      values: new Float32Array([1.5, 0, 0, 0]),
      mode: TF_GRAD_MODE.TOPK_INT8_BLK64,
      stepIndex: 1,
      innerSteps: 2,
      topK: 1,
    });
    const amplified = base.slice();
    new DataView(amplified.buffer, amplified.byteOffset, amplified.byteLength).setUint32(6, TF_GRAD_MAX_PARAMS, false);
    const resigned = reSignGradFrame(amplified);
    assert.equal(resigned.byteLength, 77);

    assert.throws(
      () => decodePseudoGradient(resigned, { maxTotalParams: 1024 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidHeader',
    );
    assert.throws(
      () => decodePseudoGradient(resigned, { expectedTotalParams: 64 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'LengthMismatch',
    );

    const decoded = decodePseudoGradient(base, { expectedTotalParams: 4, maxTotalParams: 16 });
    assert.equal(decoded.totalParams, 4);
    assert.throws(
      () => decodePseudoGradient(base, { maxTotalParams: 0 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidHeader',
    );
  });

  it('preserves distinct TfActError codes and cause chains when dequantization fails', () => {
    const valid = encodePseudoGradient({
      values: new Float32Array([1.0, -2.0, 3.0, -4.0]),
      mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
      stepIndex: 1,
      innerSteps: 2,
    });

    // Negative block scale triggers TfActError('InvalidScale') -> mapped to ForgeError('InvalidInput') with cause preserved
    const negScale = valid.slice();
    new DataView(negScale.buffer, negScale.byteOffset, negScale.byteLength).setFloat32(TF_GRAD_HEADER_BYTES, -1.0, true);
    assert.throws(
      () => decodePseudoGradient(reSignGradFrame(negScale)),
      (e: unknown) =>
        e instanceof ForgeError &&
        e.code === 'InvalidInput' &&
        e.message.includes('InvalidScale') &&
        e.cause instanceof TfActError &&
        e.cause.code === 'InvalidScale',
    );

    // Overflowing scale (1e38 * 127 = Infinity) triggers TfActError('NonFiniteValue') -> ForgeError('NonFiniteNumber') with cause preserved
    const overflowScale = valid.slice();
    const oView = new DataView(overflowScale.buffer, overflowScale.byteOffset, overflowScale.byteLength);
    oView.setFloat32(TF_GRAD_HEADER_BYTES, 1e38, true);
    oView.setInt8(TF_GRAD_HEADER_BYTES + 4, 127);
    assert.throws(
      () => decodePseudoGradient(reSignGradFrame(overflowScale)),
      (e: unknown) =>
        e instanceof ForgeError &&
        e.code === 'NonFiniteNumber' &&
        e.message.includes('NonFiniteValue') &&
        e.cause instanceof TfActError &&
        e.cause.code === 'NonFiniteValue',
    );
  });
});
