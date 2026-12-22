import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  TF_ACT_DTYPE,
  TF_ACT_HEADER_BYTES,
  TF_ACT_MAGIC,
  TF_ACT_MAX_FRAME_BYTES,
  TF_ACT_MAX_TREE_MASK_BYTES,
  TF_ACT_VERSION,
  TfActError,
  decodeActivationFrame,
  decodeBf16,
  dequantizeFramePayload,
  dequantizeInt8Blk64,
  encodeActivationFrame,
  encodeBf16,
  expectedPayloadBytes,
  quantizeInt8Blk64,
  roundHalfAway,
} from '../src/tf-act-v1.js';

describe('TF-ACT/v1 codec', () => {
  it('matches exact 78-byte header layout and SHA-256 contract from tf_act_v1.zig', () => {
    const circuitId = Uint8Array.from([
      0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
      0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10,
    ]);
    const treeMask = Uint8Array.from([0xaa, 0xbb, 0xcc]);
    const vals = new Float32Array([0.0, 1.0, -1.0, 0.5]);
    const payload = encodeBf16(vals);
    const frame = encodeActivationFrame({
      circuitId,
      stageFrom: 0x0102,
      stageTo: 0x0304,
      posOffset: 0x11223344,
      seqLen: 2,
      dModel: 2,
      dtype: TF_ACT_DTYPE.BF16,
      treeMask,
      payload,
    });

    assert.equal(frame.length, TF_ACT_HEADER_BYTES + 3 + 8);
    assert.deepEqual(frame.subarray(0, 4), TF_ACT_MAGIC);
    assert.equal(frame[4], TF_ACT_VERSION);
    assert.equal(frame[5], TF_ACT_DTYPE.BF16);
    const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
    assert.equal(view.getUint16(6, false), 0x0102);
    assert.equal(view.getUint16(8, false), 0x0304);
    assert.deepEqual(frame.subarray(10, 26), circuitId);
    assert.equal(view.getUint32(26, false), 0x11223344);
    assert.equal(view.getUint32(30, false), 2);
    assert.equal(view.getUint32(34, false), 2);
    assert.equal(view.getUint32(38, false), 3);
    assert.equal(view.getUint32(42, false), 8);

    // Deterministic cross-check against tf_act_v1.zig:
    // BF16(0.0)=0x0000, BF16(1.0)=0x3f80, BF16(-1.0)=0xbf80, BF16(0.5)=0x3f00 (LE)
    assert.equal(Buffer.from(payload).toString('hex'), '0000803f80bf003f');
    const expectedDigest = new Uint8Array(
      createHash('sha256').update(frame.subarray(0, 46)).update(treeMask).update(payload).digest(),
    );
    assert.deepEqual(frame.subarray(46, 78), expectedDigest);

    const decoded = decodeActivationFrame(frame);
    assert.equal(decoded.version, 1);
    assert.equal(decoded.stageFrom, 0x0102);
    assert.equal(decoded.stageTo, 0x0304);
    assert.equal(decoded.posOffset, 0x11223344);
    assert.equal(decoded.seqLen, 2);
    assert.equal(decoded.dModel, 2);
    assert.equal(decoded.dtype, TF_ACT_DTYPE.BF16);
    assert.deepEqual(decoded.circuitId, circuitId);
    assert.deepEqual(decoded.treeMask, treeMask);
    assert.deepEqual(decoded.payload, payload);
    assert.deepEqual(dequantizeFramePayload(decoded), vals);
  });

  it('round-trips INT8_BLK64 across full, partial, and zero blocks with symmetric roundHalfAway', () => {
    assert.equal(roundHalfAway(0.5), 1);
    assert.equal(roundHalfAway(-0.5), -1);
    assert.equal(roundHalfAway(1.5), 2);
    assert.equal(roundHalfAway(-1.5), -2);
    assert.equal(roundHalfAway(200), 127);
    assert.equal(roundHalfAway(-200), -127);

    // 70 elements = 1 full block (68B) + 1 partial block of 6 elements (10B) = 78B
    assert.equal(expectedPayloadBytes(7, 10, TF_ACT_DTYPE.INT8_BLK64), 78);
    const input = new Float32Array(70);
    for (let i = 0; i < 64; i++) input[i] = (i - 32) * 0.25;
    for (let i = 64; i < 70; i++) input[i] = 0; // zero block

    const packed = quantizeInt8Blk64(input);
    assert.equal(packed.length, 78);
    // Zero block has scale 0 and zeroed quants
    const view = new DataView(packed.buffer);
    assert.equal(view.getFloat32(68, true), 0);
    assert.deepEqual(packed.subarray(72, 78), new Uint8Array(6));

    const frame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(0x5a),
      stageFrom: 0,
      stageTo: 1,
      posOffset: 12,
      seqLen: 7,
      dModel: 10,
      dtype: TF_ACT_DTYPE.INT8_BLK64,
      payload: packed,
    });
    const decoded = decodeActivationFrame(frame);
    const recovered = dequantizeFramePayload(decoded);
    assert.equal(recovered.length, 70);
    for (let i = 0; i < 64; i++) {
      assert.ok(Math.abs(recovered[i]! - input[i]!) < 0.08, `mismatch at ${i}`);
    }
    for (let i = 64; i < 70; i++) assert.equal(recovered[i], 0);

    // ±FLT_MAX round-trips cleanly without overflowing 127 * scale to Infinity
    const fltMax = 3.4028234663852886e+38;
    const extInput = new Float32Array([fltMax, -fltMax, 0, fltMax * 0.5]);
    const extPacked = quantizeInt8Blk64(extInput);
    const extRec = dequantizeInt8Blk64(extPacked, 4);
    assert.ok(extRec.every((v) => Number.isFinite(v)));
    assert.ok(extRec[0]! > 3.39e+38);
    assert.ok(extRec[1]! < -3.39e+38);
    assert.equal(extRec[2], 0);
  });

  it('implements BF16 round-to-nearest-even and finite max clamping matching tf_act_v1.zig', () => {
    // 1.0 + 2^-8 = 0x3f808000 (exact halfway, LSB=0 -> rounds to even 0x3f80)
    // 1.0 + 3*2^-8 = 0x3f818000 (exact halfway, LSB=1 -> rounds to even 0x3f82)
    const scratch = new DataView(new ArrayBuffer(4));
    const fromBits = (bits: number): number => {
      scratch.setUint32(0, bits >>> 0, true);
      return scratch.getFloat32(0, true);
    };
    const vals = new Float32Array([
      fromBits(0x3f808000),
      fromBits(0x3f818000),
      fromBits(0x7f7fffff), // FLT_MAX -> clamps to 0x7f7f instead of +Inf (0x7f80)
      fromBits(0xff7fffff), // -FLT_MAX -> clamps to 0xff7f instead of -Inf (0xff80)
    ]);
    const enc = encodeBf16(vals);
    const view = new DataView(enc.buffer);
    assert.equal(view.getUint16(0, true), 0x3f80);
    assert.equal(view.getUint16(2, true), 0x3f82);
    assert.equal(view.getUint16(4, true), 0x7f7f);
    assert.equal(view.getUint16(6, true), 0xff7f);
    const dec = decodeBf16(enc, 4);
    assert.ok(dec.every((v) => Number.isFinite(v)));

    // Golden byte-for-byte parity vector from tf_act_v1.zig wire spec
    const fltMax = fromBits(0x7f7fffff);
    const bfGolden = encodeBf16([1.5, -2.25, fltMax, -fltMax]);
    assert.equal(Buffer.from(bfGolden).toString('hex'), 'c03f10c07f7f7fff');
  });

  it('matches exact deterministic INT8_BLK64 frame byte vector from tf_act_v1.zig', () => {
    const circuitId = Uint8Array.from([
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
      0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ]);
    const vals = new Float32Array([1.5, -2.25, 0.0, 0.5]);
    const payload = quantizeInt8Blk64(vals);
    assert.equal(Buffer.from(payload).toString('hex'), '4522913c5581001c');
    const wire = encodeActivationFrame({
      circuitId,
      stageFrom: 0,
      stageTo: 1,
      posOffset: 12,
      seqLen: 2,
      dModel: 2,
      dtype: TF_ACT_DTYPE.INT8_BLK64,
      treeMask: Uint8Array.from([0xde, 0xad, 0xbe, 0xef]),
      payload,
    });
    assert.equal(
      Buffer.from(wire).toString('hex'),
      '5446414301010000000100112233445566778899aabbccddeeff0000000c00000002000000020000000400000008fc7cd7defd77aa10577174371947db0a6092ebb452c00852b2c1b2bbe7cb4f95deadbeef4522913c5581001c',
    );
  });

  it('rejects tampered frames, trailing bytes, non-finite inputs, bad scales, and oversizes', () => {
    const payload = encodeBf16([1.5, -2.5]);
    const valid = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(7),
      stageFrom: 1,
      stageTo: 2,
      posOffset: 0,
      seqLen: 1,
      dModel: 2,
      dtype: TF_ACT_DTYPE.BF16,
      payload,
    });

    // Flip 1 bit in payload -> ChecksumMismatch
    const tampered = valid.slice();
    tampered[tampered.length - 1]! ^= 0x01;
    assert.throws(() => decodeActivationFrame(tampered), (e: unknown) => e instanceof TfActError && e.code === 'ChecksumMismatch');

    // Flip 1 bit in header -> ChecksumMismatch
    const headerTampered = valid.slice();
    headerTampered[7]! ^= 0x01;
    assert.throws(() => decodeActivationFrame(headerTampered), (e: unknown) => e instanceof TfActError && e.code === 'ChecksumMismatch');

    // Trailing garbage -> TruncatedOrTrailing
    const trailing = new Uint8Array(valid.length + 1);
    trailing.set(valid);
    assert.throws(() => decodeActivationFrame(trailing), (e: unknown) => e instanceof TfActError && e.code === 'TruncatedOrTrailing');

    // Truncated -> TruncatedOrTrailing
    assert.throws(() => decodeActivationFrame(valid.subarray(0, valid.length - 1)), (e: unknown) => e instanceof TfActError && e.code === 'TruncatedOrTrailing');

    // Wrong magic / version / dtype
    const badMagic = valid.slice();
    badMagic[0] = 0x00;
    assert.throws(() => decodeActivationFrame(badMagic), (e: unknown) => e instanceof TfActError && e.code === 'InvalidMagic');
    const badVer = valid.slice();
    badVer[4] = 2;
    assert.throws(() => decodeActivationFrame(badVer), (e: unknown) => e instanceof TfActError && e.code === 'UnsupportedVersion');
    const badDtype = valid.slice();
    badDtype[5] = 9;
    assert.throws(() => decodeActivationFrame(badDtype), (e: unknown) => e instanceof TfActError && e.code === 'UnknownDtype');

    // Non-finite quant/encode/decode
    assert.throws(() => quantizeInt8Blk64([Number.NaN]), (e: unknown) => e instanceof TfActError && e.code === 'NonFiniteValue');
    assert.throws(() => quantizeInt8Blk64([Infinity]), (e: unknown) => e instanceof TfActError && e.code === 'NonFiniteValue');
    assert.throws(() => encodeBf16([Number.NaN]), (e: unknown) => e instanceof TfActError && e.code === 'NonFiniteValue');
    assert.throws(() => encodeBf16([-Infinity]), (e: unknown) => e instanceof TfActError && e.code === 'NonFiniteValue');
    // BF16 Inf/NaN decode rejected
    assert.throws(() => decodeBf16(Uint8Array.from([0x80, 0x7f])), (e: unknown) => e instanceof TfActError && e.code === 'NonFiniteValue');
    assert.throws(() => decodeBf16(Uint8Array.from([0x01])), (e: unknown) => e instanceof TfActError && e.code === 'OddBf16Length');

    // Negative scale & truncated INT8 block
    const negScale = new Uint8Array(5);
    new DataView(negScale.buffer).setFloat32(0, -1.0, true);
    assert.throws(() => dequantizeInt8Blk64(negScale), (e: unknown) => e instanceof TfActError && e.code === 'InvalidScale');
    assert.throws(() => dequantizeInt8Blk64(new Uint8Array(4)), (e: unknown) => e instanceof TfActError && e.code === 'TruncatedBlock');

    // Oversize tree_mask and oversize frame
    assert.throws(
      () => encodeActivationFrame({
        circuitId: new Uint8Array(16),
        stageFrom: 0,
        stageTo: 1,
        posOffset: 0,
        seqLen: 1,
        dModel: 2,
        dtype: TF_ACT_DTYPE.BF16,
        treeMask: new Uint8Array(TF_ACT_MAX_TREE_MASK_BYTES + 1),
        payload,
      }),
      (e: unknown) => e instanceof TfActError && e.code === 'InvalidTreeMaskLength',
    );
    assert.throws(
      () => decodeActivationFrame(new Uint8Array(TF_ACT_MAX_FRAME_BYTES + 1)),
      (e: unknown) => e instanceof TfActError && e.code === 'InvalidFrameSize',
    );
  });
});
