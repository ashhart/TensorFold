import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  D_MODEL, MAX_ITERATIONS, MAX_TREE_MASK_BYTES, MAX_WARMUP, SPEC_K,
  decodeTfActFrame, dequantizeInt8Blk64, encodeTfActFrame, expectedPayloadBytes,
  quantizationError, quantizeInt8Blk64, renderMarkdownReport, runBenchmarks,
} from './antseed_swarm_bench.mjs';

const SCRIPT = fileURLToPath(new URL('./antseed_swarm_bench.mjs', import.meta.url));
const EM_DASH_RE = /\u2014|&(?:mdash|#0*8212|#[xX]0*2014);/;
const SLOP_WORDS_RE = /\b(?:robust|comprehensive|seamless|seamlessly|leverage|utilize|crucial|pivotal|vital|showcase|highlight|streamline|furthermore|moreover|additionally)\b/i;

function assertAllFiniteNumbers(obj, path = 'root') {
  for (const [k, v] of Object.entries(obj)) {
    const p = `${path}.${k}`;
    assert.notEqual(v, null, `${p} must not be null`);
    if (typeof v === 'number') assert.ok(Number.isFinite(v), `${p} must be finite, got ${v}`);
    else if (typeof v === 'object' && !Array.isArray(v)) assertAllFiniteNumbers(v, p);
  }
}

test('runBenchmarks executes all real microbenchmarks with exact TF-ACT/v1 ratios and accuracy', () => {
  const report = runBenchmarks({ iterations: 5, warmup: 1 });
  assert.equal(report.schema, 1);
  assert.equal(report.host.iterations, 5);
  assert.equal(report.host.warmup, 1);

  const { e2eV4, tfActV1, witnessReceipt } = report.measured;
  assert.ok(e2eV4.handshakeUs > 0 && Number.isFinite(e2eV4.handshakeUs));
  assert.equal(e2eV4.promptBytes, 4096);
  assert.ok(e2eV4.promptEncMBs > 0 && e2eV4.promptEncUs > 0);
  assert.equal(e2eV4.sseChunkBytes, 256);
  assert.ok(e2eV4.sseChunkSealOpenUs > 0);

  assert.equal(tfActV1.dModel, 7168);
  assert.equal(tfActV1.speculativeK, 8);
  assert.deepEqual(tfActV1.bytesPerToken, { INT8_BLK64: 7616, BF16: 14336, FP32: 28672 });
  assert.deepEqual(tfActV1.compressionRatio, { vsFp32: 3.76, vsBf16: 1.88 });
  assert.equal(tfActV1.waveFrameBytes, 78 + 8 + 8 * 7616);
  assert.ok(tfActV1.waveRoundTripMs > 0 && tfActV1.tokenCeilingTokPerSec > 0);
  assert.ok(tfActV1.cosineSimilarity > 0.999 && tfActV1.cosineSimilarity <= 1.0);
  assert.ok(tfActV1.maxAbsError > 0 && tfActV1.maxAbsError < 0.05);

  assert.equal(witnessReceipt.signatureBytes, 64);
  assert.ok(witnessReceipt.signUs > 0 && witnessReceipt.verifyUs > 0);
  assert.ok(witnessReceipt.signReceiptsPerSec > 0 && witnessReceipt.verifyReceiptsPerSec > 0);

  assert.equal(report.analyticalModel.isMeasured, false);
  assert.equal(report.analyticalModel.rows.length, 7);
});

test('TF-ACT/v1 codec enforces exact byte counts, determinism, scale bounds, mask cap, and tamper failure', () => {
  assert.equal(expectedPayloadBytes(1, D_MODEL, 'INT8_BLK64'), 7616);
  assert.equal(expectedPayloadBytes(1, D_MODEL, 'BF16'), 14336);
  assert.equal(expectedPayloadBytes(1, D_MODEL, 'FP32'), 28672);
  assert.equal(expectedPayloadBytes(SPEC_K, D_MODEL, 'INT8_BLK64'), 60928);

  const vec = new Float32Array(128);
  for (let i = 0; i < vec.length; i += 1) vec[i] = Math.fround(Math.sin(i * 0.37) * 2.5);
  const frame = encodeTfActFrame(vec, 2, 64, Buffer.alloc(16, 1), Uint8Array.from([1, 3]));
  const recon = decodeTfActFrame(frame);
  assert.ok(quantizationError(vec, recon).cosineSimilarity > 0.999);

  const tampered = Uint8Array.from(frame);
  tampered[tampered.length - 1] ^= 0xff;
  assert.throws(() => decodeTfActFrame(tampered), /sha256 mismatch/);

  const badMagic = Uint8Array.from(frame);
  badMagic[0] = 0x00;
  assert.throws(() => decodeTfActFrame(badMagic), /invalid TF-ACT\/v1 header/);
  assert.throws(() => decodeTfActFrame(frame.subarray(0, frame.length - 1)), /length mismatch/);

  // Reject treeMask exceeding 65536 B on both encode and decode.
  const oversizeFrame = new Uint8Array(78 + MAX_TREE_MASK_BYTES + 1 + 68);
  oversizeFrame.set(Uint8Array.from([0x54, 0x46, 0x41, 0x43]), 0);
  oversizeFrame[4] = 1;
  oversizeFrame[5] = 1;
  const ov = new DataView(oversizeFrame.buffer);
  ov.setUint32(30, 1, false);
  ov.setUint32(34, 64, false);
  ov.setUint32(38, MAX_TREE_MASK_BYTES + 1, false);
  ov.setUint32(42, 68, false);
  assert.throws(() => decodeTfActFrame(oversizeFrame), /treeMask exceeds 65536 B/);
  assert.throws(() => encodeTfActFrame(new Float32Array(64), 1, 64, Buffer.alloc(16), new Uint8Array(MAX_TREE_MASK_BYTES + 1)), /treeMask exceeds 65536 B/);

  // Reject negative, NaN, Infinity scales and overflowing q * scale products.
  for (const badScale of [-1.0, Number.NaN, Number.POSITIVE_INFINITY]) {
    const blk = new Uint8Array(68);
    new DataView(blk.buffer).setFloat32(0, badScale, true);
    assert.throws(() => dequantizeInt8Blk64(blk, 64), /invalid INT8_BLK64 scale/);
  }
  const overflowBlk = new Uint8Array(68);
  const obv = new DataView(overflowBlk.buffer);
  obv.setFloat32(0, 3.4e38, true);
  obv.setInt8(4, 127);
  assert.throws(() => dequantizeInt8Blk64(overflowBlk, 64), /non-finite dequantized/);
  assert.throws(() => quantizeInt8Blk64(Float32Array.from([Number.NaN])), /non-finite activation/);

  const r1 = runBenchmarks({ iterations: 2, warmup: 0 });
  const r2 = runBenchmarks({ iterations: 2, warmup: 0 });
  assert.equal(r1.measured.tfActV1.cosineSimilarity, r2.measured.tfActV1.cosineSimilarity);
  assert.equal(r1.measured.tfActV1.maxAbsError, r2.measured.tfActV1.maxAbsError);
});

test('markdown and JSON outputs separate measured vs projected metrics with clean prose and finite 1-iter JSON', () => {
  const oneIter = runBenchmarks({ iterations: 1, warmup: 0 });
  const parsedOne = JSON.parse(JSON.stringify(oneIter));
  assertAllFiniteNumbers(parsedOne.measured, 'measured');

  const md = renderMarkdownReport(oneIter);
  assert.ok(md.includes('## Local measured microbenchmarks'));
  assert.ok(md.includes('## Analytical Model (not live remote hardware measurement)'));
  assert.ok(md.includes('not live remote hardware runs'));
  assert.ok(md.includes('Mac Studio'));
  assert.ok(md.includes('RTX 5090'));
  assert.ok(md.includes('DGX Spark'));
  assert.ok(md.includes('vulkan_tf'));
  assert.ok(md.includes('Petals'));
  assert.ok(md.includes('Centralized frontier API proxy'));
  assert.ok(!EM_DASH_RE.test(md), 'markdown report must not contain em dashes');
  assert.ok(!SLOP_WORDS_RE.test(md), 'markdown report must not contain slopchop stock words');

  const jsonOut = execFileSync(process.execPath, [SCRIPT, '--iterations', '1', '--json'], { encoding: 'utf8' });
  const parsed = JSON.parse(jsonOut);
  assert.equal(parsed.schema, 1);
  assert.equal(parsed.analyticalModel.isMeasured, false);
  assert.equal(parsed.measured.tfActV1.bytesPerToken.INT8_BLK64, 7616);
  assertAllFiniteNumbers(parsed.measured, 'cli.measured');

  const mdOut = execFileSync(process.execPath, [SCRIPT, '--iterations', '3', '--markdown'], { encoding: 'utf8' });
  assert.ok(!EM_DASH_RE.test(mdOut));
  assert.ok(mdOut.includes('7616 B'));
});

test('iteration, warmup bounds, and invalid CLI flags fail closed', () => {
  assert.throws(() => runBenchmarks({ iterations: 0 }), RangeError);
  assert.throws(() => runBenchmarks({ iterations: MAX_ITERATIONS + 1 }), RangeError);
  assert.throws(() => runBenchmarks({ iterations: 2.5 }), RangeError);
  for (const badWarmup of [Number.NaN, -1, 1.5, MAX_WARMUP + 1, Number.POSITIVE_INFINITY]) {
    assert.throws(() => runBenchmarks({ iterations: 2, warmup: badWarmup }), RangeError);
  }
  assert.throws(() => execFileSync(process.execPath, [SCRIPT, '--iterations', String(MAX_ITERATIONS + 1)], { stdio: 'pipe' }));
  assert.throws(() => execFileSync(process.execPath, [SCRIPT, '--bogus-flag'], { stdio: 'pipe' }));
});
