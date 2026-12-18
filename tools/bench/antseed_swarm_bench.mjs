#!/usr/bin/env node
import {
  createCipheriv, createDecipheriv, createHash, diffieHellman,
  generateKeyPairSync, hkdfSync, sign, timingSafeEqual, verify,
} from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';

export const DEFAULT_ITERATIONS = 50, MAX_ITERATIONS = 2000, MAX_WARMUP = 200, D_MODEL = 7168, SPEC_K = 8, MAX_TREE_MASK_BYTES = 65536;
const TF_ACT_MAGIC = Uint8Array.from([0x54, 0x46, 0x41, 0x43]);
const HEADER_BYTES = 78, DIGEST_OFFSET = 46, BLK_SIZE = 64, BLK_BYTES = 68;

function deterministicActivations(count, seed = 0x51a2b3c4) {
  let s = seed >>> 0;
  const rng = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) out[i] = Math.fround((rng() + rng() + rng() + rng() + rng() + rng() - 3.0) * 1.4142135);
  return out;
}

export function expectedPayloadBytes(seqLen, dModel, dtype) {
  const n = seqLen * dModel;
  if (!Number.isSafeInteger(n) || seqLen < 1 || dModel < 1) throw new RangeError('TF-ACT/v1 invalid tensor dimensions');
  if (dtype === 'FP32') return n * 4;
  if (dtype === 'BF16') return n * 2;
  if (dtype === 'INT8_BLK64') return Math.ceil(n / BLK_SIZE) * 4 + n;
  throw new RangeError(`unsupported dtype: ${dtype}`);
}

const roundHalfAway = (x) => { const r = Math.trunc(x + (x >= 0 ? 0.5 : -0.5)); return r === 0 ? 0 : r; };

export function quantizeInt8Blk64(f32) {
  const n = f32.length, blocks = Math.ceil(n / BLK_SIZE), out = new Uint8Array(blocks * 4 + n);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let b = 0; b < blocks; b += 1) {
    const start = b * BLK_SIZE, count = Math.min(BLK_SIZE, n - start), off = b * BLK_BYTES;
    let maxAbs = 0;
    for (let i = 0; i < count; i += 1) { const v = f32[start + i]; if (!Number.isFinite(v)) throw new RangeError('TF-ACT/v1 non-finite activation value'); maxAbs = Math.max(maxAbs, Math.abs(v)); }
    const scale = maxAbs === 0 ? 0 : Math.fround(maxAbs / 127);
    view.setFloat32(off, scale, true);
    if (scale > 0) for (let i = 0; i < count; i += 1) view.setInt8(off + 4 + i, Math.max(-127, Math.min(127, roundHalfAway(Math.fround(f32[start + i] / scale)))));
  }
  return out;
}

export function dequantizeInt8Blk64(packed, expectedElements) {
  const full = Math.floor(packed.length / BLK_BYTES), rem = packed.length % BLK_BYTES;
  if (rem > 0 && rem < 5) throw new RangeError('truncated INT8_BLK64 block');
  const n = full * BLK_SIZE + (rem > 0 ? rem - 4 : 0);
  if (n !== expectedElements) throw new RangeError(`element mismatch: ${n} != ${expectedElements}`);
  const out = new Float32Array(n), view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  for (let b = 0; b < full + (rem > 0 ? 1 : 0); b += 1) {
    const start = b * BLK_SIZE, count = Math.min(BLK_SIZE, n - start), off = b * BLK_BYTES, scale = view.getFloat32(off, true);
    if (!Number.isFinite(scale) || scale < 0) throw new RangeError('TF-ACT/v1 invalid INT8_BLK64 scale');
    for (let i = 0; i < count; i += 1) { const val = Math.fround(view.getInt8(off + 4 + i) * scale); if (!Number.isFinite(val)) throw new RangeError('TF-ACT/v1 non-finite dequantized INT8_BLK64 value'); out[start + i] = val; }
  }
  return out;
}

export function encodeTfActFrame(f32, seqLen, dModel, circuitId, treeMask) {
  if (treeMask.length > MAX_TREE_MASK_BYTES) throw new RangeError(`TF-ACT/v1 treeMask exceeds ${MAX_TREE_MASK_BYTES} B`);
  const payload = quantizeInt8Blk64(f32), out = new Uint8Array(HEADER_BYTES + treeMask.length + payload.length);
  const v = new DataView(out.buffer, out.byteOffset, out.byteLength);
  out.set(TF_ACT_MAGIC, 0); out[4] = 1; out[5] = 1;
  v.setUint16(6, 0, false); v.setUint16(8, 1, false); out.set(circuitId, 10);
  v.setUint32(26, 0, false); v.setUint32(30, seqLen, false); v.setUint32(34, dModel, false);
  v.setUint32(38, treeMask.length, false); v.setUint32(42, payload.length, false);
  out.set(treeMask, HEADER_BYTES); out.set(payload, HEADER_BYTES + treeMask.length);
  out.set(createHash('sha256').update(out.subarray(0, DIGEST_OFFSET)).update(out.subarray(HEADER_BYTES)).digest(), DIGEST_OFFSET);
  return out;
}

export function decodeTfActFrame(frame) {
  if (frame.length < HEADER_BYTES || !timingSafeEqual(frame.subarray(0, 4), TF_ACT_MAGIC) || frame[4] !== 1 || frame[5] !== 1) throw new Error('invalid TF-ACT/v1 header');
  const v = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const seqLen = v.getUint32(30, false), dModel = v.getUint32(34, false), maskLen = v.getUint32(38, false), payloadLen = v.getUint32(42, false);
  if (maskLen > MAX_TREE_MASK_BYTES) throw new RangeError(`TF-ACT/v1 treeMask exceeds ${MAX_TREE_MASK_BYTES} B`);
  if (payloadLen !== expectedPayloadBytes(seqLen, dModel, 'INT8_BLK64') || HEADER_BYTES + maskLen + payloadLen !== frame.length) throw new Error('TF-ACT/v1 length mismatch');
  const want = createHash('sha256').update(frame.subarray(0, DIGEST_OFFSET)).update(frame.subarray(HEADER_BYTES)).digest();
  if (!timingSafeEqual(frame.subarray(DIGEST_OFFSET, HEADER_BYTES), want)) throw new Error('TF-ACT/v1 sha256 mismatch');
  return dequantizeInt8Blk64(frame.subarray(HEADER_BYTES + maskLen), seqLen * dModel);
}

export function quantizationError(orig, recon) {
  let dot = 0, normA = 0, normB = 0, maxAbsError = 0, sqErr = 0;
  for (let i = 0; i < orig.length; i += 1) {
    const a = orig[i], b = recon[i], diff = Math.abs(a - b);
    dot += a * b; normA += a * a; normB += b * b; sqErr += diff * diff;
    if (diff > maxAbsError) maxAbsError = diff;
  }
  return { cosineSimilarity: dot / (Math.sqrt(normA) * Math.sqrt(normB)), maxAbsError, rmse: Math.sqrt(sqErr / orig.length) };
}

function timeLoop(warmup, iterations, fn) {
  for (let i = 0; i < warmup; i += 1) fn(i);
  const t0 = performance.now();
  for (let i = 0; i < iterations; i += 1) fn(i);
  return Math.max((performance.now() - t0) / iterations, 1e-6);
}

function benchE2eV4(warmup, iterations) {
  const worker = generateKeyPairSync('x25519'), wPubRaw = worker.publicKey.export({ type: 'spki', format: 'der' }).subarray(-32);
  const model = 'qwen3.8-27b', witness = createHash('sha256').update(`${model}|engine|binary|text|`).update(wPubRaw).digest('hex');
  const info = Buffer.from(`antseed-worker-e2e/v4|${model}|${witness}`);
  let lastOkm = Buffer.alloc(64);
  const hsMs = timeLoop(warmup, iterations, () => {
    const buyer = generateKeyPairSync('x25519'), epkRaw = buyer.publicKey.export({ type: 'spki', format: 'der' }).subarray(-32);
    const shared = diffieHellman({ privateKey: buyer.privateKey, publicKey: worker.publicKey });
    if (shared.every((b) => b === 0)) throw new Error('all-zero x25519 shared secret');
    lastOkm = Buffer.from(hkdfSync('sha256', shared, Buffer.concat([epkRaw, wPubRaw]), info, 64));
  });
  const reqKey = lastOkm.subarray(0, 32), respKey = lastOkm.subarray(32, 64);
  const prompt = Buffer.alloc(4096, 0x61), zeroNonce = Buffer.alloc(12);
  const reqAad = Buffer.from(`antseed-worker-e2e/v4|req|/v1/chat/completions|${model}|${witness}`);
  let sealed = Buffer.alloc(0);
  const promptMs = timeLoop(warmup, iterations, () => {
    const c = createCipheriv('aes-256-gcm', reqKey, zeroNonce).setAAD(reqAad);
    sealed = Buffer.concat([c.update(prompt), c.final(), c.getAuthTag()]);
  });
  const check = createDecipheriv('aes-256-gcm', reqKey, zeroNonce).setAAD(reqAad).setAuthTag(sealed.subarray(-16));
  if (!Buffer.concat([check.update(sealed.subarray(0, -16)), check.final()]).equals(prompt)) throw new Error('prompt verify mismatch');
  const streamKey = Buffer.from(hkdfSync('sha256', respKey, Buffer.alloc(16, 7), Buffer.from('antseed-worker-e2e/v4|resp-key'), 32));
  const chunk = Buffer.alloc(256, 0x78), seqNonce = Buffer.alloc(12);
  const sseMs = timeLoop(warmup, iterations, (i) => {
    seqNonce.writeUInt32BE(i >>> 0, 8);
    const aad = Buffer.from(`antseed-worker-e2e/v4|resp|200|${i}`), c = createCipheriv('aes-256-gcm', streamKey, seqNonce).setAAD(aad);
    const ct = Buffer.concat([c.update(chunk), c.final()]), d = createDecipheriv('aes-256-gcm', streamKey, seqNonce).setAAD(aad).setAuthTag(c.getAuthTag());
    if (!Buffer.concat([d.update(ct), d.final()]).equals(chunk)) throw new Error('sse decrypt mismatch');
  });
  return {
    handshakeUs: +(hsMs * 1000).toFixed(2), promptBytes: prompt.length, promptEncUs: +(promptMs * 1000).toFixed(2),
    promptEncMBs: +((prompt.length / 1048576) / (Math.max(promptMs, 1e-6) / 1000)).toFixed(1), sseChunkBytes: chunk.length, sseChunkSealOpenUs: +(sseMs * 1000).toFixed(2),
  };
}

function benchTfActV1(warmup, iterations) {
  const input = deterministicActivations(SPEC_K * D_MODEL), circuitId = Buffer.alloc(16, 0x42), treeMask = Uint8Array.from([1, 3, 7, 15, 31, 63, 127, 255]);
  let decoded = input, frameBytes = 0;
  const waveMs = timeLoop(warmup, iterations, () => {
    const frame = encodeTfActFrame(input, SPEC_K, D_MODEL, circuitId, treeMask);
    frameBytes = frame.length;
    decoded = decodeTfActFrame(frame);
  });
  const int8 = expectedPayloadBytes(1, D_MODEL, 'INT8_BLK64'), bf16 = expectedPayloadBytes(1, D_MODEL, 'BF16'), fp32 = expectedPayloadBytes(1, D_MODEL, 'FP32');
  const err = quantizationError(input, decoded);
  return {
    dModel: D_MODEL, speculativeK: SPEC_K, bytesPerToken: { INT8_BLK64: int8, BF16: bf16, FP32: fp32 },
    compressionRatio: { vsFp32: +(fp32 / int8).toFixed(2), vsBf16: +(bf16 / int8).toFixed(2) },
    waveFrameBytes: frameBytes, waveRoundTripMs: +waveMs.toFixed(3), tokenCeilingTokPerSec: +((SPEC_K * 1000) / Math.max(waveMs, 1e-6)).toFixed(0),
    cosineSimilarity: +err.cosineSimilarity.toFixed(6), maxAbsError: +err.maxAbsError.toFixed(5), rmse: +err.rmse.toFixed(5),
  };
}

function benchWitnessReceipt(warmup, iterations) {
  const { privateKey, publicKey } = generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
  const payload = Buffer.from(JSON.stringify({ path: 'qwen3.8-27b/cuda/pp4-stage3/tfq4/text', engine: 'a'.repeat(64), binary: 'b'.repeat(64), text: 'c'.repeat(64), epoch: 20440, nonce: 'bench-v1' }));
  let sig = Buffer.alloc(0);
  const signMs = timeLoop(warmup, iterations, () => { sig = sign('sha256', payload, { key: privateKey, dsaEncoding: 'ieee-p1363' }); });
  if (sig.length !== 64) throw new Error(`unexpected ieee-p1363 signature length: ${sig.length}`);
  const verifyMs = timeLoop(warmup, iterations, () => { if (!verify('sha256', payload, { key: publicKey, dsaEncoding: 'ieee-p1363' }, sig)) throw new Error('witness verify failed'); });
  return { signatureBytes: sig.length, signUs: +(signMs * 1000).toFixed(2), verifyUs: +(verifyMs * 1000).toFixed(2), signReceiptsPerSec: +(1000 / Math.max(signMs, 1e-6)).toFixed(0), verifyReceiptsPerSec: +(1000 / Math.max(verifyMs, 1e-6)).toFixed(0) };
}

const ANALYTICAL_ROWS = [
  ['Mac Studio M2/M3 Ultra (192 GB)', 'mlx_tf', '27B TFQ4 single node (800 GB/s)', '~42 tok/s', '~$0.15 (power @ $0.15/kWh)', 'Local RAM-only E2EE'],
  ['NVIDIA RTX 5090 (32 GB)', 'cuda', '27B TFQ4 single node (1.79 TB/s)', '~95 tok/s', '~$0.20 power / ~$1.60 cloud', 'Local RAM-only E2EE'],
  ['NVIDIA DGX Spark (128 GB)', 'cuda', '27B TFQ4 single node (273 GB/s)', '~15 tok/s', '~$0.47 (power @ $0.15/kWh)', 'Local RAM-only E2EE'],
  ['AMD RDNA / Intel Arc XPU (24-32 GB)', 'vulkan_tf', '27B TFQ4 single node (450-800 GB/s)', '~25-40 tok/s', '~$0.30 (power @ $0.15/kWh)', 'Local RAM-only E2EE'],
  ['4-stage Swarm (RTX 5090 + 2x Mac Studio + Spark)', 'cuda + mlx_tf', 'Frontier sharded, K=8 INT8_BLK64, 50 ms/hop', '~20.0 tok/s', '~$0.65 (4-node power + WAN)', 'Hop-encrypted TF-ACT/v1 + E2EE'],
  ['4-stage Petals baseline (1-token FP16)', 'fp16', 'Frontier sharded, K=1 FP16, 50 ms/hop', '~4.1 tok/s', '~$3.15 (4.9x slower WAN step)', 'Unencrypted inter-hop activations'],
  ['Centralized frontier API proxy', 'hosted', 'Remote closed datacenter API', '~60-90 tok/s', '$3.00-$15.00 output tokens', 'Provider reads plaintext prompts'],
].map(([config, backend, workload, throughput, estCostPer1MTok, privacy]) => ({ config, backend, workload, throughput, estCostPer1MTok, privacy }));

export function runBenchmarks({ iterations = DEFAULT_ITERATIONS, warmup = 5 } = {}) {
  if (!Number.isInteger(iterations) || iterations < 1 || iterations > MAX_ITERATIONS) throw new RangeError(`iterations must be an integer between 1 and ${MAX_ITERATIONS}`);
  if (!Number.isInteger(warmup) || warmup < 0 || warmup > MAX_WARMUP) throw new RangeError(`warmup must be an integer between 0 and ${MAX_WARMUP}`);
  return {
    schema: 1,
    host: { node: process.version, platform: process.platform, arch: process.arch, iterations, warmup },
    measured: { e2eV4: benchE2eV4(warmup, iterations), tfActV1: benchTfActV1(warmup, iterations), witnessReceipt: benchWitnessReceipt(warmup, iterations) },
    analyticalModel: {
      isMeasured: false,
      label: 'Analytical Model (not live remote hardware measurement)',
      assumptions: 'Single-node projections assume 85% memory bandwidth utilization on 27B TFQ4 (~16 GB weights) and $0.15/kWh electricity. Swarm projections assume 4 stages, 50 ms WAN RTT per hop, 5.2 accepted tokens per K=8 wave (~260 ms total wave), vs 1.0 token per ~245 ms step for Petals FP16.',
      rows: ANALYTICAL_ROWS,
    },
  };
}

export function renderMarkdownReport(report) {
  const { host, measured: m, analyticalModel: a } = report;
  const rows = a.rows.map((r) => `| ${r.config} | \`${r.backend}\` | ${r.workload} | ${r.throughput} | ${r.estCostPer1MTok} | ${r.privacy} |`).join('\n');
  return [
    '# Antseed swarm benchmark report', '',
    `Measured on Node ${host.node} (${host.platform}/${host.arch}) with ${host.iterations} timed iterations and ${host.warmup} warmup iterations.`, '',
    '## Local measured microbenchmarks', '', '| Benchmark | Metric | Measured value |', '|---|---|---|',
    `| \`antseed-worker-e2e/v4\` | X25519 + HKDF-SHA256 handshake | ${m.e2eV4.handshakeUs} us |`,
    `| \`antseed-worker-e2e/v4\` | 4 KiB prompt AES-256-GCM seal | ${m.e2eV4.promptEncMBs} MB/s (${m.e2eV4.promptEncUs} us) |`,
    `| \`antseed-worker-e2e/v4\` | 256 B SSE chunk seal and open | ${m.e2eV4.sseChunkSealOpenUs} us/chunk |`,
    `| \`TF-ACT/v1\` (\`d_model=${m.tfActV1.dModel}\`, \`K=${m.tfActV1.speculativeK}\`) | Payload bytes per token | INT8_BLK64 ${m.tfActV1.bytesPerToken.INT8_BLK64} B vs BF16 ${m.tfActV1.bytesPerToken.BF16} B vs FP32 ${m.tfActV1.bytesPerToken.FP32} B (${m.tfActV1.compressionRatio.vsFp32}x vs FP32, ${m.tfActV1.compressionRatio.vsBf16}x vs BF16) |`,
    `| \`TF-ACT/v1\` (\`d_model=${m.tfActV1.dModel}\`, \`K=${m.tfActV1.speculativeK}\`) | Encode, SHA-256, verify, decode (${m.tfActV1.waveFrameBytes} B wave) | ${m.tfActV1.waveRoundTripMs} ms/wave (${m.tfActV1.tokenCeilingTokPerSec} tok/s ceiling) |`,
    `| \`TF-ACT/v1\` (\`INT8_BLK64\`) | Reconstruction error | cosine ${m.tfActV1.cosineSimilarity}, max abs ${m.tfActV1.maxAbsError}, rmse ${m.tfActV1.rmse} |`,
    `| P-256 ECDSA (\`ieee-p1363\`, ${m.witnessReceipt.signatureBytes} B) | Witness sign / verify | ${m.witnessReceipt.signUs} us (${m.witnessReceipt.signReceiptsPerSec}/s) / ${m.witnessReceipt.verifyUs} us (${m.witnessReceipt.verifyReceiptsPerSec}/s) |`, '',
    `## ${a.label}`, '',
    'These numbers come from bandwidth and WAN latency formulas, not live remote hardware runs.', a.assumptions, '',
    '| Configuration | Backend | Workload and transport | Projected speed | Projected cost | Privacy boundary |', '|---|---|---|---|---|---|',
    rows, '',
  ].join('\n');
}

function parseCli(argv) {
  let format = 'markdown', iterations = DEFAULT_ITERATIONS;
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--json') format = 'json';
    else if (argv[i] === '--markdown') format = 'markdown';
    else if (argv[i] === '--iterations') {
      const raw = argv[++i];
      if (!raw || !/^\d+$/.test(raw)) throw new RangeError(`invalid --iterations value: ${raw}`);
      iterations = Number(raw);
    } else throw new RangeError(`unknown argument: ${argv[i]}`);
  }
  return { format, iterations };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const { format, iterations } = parseCli(process.argv.slice(2));
    const report = runBenchmarks({ iterations });
    process.stdout.write(format === 'json' ? `${JSON.stringify(report, null, 2)}\n` : renderMarkdownReport(report));
  } catch (err) {
    process.stderr.write(`ERROR: ${err.message}\n`);
    process.exit(1);
  }
}
