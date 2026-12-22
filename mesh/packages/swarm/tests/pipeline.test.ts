import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import type { AddressInfo } from 'node:net';
import {
  BlockedAddressError,
  TF_ACT_DTYPE,
  decodeActivationFrame,
  dequantizeFramePayload,
  encodeActivationFrame,
  encodeBf16,
  generateWitnessKeyPair,
  hashEmittedTokens,
  hashTopkLogits,
  quantizeInt8Blk64,
  signWitnessReceipt,
  verifyWitnessReceipt,
  ZERO_TOPK_HEX,
  type LogitEntry,
  type TensorFoldBackend,
  type WitnessKeyPair,
} from '@tensorfold/core';
import {
  ActivationRing,
  HttpStageTransport,
  StageHopError,
  SwarmPipelineCoordinator,
  SwarmPipelineError,
  SwarmRouter,
  buildHopWitnessFields,
  compareHopOutputs,
  compareTopkEntries,
  createReferenceStageExecutor,
  createSwarmHopHandler,
  encodeSwarmHopHeaderJson,
  parseStageStateHeader,
  resolvePipelineConfig,
  type HopResult,
  type StageTransport,
  type SwarmManifest,
  type SwarmPeerDescriptor,
} from '../src/index.js';

const D_MODEL = 64;
const WITNESS_DIGEST = 'e'.repeat(64);
const INSTANCE_HEX = 'd'.repeat(32);

function make3StageManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: 'Qwen/Qwen3-235B-A22B',
    modelCommitSha: 'f'.repeat(40),
    totalLayers: 96,
    dModel: D_MODEL,
    createdAtMs: 1_765_000_000_000,
    stages: [
      {
        stageIndex: 0, startLayer: 0, endLayer: 31, minVramMib: 24_000,
        preferredBackends: ['cuda'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: '1'.repeat(64),
      },
      {
        stageIndex: 1, startLayer: 32, endLayer: 63, minVramMib: 48_000,
        preferredBackends: ['mlx_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: '2'.repeat(64),
      },
      {
        stageIndex: 2, startLayer: 64, endLayer: 95, minVramMib: 24_000,
        preferredBackends: ['vulkan_tf', 'mlx_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: '3'.repeat(64),
      },
    ],
  };
}

interface MockWorkerNode {
  readonly peer: SwarmPeerDescriptor;
  readonly keyPair: WitnessKeyPair;
  readonly kvPosHistory: number[];
  readonly receivedDtypes: number[];
  killed?: boolean;
  draining503?: boolean;
  cheatOutput?: boolean;
  corruptWitness?: boolean;
}

function createWorkerNode(
  peerId: string,
  stageIndex: number,
  backend: TensorFoldBackend,
  region: string,
  rttMs: number,
  tokensPerSec: number,
  endpoint = `https://${peerId}.swarm.example:8443`,
): MockWorkerNode {
  const keyPair = generateWitnessKeyPair();
  return {
    keyPair,
    kvPosHistory: [],
    receivedDtypes: [],
    peer: {
      peerId,
      endpoint,
      backend,
      region,
      stageIndex,
      stageState: 'active',
      freeMemMib: 98_304,
      ecoMode: false,
      rttMs,
      witnessVerified: true,
      signingPubkeyHex: keyPair.publicKeyHex,
      tokensPerSec,
      lastSeenMs: Date.now(),
    },
  };
}

function executeStageCompute(
  worker: MockWorkerNode,
  encodedFrame: Uint8Array,
  promptTokens: number,
): HopResult {
  const decoded = decodeActivationFrame(encodedFrame);
  worker.kvPosHistory.push(decoded.posOffset);
  worker.receivedDtypes.push(decoded.dtype);

  const input = dequantizeFramePayload(decoded);
  const out = new Float32Array(input.length);
  const stageGain = 1 + (worker.peer.stageIndex + 1) * 0.05;
  const kvBias = worker.kvPosHistory.length * 0.01;
  for (let i = 0; i < input.length; i++) {
    out[i] = worker.cheatOutput
      ? -input[i]! * 4.5 + 3.0
      : Math.fround(input[i]! * stageGain + kvBias);
  }

  const outDtype = decoded.dtype;
  const payload = outDtype === TF_ACT_DTYPE.INT8_BLK64 ? quantizeInt8Blk64(out) : encodeBf16(out);
  const outFrame = encodeActivationFrame({
    circuitId: decoded.circuitId,
    stageFrom: worker.peer.stageIndex,
    stageTo: worker.peer.stageIndex + 1,
    posOffset: decoded.posOffset,
    seqLen: decoded.seqLen,
    dModel: decoded.dModel,
    dtype: outDtype,
    payload,
  });
  const outDecoded = decodeActivationFrame(outFrame);

  let emittedTokens: string[] | undefined;
  let topkLogits: LogitEntry[] | undefined;
  if (worker.peer.stageIndex === 2) {
    emittedTokens = Array.from({ length: decoded.seqLen }, (_, i) => `tok_${decoded.posOffset + i}`);
    topkLogits = worker.cheatOutput
      ? [{ tokenId: 101, logit: -9.5 }, { tokenId: 202, logit: 8.7 }]
      : [{ tokenId: 101, logit: 5.25 + kvBias }, { tokenId: 202, logit: 2.1 }];
  }

  const fields = {
    witnessHex: WITNESS_DIGEST,
    bindingHex: Buffer.from(outDecoded.frameSha256).toString('hex'),
    promptTokens,
    completionTokens: emittedTokens?.length ?? 0,
    topkLogitSha256: topkLogits ? hashTopkLogits([topkLogits]) : ZERO_TOPK_HEX,
    instanceHex: INSTANCE_HEX,
    epoch: 7,
    ...(emittedTokens !== undefined ? { emittedTokensSha256: hashEmittedTokens(emittedTokens) } : {}),
  };
  let sigHex = signWitnessReceipt(worker.keyPair, fields);
  if (worker.corruptWitness) {
    sigHex = (sigHex[0] === '0' ? '1' : '0') + sigHex.slice(1);
  }

  return {
    frame: outFrame,
    emittedTokens,
    topkLogits,
    witnessReceiptHex: sigHex,
    witnessDigestHex: WITNESS_DIGEST,
    instanceHex: INSTANCE_HEX,
    epoch: 7,
    promptTokens,
    completionTokens: emittedTokens?.length ?? 0,
  };
}

function makeInitialActivations(seqLen: number): Float32Array {
  const arr = new Float32Array(seqLen * D_MODEL);
  for (let i = 0; i < arr.length; i++) {
    arr[i] = Math.sin(i * 0.13) * 0.5 + 0.25;
  }
  return arr;
}

test('3-stage cross-timezone pipeline (London cuda -> NY mlx_tf -> Tokyo vulkan_tf) + live Stage 1 kill failover <500ms via RAM ring replay', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();

  const lonCuda = createWorkerNode('lon-rtx5090', 0, 'cuda', 'eu-london', 10, 140);
  const nyMacPrimary = createWorkerNode('ny-mac-primary', 1, 'mlx_tf', 'us-ny', 75, 110);
  const nyMacBackup = createWorkerNode('ny-mac-backup', 1, 'mlx_tf', 'us-ny', 82, 85);
  const tyoVulkan = createWorkerNode('tyo-vulkan', 2, 'vulkan_tf', 'ap-tokyo', 140, 80);

  for (const w of [lonCuda, nyMacPrimary, nyMacBackup, tyoVulkan]) {
    router.registerPeer(w.peer);
  }
  // Ensure primary is selected first
  for (let i = 0; i < 10; i++) {
    router.recordHopOutcome(nyMacPrimary.peer.peerId, { ok: true, hopMs: 20, tokensPerSec: 110 });
  }

  const workers = new Map<string, MockWorkerNode>([
    [lonCuda.peer.peerId, lonCuda],
    [nyMacPrimary.peer.peerId, nyMacPrimary],
    [nyMacBackup.peer.peerId, nyMacBackup],
    [tyoVulkan.peer.peerId, tyoVulkan],
  ]);

  let stage1Calls = 0;
  const transport: StageTransport = {
    async executeHop(peer, encodedFrame, _timeoutMs, signal) {
      const worker = workers.get(peer.peerId)!;
      if (peer.peerId === nyMacPrimary.peer.peerId) {
        stage1Calls += 1;
        // Kill Stage 1 primary mid-stream on Wave 1 (second call)!
        if (stage1Calls === 2) {
          return new Promise<HopResult>((_resolve, reject) => {
            signal?.addEventListener('abort', () => reject(new StageHopError('Timeout', 'killed')), { once: true });
          });
        }
      }
      return executeStageCompute(worker, encodedFrame, 4);
    },
  };

  const capturedBuffers: Uint8Array[] = [];
  const ringHolder: { ring?: ActivationRing } = {};
  const streamedTokens: string[] = [];

  const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
    hopTimeoutMs: 120,
    waveSize: 4,
    shadowSampleRate: 0,
    probeRate: 0,
    requireWitnessReceipts: true,
    onRingCreated(ring) {
      ringHolder.ring = ring;
    },
  });

  const result = await coordinator.execute({
    initialActivations: makeInitialActivations(4),
    promptTokens: 4,
    maxTokens: 10,
    onToken(tok) {
      streamedTokens.push(tok);
      // Capture live ring frames mid-stream before final zeroization
      if (ringHolder.ring && capturedBuffers.length === 0) {
        for (const entry of ringHolder.ring.peekAllFrames()) {
          capturedBuffers.push(entry.frame);
        }
      }
    },
  });

  // Stream completed seamlessly across 3 waves (4 prefill + 4 decode + 2 decode = 10 tokens)
  assert.equal(result.wavesExecuted, 3);
  assert.equal(result.tokens.length, 10);
  assert.deepEqual(streamedTokens, result.tokens);
  assert.equal(result.ringZeroized, true);

  // Verify WAN INT8_BLK64 selected on cross-timezone hops (London -> NY -> Tokyo), BF16 on local Stage 0
  assert.ok(lonCuda.receivedDtypes.every((d) => d === TF_ACT_DTYPE.BF16));
  assert.ok(nyMacBackup.receivedDtypes.every((d) => d === TF_ACT_DTYPE.INT8_BLK64));
  assert.ok(tyoVulkan.receivedDtypes.every((d) => d === TF_ACT_DTYPE.INT8_BLK64));

  // Verify P-256 witness receipts verified for every hop (including replay)
  assert.ok(result.witnessReceiptsVerified >= 9);

  // Verify mid-stream Stage 1 failover recovered in <500ms with exact Wave 0 KV replay!
  assert.equal(result.failovers.length, 1);
  const fo = result.failovers[0]!;
  assert.equal(fo.waveIndex, 1);
  assert.equal(fo.stageIndex, 1);
  assert.equal(fo.failedPeerId, 'ny-mac-primary');
  assert.equal(fo.replacementPeerId, 'ny-mac-backup');
  assert.equal(fo.replayedFrames, 1);
  assert.ok(fo.recoveryMs < 500, `Expected <500ms recovery, got ${fo.recoveryMs}ms`);
  assert.deepEqual(nyMacBackup.kvPosHistory, [0, 4, 8]);
  assert.deepEqual(result.activePeerIdsByStage, ['lon-rtx5090', 'ny-mac-backup', 'tyo-vulkan']);

  // Verify RAM activation ring was completely zeroized in place!
  assert.ok(ringHolder.ring !== undefined);
  assert.equal(ringHolder.ring?.isZeroized, true);
  assert.equal(ringHolder.ring?.totalBytes, 0);
  assert.ok(capturedBuffers.length > 0);
  for (const buf of capturedBuffers) {
    assert.ok(buf.every((b) => b === 0), 'Every buffered RAM frame byte must be zeroized to 0x00');
  }
});

test('shadow-replica verification with 3rd tie-breaker catches cheating primary, chokes permanently, and promotes honest shadow when abortOnShadowViolation=false', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();

  const s0 = createWorkerNode('s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1 = createWorkerNode('s1', 1, 'mlx_tf', 'us-ny', 70, 100);
  const s2Cheater = createWorkerNode('s2-cheater', 2, 'vulkan_tf', 'ap-tokyo', 100, 180);
  const s2Honest = createWorkerNode('s2-honest', 2, 'vulkan_tf', 'ap-tokyo', 120, 70);
  const s2TieBreaker = createWorkerNode('s2-tiebreaker', 2, 'vulkan_tf', 'ap-tokyo', 130, 65);
  s2Cheater.cheatOutput = true;

  for (const w of [s0, s1, s2Cheater, s2Honest, s2TieBreaker]) router.registerPeer(w.peer);
  for (let i = 0; i < 10; i++) {
    router.recordHopOutcome(s2Cheater.peer.peerId, { ok: true, hopMs: 15, tokensPerSec: 180 });
  }

  const map = new Map([
    [s0.peer.peerId, s0],
    [s1.peer.peerId, s1],
    [s2Cheater.peer.peerId, s2Cheater],
    [s2Honest.peer.peerId, s2Honest],
    [s2TieBreaker.peer.peerId, s2TieBreaker],
  ]);
  const transport: StageTransport = {
    async executeHop(peer, frame) {
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  };

  const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
    shadowSampleRate: 1.0,
    probeRate: 0,
    waveSize: 2,
    requireWitnessReceipts: true,
    abortOnShadowViolation: false,
  });

  const result = await coordinator.execute({
    initialActivations: makeInitialActivations(2),
    promptTokens: 2,
    maxTokens: 4,
  });

  assert.equal(result.shadowViolations.length, 1);
  assert.equal(result.shadowViolations[0]!.peerId, 's2-cheater');
  assert.equal(result.shadowViolations[0]!.shadowPeerId, 's2-honest');
  assert.equal(result.shadowViolations[0]!.tieBreakerPeerId, 's2-tiebreaker');
  assert.equal(result.shadowViolations[0]!.verdict, 'primary_faulty');
  assert.equal(router.getPeerScore('s2-cheater')?.choked, true);
  assert.equal(router.getPeerScore('s2-cheater')?.shadowStrikes, 1);
  assert.deepEqual(result.activePeerIdsByStage, ['s0', 's1', 's2-honest']);
  assert.equal(result.tokens.length, 4);
});

test('forged P-256 witness receipt immediately chokes peer and fails over to honest replica', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();

  const s0 = createWorkerNode('s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1Forger = createWorkerNode('s1-forger', 1, 'mlx_tf', 'us-ny', 50, 200);
  const s1Honest = createWorkerNode('s1-honest', 1, 'mlx_tf', 'us-ny', 70, 90);
  const s2 = createWorkerNode('s2', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);
  s1Forger.corruptWitness = true;

  for (const w of [s0, s1Forger, s1Honest, s2]) router.registerPeer(w.peer);
  const map = new Map([
    [s0.peer.peerId, s0], [s1Forger.peer.peerId, s1Forger], [s1Honest.peer.peerId, s1Honest], [s2.peer.peerId, s2],
  ]);
  const transport: StageTransport = {
    async executeHop(peer, frame) {
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  };

  const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
    shadowSampleRate: 0,
    probeRate: 0,
    requireWitnessReceipts: true,
  });
  const result = await coordinator.execute({
    initialActivations: makeInitialActivations(2),
    promptTokens: 2,
    maxTokens: 2,
  });

  assert.equal(router.getPeerScore('s1-forger')?.choked, true);
  assert.equal(router.getPeerScore('s1-forger')?.witnessStrikes, 1);
  assert.equal(result.failovers.length, 1);
  assert.equal(result.activePeerIdsByStage[1], 's1-honest');
});

test('ActivationRing enforces hard byte budget and zeroizes evicted frames immediately', () => {
  const ring = new ActivationRing({ maxFrames: 10, maxBytes: 256 });
  const raw1 = new Uint8Array(100).fill(0xab);
  const raw2 = new Uint8Array(100).fill(0xcd);
  const raw3 = new Uint8Array(100).fill(0xef);

  assert.equal(ring.push({ stageIndex: 1, waveIndex: 0, posOffset: 0, seqLen: 2 }, raw1), true);
  const firstBuffered = ring.peekStageFrames(1)[0]!.frame;
  assert.equal(firstBuffered[0], 0xab);

  assert.equal(ring.push({ stageIndex: 1, waveIndex: 1, posOffset: 2, seqLen: 2 }, raw2), true);
  assert.equal(ring.totalBytes, 200);

  // Pushing 3rd frame exceeds 256 bytes -> evicts & zeroizes 1st frame in place
  assert.equal(ring.push({ stageIndex: 1, waveIndex: 2, posOffset: 4, seqLen: 2 }, raw3), true);
  assert.equal(ring.evictedFrames, 1);
  assert.equal(ring.totalBytes, 200);
  assert.ok(firstBuffered.every((b) => b === 0));

  // Frame larger than maxBytes is cleanly rejected without exceeding ceiling
  assert.equal(ring.push({ stageIndex: 1, waveIndex: 3, posOffset: 6, seqLen: 2 }, new Uint8Array(300).fill(1)), false);
  assert.equal(ring.totalBytes, 200);

  const remaining = ring.peekAllFrames().map((e) => e.frame);
  ring.zeroize();
  assert.equal(ring.isZeroized, true);
  assert.equal(ring.totalBytes, 0);
  for (const buf of remaining) assert.ok(buf.every((b) => b === 0));
});

test('real loopback HttpStageTransport executes full 3-stage pipeline and blocks SSRF by default', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const nodesByPath = new Map<string, MockWorkerNode>();

  const server = http.createServer((req, res) => {
    const urlPath = req.url ?? '';
    const match = /^\/stage\/([0-2])\/v1\/swarm\/hop$/.exec(urlPath);
    if (!match || req.method !== 'POST') {
      res.writeHead(404).end();
      return;
    }
    const worker = nodesByPath.get(match[1]!)!;
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks);
      const hopRes = executeStageCompute(worker, new Uint8Array(body.buffer, body.byteOffset, body.byteLength), 3);
      const headers: Record<string, string> = {
        'content-type': 'application/octet-stream',
        'content-length': String(hopRes.frame.byteLength),
        'x-tf-witness-receipt': hopRes.witnessReceiptHex!,
        'x-tf-witness-digest': hopRes.witnessDigestHex!,
        'x-tf-witness-instance': hopRes.instanceHex!,
        'x-tf-witness-epoch': String(hopRes.epoch!),
        'x-tf-prompt-tokens': String(hopRes.promptTokens!),
        'x-tf-completion-tokens': String(hopRes.completionTokens!),
      };
      if (hopRes.emittedTokens) {
        headers['x-tf-emitted-tokens'] = encodeSwarmHopHeaderJson(hopRes.emittedTokens);
      }
      if (hopRes.topkLogits) {
        headers['x-tf-topk-logits'] = encodeSwarmHopHeaderJson(hopRes.topkLogits);
      }
      res.writeHead(200, headers);
      res.end(Buffer.from(hopRes.frame));
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  try {
    const s0 = createWorkerNode('http-s0', 0, 'cuda', 'eu-london', 10, 120, `http://127.0.0.1:${port}/stage/0`);
    const s1 = createWorkerNode('http-s1', 1, 'mlx_tf', 'us-ny', 75, 95, `http://127.0.0.1:${port}/stage/1`);
    const s2 = createWorkerNode('http-s2', 2, 'vulkan_tf', 'ap-tokyo', 140, 80, `http://127.0.0.1:${port}/stage/2`);
    nodesByPath.set('0', s0);
    nodesByPath.set('1', s1);
    nodesByPath.set('2', s2);
    for (const w of [s0, s1, s2]) router.registerPeer(w.peer);

    // SSRF fail-closed check: default HttpStageTransport rejects loopback/metadata private IPs
    const strictTransport = new HttpStageTransport();
    const dummyFrame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(1),
      stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.INT8_BLK64, payload: quantizeInt8Blk64(new Float32Array(D_MODEL)),
    });
    await assert.rejects(
      () => strictTransport.executeHop(s0.peer, dummyFrame, 500),
      BlockedAddressError,
    );
    await assert.rejects(
      () => strictTransport.executeHop({ ...s0.peer, endpoint: 'http://169.254.169.254' }, dummyFrame, 500),
      BlockedAddressError,
    );

    // Loopback enabled explicitly for local test server -> real end-to-end HTTP TF-ACT/v1 hops!
    const loopbackTransport = new HttpStageTransport({ allowPrivateAddresses: true });
    const coordinator = new SwarmPipelineCoordinator(manifest, router, loopbackTransport, {
      hopTimeoutMs: 500,
      waveSize: 3,
      shadowSampleRate: 0,
      probeRate: 0,
      requireWitnessReceipts: true,
    });
    const res = await coordinator.execute({
      initialActivations: makeInitialActivations(3),
      promptTokens: 3,
      maxTokens: 6,
    });
    assert.equal(res.wavesExecuted, 2);
    assert.equal(res.tokens.length, 6);
    assert.equal(res.witnessReceiptsVerified, 6);
    assert.equal(res.ringZeroized, true);

    // Verify caller AbortSignal cleanly aborts and still zeroizes ring
    const ac = new AbortController();
    ac.abort();
    const abortRingHolder: { ring?: ActivationRing } = {};
    const abortCoord = new SwarmPipelineCoordinator(manifest, router, loopbackTransport, {
      onRingCreated(r) { abortRingHolder.ring = r; },
    });
    await assert.rejects(
      () => abortCoord.execute({
        initialActivations: makeInitialActivations(3),
        promptTokens: 3,
        maxTokens: 3,
        signal: ac.signal,
      }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'Aborted',
    );
    assert.equal(abortRingHolder.ring?.isZeroized, true);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('HTTP 503 STAGE_DRAINING triggers graceful handoff with ring replay and HTTP 3xx redirects fail closed', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const nodesByPath = new Map<string, MockWorkerNode>();
  let s1PrimaryHits = 0;

  const server = http.createServer((req, res) => {
    const urlPath = req.url ?? '';
    if (urlPath === '/redirect/v1/swarm/hop') {
      res.writeHead(302, { location: 'http://127.0.0.1/stage/0/v1/swarm/hop' }).end();
      return;
    }
    const match = /^\/stage\/([a-z0-9-]+)\/v1\/swarm\/hop$/.exec(urlPath);
    if (!match || req.method !== 'POST') {
      res.writeHead(404).end();
      return;
    }
    const key = match[1]!;
    if (key === '1a') {
      s1PrimaryHits += 1;
      if (s1PrimaryHits === 2) {
        res.writeHead(503, { 'x-tf-stage-state': 'draining' }).end();
        return;
      }
    }
    const worker = nodesByPath.get(key)!;
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks);
      const hopRes = executeStageCompute(worker, new Uint8Array(body.buffer, body.byteOffset, body.byteLength), 2);
      const headers: Record<string, string> = {
        'content-type': 'application/octet-stream',
        'content-length': String(hopRes.frame.byteLength),
        'x-tf-witness-receipt': hopRes.witnessReceiptHex!,
        'x-tf-witness-digest': hopRes.witnessDigestHex!,
        'x-tf-witness-instance': hopRes.instanceHex!,
        'x-tf-witness-epoch': String(hopRes.epoch!),
        'x-tf-prompt-tokens': String(hopRes.promptTokens!),
        'x-tf-completion-tokens': String(hopRes.completionTokens!),
      };
      if (hopRes.emittedTokens) headers['x-tf-emitted-tokens'] = encodeSwarmHopHeaderJson(hopRes.emittedTokens);
      if (hopRes.topkLogits) headers['x-tf-topk-logits'] = encodeSwarmHopHeaderJson(hopRes.topkLogits);
      res.writeHead(200, headers).end(Buffer.from(hopRes.frame));
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  try {
    const s0 = createWorkerNode('h-s0', 0, 'cuda', 'eu-london', 10, 120, `http://127.0.0.1:${port}/stage/0`);
    const s1a = createWorkerNode('h-s1a', 1, 'mlx_tf', 'us-ny', 50, 140, `http://127.0.0.1:${port}/stage/1a`);
    const s1b = createWorkerNode('h-s1b', 1, 'mlx_tf', 'us-ny', 60, 90, `http://127.0.0.1:${port}/stage/1b`);
    const s2 = createWorkerNode('h-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80, `http://127.0.0.1:${port}/stage/2`);
    nodesByPath.set('0', s0);
    nodesByPath.set('1a', s1a);
    nodesByPath.set('1b', s1b);
    nodesByPath.set('2', s2);
    for (const w of [s0, s1a, s1b, s2]) router.registerPeer(w.peer);
    for (let i = 0; i < 8; i++) router.recordHopOutcome('h-s1a', { ok: true, hopMs: 15, tokensPerSec: 140 });

    const transport = new HttpStageTransport({ allowPrivateAddresses: true });

    // Redirect rejection check
    const dummyFrame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(2),
      stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(D_MODEL)),
    });
    await assert.rejects(
      () => transport.executeHop({ ...s0.peer, endpoint: `http://127.0.0.1:${port}/redirect` }, dummyFrame, 500),
      (err: unknown) => err instanceof StageHopError && err.code === 'RedirectNotAllowed',
    );

    const coord = new SwarmPipelineCoordinator(manifest, router, transport, {
      hopTimeoutMs: 500,
      waveSize: 2,
      shadowSampleRate: 0,
      probeRate: 0,
      requireWitnessReceipts: true,
    });
    const res = await coord.execute({
      initialActivations: makeInitialActivations(2),
      promptTokens: 2,
      maxTokens: 6,
    });

    assert.equal(res.failovers.length, 1);
    assert.equal(res.failovers[0]!.failedPeerId, 'h-s1a');
    assert.equal(res.failovers[0]!.replacementPeerId, 'h-s1b');
    assert.equal(res.failovers[0]!.replayedFrames, 1);
    assert.equal(router.getPeer('h-s1a')?.stageState, 'draining');
    assert.equal(res.tokens.length, 6);

    // Subsequent routes never pick draining peer h-s1a
    const nextRoute = router.selectRoute(manifest, { probeRate: 1.0 });
    assert.equal(nextRoute.hops[1]!.peer.peerId, 'h-s1b');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('pinned expectedWitnessDigestHex rejects validly signed receipt for wrong digest and chokes peer', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();

  const s0 = createWorkerNode('pin-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1WrongDigest = createWorkerNode('pin-s1-wrong', 1, 'mlx_tf', 'us-ny', 50, 200);
  const s1PinnedOk = createWorkerNode('pin-s1-ok', 1, 'mlx_tf', 'us-ny', 70, 90);
  const s2 = createWorkerNode('pin-s2', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);

  const wrongPinnedPeer: SwarmPeerDescriptor = {
    ...s1WrongDigest.peer,
    expectedWitnessDigestHex: 'f'.repeat(64), // mismatch: worker signs WITNESS_DIGEST ('e'.repeat(64))
  };
  const okPinnedPeer: SwarmPeerDescriptor = {
    ...s1PinnedOk.peer,
    expectedWitnessDigestHex: WITNESS_DIGEST,
  };

  for (const p of [s0.peer, wrongPinnedPeer, okPinnedPeer, s2.peer]) router.registerPeer(p);
  const map = new Map([
    [s0.peer.peerId, s0],
    [s1WrongDigest.peer.peerId, s1WrongDigest],
    [s1PinnedOk.peer.peerId, s1PinnedOk],
    [s2.peer.peerId, s2],
  ]);
  const transport: StageTransport = {
    async executeHop(peer, frame) {
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  };

  const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
    shadowSampleRate: 0,
    probeRate: 0,
    requireWitnessReceipts: true,
  });
  const result = await coordinator.execute({
    initialActivations: makeInitialActivations(2),
    promptTokens: 2,
    maxTokens: 2,
  });

  assert.equal(router.getPeerScore('pin-s1-wrong')?.choked, true);
  assert.equal(router.getPeerScore('pin-s1-wrong')?.witnessStrikes, 1);
  assert.equal(result.failovers.length, 1);
  assert.equal(result.activePeerIdsByStage[1], 'pin-s1-ok');
});

test('HttpStageTransport performs a single connect-time guarded DNS lookup (no redundant pre-connect lookup)', async () => {
  let lookupCalls = 0;
  const transport = new HttpStageTransport({
    lookup: async () => {
      lookupCalls += 1;
      return [{ address: '127.0.0.1', family: 4 }];
    },
  });
  const s0 = createWorkerNode('dns-s0', 0, 'cuda', 'eu-london', 10, 120, 'http://rebind.mesh.example:8443');
  const dummyFrame = encodeActivationFrame({
    circuitId: new Uint8Array(16).fill(3),
    stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 1, dModel: D_MODEL,
    dtype: TF_ACT_DTYPE.INT8_BLK64, payload: quantizeInt8Blk64(new Float32Array(D_MODEL)),
  });
  await assert.rejects(
    () => transport.executeHop(s0.peer, dummyFrame, 500),
    BlockedAddressError,
  );
  assert.equal(lookupCalls, 1);
});

test('P1-1: HttpStageTransport supports IPv6 literal http://[::1]:port without ENOTFOUND and disables globalAgent keep-alive across DNS rebind', async () => {
  const s0 = createWorkerNode('v6-s0', 0, 'cuda', 'eu-london', 1, 120);
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks);
      const hopRes = executeStageCompute(s0, new Uint8Array(body.buffer, body.byteOffset, body.byteLength), 1);
      res.writeHead(200, {
        'content-type': 'application/octet-stream',
        'content-length': String(hopRes.frame.byteLength),
        'x-tf-stage-state': 'active',
        connection: 'keep-alive',
      });
      res.end(Buffer.from(hopRes.frame));
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '::1', () => resolve()));
  const { port } = server.address() as AddressInfo;
  try {
    const frame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(9),
      stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(makeInitialActivations(1)),
    });
    const v6Peer: SwarmPeerDescriptor = { ...s0.peer, endpoint: `http://[::1]:${port}` };
    const transport = new HttpStageTransport({ allowPrivateAddresses: true });
    const res = await transport.executeHop(v6Peer, frame, 500);
    assert.equal(decodeActivationFrame(res.frame).stageTo, 1);
    assert.equal(res.stageState, 'active');

    // Verify default strict transport blocks IPv6 loopback and always re-runs DNS lookup per request (agent: false)
    let calls = 0;
    const strictTransport = new HttpStageTransport({
      lookup: async () => {
        calls += 1;
        return [{ address: '127.0.0.1', family: 4 }];
      },
    });
    await assert.rejects(() => strictTransport.executeHop(v6Peer, frame, 500), BlockedAddressError);
    await assert.rejects(() => strictTransport.executeHop({ ...s0.peer, endpoint: 'http://rebind2.mesh.example:8443' }, frame, 500), BlockedAddressError);
    await assert.rejects(() => strictTransport.executeHop({ ...s0.peer, endpoint: 'http://rebind2.mesh.example:8443' }, frame, 500), BlockedAddressError);
    assert.equal(calls, 2);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('P1-4: multi-replacement failover loop falls through 2nd bad peer to 3rd healthy replica and enforces maxFailoversPerCircuit', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('mf-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1a = createWorkerNode('mf-s1a', 1, 'mlx_tf', 'us-ny', 50, 150);
  const s1b = createWorkerNode('mf-s1b', 1, 'mlx_tf', 'us-ny', 55, 130);
  const s1c = createWorkerNode('mf-s1c', 1, 'mlx_tf', 'us-ny', 60, 110);
  const s2 = createWorkerNode('mf-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80);

  for (const w of [s0, s1a, s1b, s1c, s2]) router.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) {
    router.recordHopOutcome('mf-s1a', { ok: true, hopMs: 10, tokensPerSec: 150 });
    router.recordHopOutcome('mf-s1b', { ok: true, hopMs: 12, tokensPerSec: 130 });
  }
  const map = new Map([
    ['mf-s0', s0], ['mf-s1a', s1a], ['mf-s1b', s1b], ['mf-s1c', s1c], ['mf-s2', s2],
  ]);

  let s1aCalls = 0;
  const transport: StageTransport = {
    async executeHop(peer, frame) {
      if (peer.peerId === 'mf-s1a') {
        s1aCalls += 1;
        if (s1aCalls === 2) throw new StageHopError('RequestFailed', 'primary dead on wave 1');
      }
      if (peer.peerId === 'mf-s1b') {
        throw new StageHopError('RequestFailed', '2nd backup also dead');
      }
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  };

  const coord = new SwarmPipelineCoordinator(manifest, router, transport, {
    waveSize: 2, shadowSampleRate: 0, probeRate: 0, maxFailoversPerCircuit: 3, requireWitnessReceipts: true,
  });
  const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 6 });
  assert.equal(res.tokens.length, 6);
  assert.equal(res.activePeerIdsByStage[1], 'mf-s1c');
  assert.deepEqual(s1c.kvPosHistory, [0, 2, 4]);
  assert.equal(res.failovers.length, 1);
  assert.equal(res.failovers[0]!.replacementPeerId, 'mf-s1c');

  // Exhausting maxFailoversPerCircuit=1 when both primary and 1st replacement fail throws FailoverBudgetExhausted
  const r2 = new SwarmRouter();
  for (const w of [s0, s1a, s1b, s1c, s2]) r2.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) {
    r2.recordHopOutcome('mf-s1a', { ok: true, hopMs: 10, tokensPerSec: 150 });
    r2.recordHopOutcome('mf-s1b', { ok: true, hopMs: 12, tokensPerSec: 130 });
  }
  const failAllTransport: StageTransport = {
    async executeHop(peer, frame) {
      if (peer.peerId === 'mf-s1a' || peer.peerId === 'mf-s1b') throw new StageHopError('RequestFailed', 'down');
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  };
  const tightCoord = new SwarmPipelineCoordinator(manifest, r2, failAllTransport, {
    waveSize: 2, shadowSampleRate: 0, probeRate: 0, maxFailoversPerCircuit: 1,
  });
  await assert.rejects(
    () => tightCoord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 }),
    (err: unknown) => err instanceof SwarmPipelineError && err.code === 'FailoverBudgetExhausted',
  );
});

test('P1-5: truncated or rejected ActivationRing fails closed with ReplayHistoryUnavailable on cold failover', async () => {
  // Case A: frame evicted (ringMaxFrames = 2 -> wave 0 stage 1 frame evicted before wave 1 stage 1 fails)
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('tr-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1a = createWorkerNode('tr-s1a', 1, 'mlx_tf', 'us-ny', 50, 140);
  const s1b = createWorkerNode('tr-s1b', 1, 'mlx_tf', 'us-ny', 60, 90);
  const s2 = createWorkerNode('tr-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80);
  for (const w of [s0, s1a, s1b, s2]) router.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) router.recordHopOutcome('tr-s1a', { ok: true, hopMs: 10, tokensPerSec: 140 });
  const map = new Map([['tr-s0', s0], ['tr-s1a', s1a], ['tr-s1b', s1b], ['tr-s2', s2]]);

  let s1aHits = 0;
  const transport: StageTransport = {
    async executeHop(peer, frame) {
      if (peer.peerId === 'tr-s1a') {
        s1aHits += 1;
        if (s1aHits === 2) throw new StageHopError('RequestFailed', 'killed on wave 1');
      }
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  };

  let observedRing: ActivationRing | undefined;
  const evictedCoord = new SwarmPipelineCoordinator(manifest, router, transport, {
    waveSize: 2, shadowSampleRate: 0, probeRate: 0, ringMaxFrames: 2,
    onRingCreated(r) { observedRing = r; },
  });
  await assert.rejects(
    () => evictedCoord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 4 }),
    (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ReplayHistoryUnavailable',
  );
  assert.equal(observedRing?.truncated, true);
  assert.equal(observedRing?.isZeroized, true);
  assert.equal(s1b.kvPosHistory.length, 0, 'Cold backup must NEVER receive partial non-contiguous KV replay');

  // Case B: frame rejected because ringMaxBytes is smaller than single frame
  s1aHits = 0;
  const routerB = new SwarmRouter();
  for (const w of [s0, s1a, s1b, s2]) routerB.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) routerB.recordHopOutcome('tr-s1a', { ok: true, hopMs: 10, tokensPerSec: 140 });
  let rejectedRing: ActivationRing | undefined;
  const rejectedCoord = new SwarmPipelineCoordinator(manifest, routerB, transport, {
    waveSize: 2, shadowSampleRate: 0, probeRate: 0, ringMaxBytes: 32,
    onRingCreated(r) { rejectedRing = r; },
  });
  await assert.rejects(
    () => rejectedCoord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 4 }),
    (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ReplayHistoryUnavailable',
  );
  assert.equal(rejectedRing?.truncated, true);
  assert.ok((rejectedRing?.rejectedFrames ?? 0) >= 1);
  assert.equal(rejectedRing?.isZeroized, true);
});

test('P1-6: Byzantine shadow defaults, 3-way tie-breaker (malicious shadow + 3-way divergence), 2-party standoff, and witness-pinned enforcement', async () => {
  const manifest = make3StageManifest();

  // 1) Default abortOnShadowViolation=true aborts on confirmed 2-vs-1 primary fault & chokes primary
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('b1-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('b1-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Bad = createWorkerNode('b1-s2-bad', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2Sh = createWorkerNode('b1-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 90);
    const s2Tb = createWorkerNode('b1-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);
    s2Bad.cheatOutput = true;
    for (const w of [s0, s1, s2Bad, s2Sh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('b1-s2-bad', { ok: true, hopMs: 10, tokensPerSec: 200 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Bad.peer.peerId, s2Bad], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);
    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) { return executeStageCompute(map.get(peer.peerId)!, frame, 2); },
    }, { shadowSampleRate: 1.0, probeRate: 0, waveSize: 2 });
    await assert.rejects(
      () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ShadowViolation' && err.shadowViolation?.verdict === 'primary_faulty',
    );
    assert.equal(router.getPeerScore('b1-s2-bad')?.choked, true);
  }

  // 2) Malicious shadow (2-vs-1 against shadow): chokes shadow, keeps honest primary, succeeds!
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('b2-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('b2-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Pri = createWorkerNode('b2-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2MalSh = createWorkerNode('b2-s2-mal', 2, 'vulkan_tf', 'ap-tokyo', 100, 150);
    const s2Tb = createWorkerNode('b2-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);
    s2MalSh.cheatOutput = true;
    for (const w of [s0, s1, s2Pri, s2MalSh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) {
      router.recordHopOutcome('b2-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
      router.recordHopOutcome('b2-s2-mal', { ok: true, hopMs: 12, tokensPerSec: 150 });
    }
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri], [s2MalSh.peer.peerId, s2MalSh], [s2Tb.peer.peerId, s2Tb]]);
    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) { return executeStageCompute(map.get(peer.peerId)!, frame, 2); },
    }, { shadowSampleRate: 1.0, probeRate: 0, waveSize: 2 }); // default abortOnShadowViolation=true!
    const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.equal(router.getPeerScore('b2-s2-mal')?.choked, true);
    assert.equal(router.getPeerScore('b2-s2-pri')?.choked, false);
    assert.equal(res.activePeerIdsByStage[2], 'b2-s2-pri');
    assert.equal(res.shadowViolations[0]?.verdict, 'shadow_faulty');
  }

  // 3) 3-way divergence: all 3 disagree -> fails closed with ShadowVerificationFailed
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('b3-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('b3-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2a = createWorkerNode('b3-s2a', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2b = createWorkerNode('b3-s2b', 2, 'vulkan_tf', 'ap-tokyo', 100, 150);
    const s2c = createWorkerNode('b3-s2c', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);
    for (const w of [s0, s1, s2a, s2b, s2c]) router.registerPeer(w.peer);
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2a.peer.peerId, s2a], [s2b.peer.peerId, s2b], [s2c.peer.peerId, s2c]]);
    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const res = executeStageCompute(map.get(peer.peerId)!, frame, 2);
        if (peer.peerId === 'b3-s2b') {
          return { frame: res.frame, emittedTokens: res.emittedTokens, topkLogits: [{ tokenId: 101, logit: -20 }, { tokenId: 202, logit: 20 }] };
        }
        if (peer.peerId === 'b3-s2c') {
          return { frame: res.frame, emittedTokens: res.emittedTokens, topkLogits: [{ tokenId: 101, logit: 50 }, { tokenId: 202, logit: -50 }] };
        }
        return res;
      },
    }, { shadowSampleRate: 1.0, probeRate: 0, waveSize: 2, abortOnShadowViolation: false });
    await assert.rejects(
      () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ShadowVerificationFailed' && err.shadowViolation?.verdict === 'three_way_divergence',
    );
  }

  // 4) 2-party standoff without tie-breaker: fails closed and does NOT choke honest primary
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('b4-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('b4-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Pri = createWorkerNode('b4-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2Sh = createWorkerNode('b4-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 90);
    s2Sh.cheatOutput = true;
    for (const w of [s0, s1, s2Pri, s2Sh]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('b4-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri], [s2Sh.peer.peerId, s2Sh]]);
    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) { return executeStageCompute(map.get(peer.peerId)!, frame, 2); },
    }, { shadowSampleRate: 1.0, probeRate: 0, waveSize: 2, abortOnShadowViolation: false });
    await assert.rejects(
      () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ShadowVerificationFailed' && err.shadowViolation?.verdict === 'two_party_standoff',
    );
    assert.equal(router.getPeerScore('b4-s2-pri')?.choked, false, 'Unverified 2-party shadow must NOT choke honest primary');
  }

  // 5) Witness-pinned peer requires P-256 signature even when coordinator requireWitnessReceipts is omitted (false)
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('wp-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1Unsigned = createWorkerNode('wp-s1-unsigned', 1, 'mlx_tf', 'us-ny', 50, 200);
    const s1Ok = createWorkerNode('wp-s1-ok', 1, 'mlx_tf', 'us-ny', 70, 90);
    const s2 = createWorkerNode('wp-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80);
    const pinnedPem = s1Unsigned.keyPair.publicKey.export({ format: 'pem', type: 'spki' }) as string;
    router.registerPeer(s0.peer);
    router.registerPeer({ ...s1Unsigned.peer, expectedWitnessDigestHex: WITNESS_DIGEST, witnessPublicKeyPem: pinnedPem });
    router.registerPeer(s1Ok.peer);
    router.registerPeer(s2.peer);
    const map = new Map([[s0.peer.peerId, s0], [s1Unsigned.peer.peerId, s1Unsigned], [s1Ok.peer.peerId, s1Ok], [s2.peer.peerId, s2]]);
    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const res = executeStageCompute(map.get(peer.peerId)!, frame, 2);
        if (peer.peerId === 'wp-s1-unsigned') {
          return { frame: res.frame, witnessDigestHex: WITNESS_DIGEST }; // omits signature!
        }
        return res;
      },
    }, { shadowSampleRate: 0, probeRate: 0, waveSize: 2 }); // requireWitnessReceipts omitted!
    const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.equal(router.getPeerScore('wp-s1-unsigned')?.choked, true);
    assert.equal(res.activePeerIdsByStage[1], 'wp-s1-ok');
  }
});

test('P1-7: shadow-vs-failover peer race prevents concurrent requests to same peer + asyncShadowVerification runs non-blocking and drains cleanly', async () => {
  const manifest = make3StageManifest();

  // Part A: Shadow-vs-failover race avoidance
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('rc-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1Pri = createWorkerNode('rc-s1-pri', 1, 'mlx_tf', 'us-ny', 50, 200);
    const s1Sh = createWorkerNode('rc-s1-sh', 1, 'mlx_tf', 'us-ny', 55, 150);
    const s1Third = createWorkerNode('rc-s1-third', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2 = createWorkerNode('rc-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80);
    for (const w of [s0, s1Pri, s1Sh, s1Third, s2]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) {
      router.recordHopOutcome('rc-s1-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
      router.recordHopOutcome('rc-s1-sh', { ok: true, hopMs: 12, tokensPerSec: 150 });
    }
    const map = new Map([[s0.peer.peerId, s0], [s1Pri.peer.peerId, s1Pri], [s1Sh.peer.peerId, s1Sh], [s1Third.peer.peerId, s1Third], [s2.peer.peerId, s2]]);
    let activeOnShadow = 0;
    let maxConcurrentOnShadow = 0;
    const transport: StageTransport = {
      async executeHop(peer, frame, _t, signal) {
        if (peer.peerId === 'rc-s1-pri') {
          await new Promise((r) => setTimeout(r, 15));
          throw new StageHopError('RequestFailed', 'primary died while shadow active');
        }
        if (peer.peerId === 'rc-s1-sh') {
          activeOnShadow += 1;
          maxConcurrentOnShadow = Math.max(maxConcurrentOnShadow, activeOnShadow);
          try {
            await new Promise<void>((resolve, reject) => {
              const t = setTimeout(resolve, 60);
              signal?.addEventListener('abort', () => { clearTimeout(t); reject(new StageHopError('Aborted', 'aborted')); }, { once: true });
            });
            return executeStageCompute(s1Sh, frame, 2);
          } finally {
            activeOnShadow -= 1;
          }
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    };
    const coord = new SwarmPipelineCoordinator(manifest, router, transport, {
      shadowSampleRate: 1.0, probeRate: 0, waveSize: 2,
    });
    const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.equal(maxConcurrentOnShadow, 1);
    assert.equal(res.activePeerIdsByStage[1], 'rc-s1-third');
  }

  // Part B: asyncShadowVerification does not stall hot-path tokens and drains + checks violations before completion
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('as-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('as-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Pri = createWorkerNode('as-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2Sh = createWorkerNode('as-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 90);
    for (const w of [s0, s1, s2Pri, s2Sh]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('as-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri], [s2Sh.peer.peerId, s2Sh]]);

    const startMs = Date.now();
    let firstTokenElapsedMs = Infinity;
    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'as-s2-sh') {
          await new Promise((r) => setTimeout(r, 80));
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { shadowSampleRate: 1.0, probeRate: 0, waveSize: 2, asyncShadowVerification: true, maxInFlightShadows: 2 });

    const res = await coord.execute({
      initialActivations: makeInitialActivations(2),
      promptTokens: 2,
      maxTokens: 2,
      onToken() {
        if (firstTokenElapsedMs === Infinity) firstTokenElapsedMs = Date.now() - startMs;
      },
    });
    assert.ok(firstTokenElapsedMs < 60, `Expected hot-path token before 80ms shadow, got ${firstTokenElapsedMs}ms`);
    assert.equal(res.shadowChecksPassed, 1);
    assert.equal(res.ringZeroized, true);
  }
});

test('P2: authoritative token counts, deterministic (tokenId, logitBits) top-k sort, and defensive x-tf-stage-state header parsing', async () => {
  // 1) compareTopkEntries deterministic sort with duplicate tokenIds in reversed order
  const a = [
    { tokenId: 7, logit: 1.5 },
    { tokenId: 7, logit: -2.25 },
    { tokenId: 3, logit: 4.0 },
  ];
  const b = [
    { tokenId: 3, logit: 4.0 },
    { tokenId: 7, logit: -2.25 },
    { tokenId: 7, logit: 1.5 },
  ];
  const cmp = compareTopkEntries(a, b, 0.999, 0.001);
  assert.equal(cmp.passed, true);

  // 2) Defensive duplicate x-tf-stage-state header parsing
  assert.equal(parseStageStateHeader({ 'x-tf-stage-state': 'draining, draining' }), 'draining');
  assert.equal(parseStageStateHeader({ 'x-tf-stage-state': ['STAGE_ACTIVE', 'active'] }), 'active');
  assert.throws(
    () => parseStageStateHeader({ 'x-tf-stage-state': 'active, draining' }),
    (err: unknown) => err instanceof StageHopError && err.code === 'InvalidResponse',
  );
  assert.throws(
    () => parseStageStateHeader({ 'x-tf-stage-state': ['draining', 'paused'] }),
    (err: unknown) => err instanceof StageHopError && err.code === 'InvalidResponse',
  );
  assert.throws(
    () => parseStageStateHeader({ 'x-tf-stage-state': 'unknown_state' }),
    (err: unknown) => err instanceof StageHopError && err.code === 'InvalidResponse',
  );

  // 3) Peer lying about promptTokens (signing bogus token count) is rejected & choked!
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('tk-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1Liar = createWorkerNode('tk-s1-liar', 1, 'mlx_tf', 'us-ny', 50, 200);
  const s1Honest = createWorkerNode('tk-s1-honest', 1, 'mlx_tf', 'us-ny', 60, 100);
  const s2 = createWorkerNode('tk-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80);
  for (const w of [s0, s1Liar, s1Honest, s2]) router.registerPeer(w.peer);
  const map = new Map([[s0.peer.peerId, s0], [s1Liar.peer.peerId, s1Liar], [s1Honest.peer.peerId, s1Honest], [s2.peer.peerId, s2]]);
  const coord = new SwarmPipelineCoordinator(manifest, router, {
    async executeHop(peer, frame) {
      // s1-liar signs receipt claiming promptTokens=999 instead of coordinator's authoritative 2!
      const reportedPrompt = peer.peerId === 'tk-s1-liar' ? 999 : 2;
      return executeStageCompute(map.get(peer.peerId)!, frame, reportedPrompt);
    },
  }, { shadowSampleRate: 0, probeRate: 0, waveSize: 2, requireWitnessReceipts: true });
  const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
  assert.equal(router.getPeerScore('tk-s1-liar')?.choked, true);
  assert.equal(res.activePeerIdsByStage[1], 'tk-s1-honest');
});

function createDeferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => { resolve = r; });
  return { promise, resolve };
}

test('Audit 1 P1-1: async shadow promotion replays missed wave before running next wave, and fails over cleanly if replay fails or history evicted', async () => {
  const manifest = make3StageManifest();

  // Case A: Wave 0 async shadow promotes s2-sh after Wave 1 ran on s2-pri -> Wave 2 replays Wave 1 on s2-sh before running Wave 2
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('p11a-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('p11a-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Pri = createWorkerNode('p11a-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2Sh = createWorkerNode('p11a-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 120);
    const s2Tb = createWorkerNode('p11a-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);
    s2Pri.cheatOutput = true;
    for (const w of [s0, s1, s2Pri, s2Sh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) {
      router.recordHopOutcome('p11a-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
      router.recordHopOutcome('p11a-s2-sh', { ok: true, hopMs: 12, tokensPerSec: 120 });
    }
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);
    const releaseWave0Shadow = createDeferred();
    const wave0Promoted = createDeferred();
    let rngCalls = 0;

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'p11a-s2-sh' && decodeActivationFrame(frame).posOffset === 0) {
          await releaseWave0Shadow.promise;
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, {
      shadowSampleRate: 0.5,
      probeRate: 0,
      waveSize: 2,
      asyncShadowVerification: true,
      abortOnShadowViolation: false,
      rng: () => {
        // Sample ONLY stage 2 of wave 0 (3rd rng call: stage 0, 1, 2)
        rngCalls += 1;
        return rngCalls === 3 ? 0.1 : 0.9;
      },
    });

    const res = await coord.execute({
      initialActivations: makeInitialActivations(2),
      promptTokens: 2,
      maxTokens: 6,
      onEvent(ev) {
        if (ev.type === 'shadow_violation' && ev.detail.verdict === 'primary_faulty') wave0Promoted.resolve();
      },
      async onToken(_tok, meta) {
        // At end of Wave 1 (tokenIndex 3), release Wave 0 shadow and wait until s2-sh is promoted before Wave 2 starts!
        if (meta.waveIndex === 1 && meta.tokenIndex === 3) {
          releaseWave0Shadow.resolve();
          await wave0Promoted.promise;
          await new Promise((r) => setImmediate(r));
        }
      },
    });

    assert.equal(res.wavesExecuted, 3);
    assert.equal(res.tokens.length, 6);
    assert.equal(res.activePeerIdsByStage[2], 'p11a-s2-sh');
    assert.deepEqual(s2Sh.kvPosHistory, [0, 2, 4], 'Promoted async shadow must replay Wave 1 (pos 2) before executing Wave 2 (pos 4)');
  }

  // Case B: If promoted async shadow fails during Wave 1 replay on Wave 2, failover recovers cleanly to healthy backup
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('p11b-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('p11b-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Pri = createWorkerNode('p11b-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2Sh = createWorkerNode('p11b-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 140);
    const s2Tb = createWorkerNode('p11b-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 100);
    const s2Bak = createWorkerNode('p11b-s2-bak', 2, 'vulkan_tf', 'ap-tokyo', 115, 90);
    s2Pri.cheatOutput = true;
    for (const w of [s0, s1, s2Pri, s2Sh, s2Tb, s2Bak]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) {
      router.recordHopOutcome('p11b-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
      router.recordHopOutcome('p11b-s2-sh', { ok: true, hopMs: 12, tokensPerSec: 140 });
      router.recordHopOutcome('p11b-s2-tb', { ok: true, hopMs: 14, tokensPerSec: 100 });
    }
    const map = new Map([
      [s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri],
      [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb], [s2Bak.peer.peerId, s2Bak],
    ]);
    const releaseWave0Shadow = createDeferred();
    const wave0Promoted = createDeferred();
    let rngCalls = 0;

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const dec = decodeActivationFrame(frame);
        if (peer.peerId === 'p11b-s2-sh') {
          if (dec.posOffset === 0) await releaseWave0Shadow.promise;
          if (dec.posOffset === 2) throw new StageHopError('RequestFailed', 'promoted shadow died during Wave 1 replay');
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, {
      shadowSampleRate: 0.5,
      probeRate: 0,
      waveSize: 2,
      asyncShadowVerification: true,
      abortOnShadowViolation: false,
      rng: () => {
        rngCalls += 1;
        return rngCalls === 3 ? 0.1 : 0.9;
      },
    });

    const res = await coord.execute({
      initialActivations: makeInitialActivations(2),
      promptTokens: 2,
      maxTokens: 6,
      onEvent(ev) {
        if (ev.type === 'shadow_violation' && ev.detail.verdict === 'primary_faulty') wave0Promoted.resolve();
      },
      async onToken(_tok, meta) {
        if (meta.waveIndex === 1 && meta.tokenIndex === 3) {
          releaseWave0Shadow.resolve();
          await wave0Promoted.promise;
          await new Promise((r) => setImmediate(r));
        }
      },
    });

    assert.equal(res.failovers.length, 1);
    assert.equal(res.failovers[0]!.failedPeerId, 'p11b-s2-sh');
    assert.equal(res.activePeerIdsByStage[2], 'p11b-s2-tb');
    assert.deepEqual(s2Tb.kvPosHistory, [0, 2, 4]);
    assert.equal(res.tokens.length, 6);
  }

  // Case C: If Wave 1 history was evicted from ActivationRing, stale promoted shadow fails closed cleanly with ReplayHistoryUnavailable
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('p11c-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('p11c-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2Pri = createWorkerNode('p11c-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 200);
    const s2Sh = createWorkerNode('p11c-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 120);
    const s2Tb = createWorkerNode('p11c-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 80);
    s2Pri.cheatOutput = true;
    for (const w of [s0, s1, s2Pri, s2Sh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) {
      router.recordHopOutcome('p11c-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 200 });
      router.recordHopOutcome('p11c-s2-sh', { ok: true, hopMs: 12, tokensPerSec: 120 });
    }
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);
    const releaseWave0Shadow = createDeferred();
    const wave0Promoted = createDeferred();
    let rngCalls = 0;

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'p11c-s2-sh' && decodeActivationFrame(frame).posOffset === 0) {
          await releaseWave0Shadow.promise;
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, {
      shadowSampleRate: 0.5,
      probeRate: 0,
      waveSize: 2,
      ringMaxFrames: 2,
      asyncShadowVerification: true,
      abortOnShadowViolation: false,
      rng: () => {
        rngCalls += 1;
        return rngCalls === 3 ? 0.1 : 0.9;
      },
    });

    await assert.rejects(
      () => coord.execute({
        initialActivations: makeInitialActivations(2),
        promptTokens: 2,
        maxTokens: 6,
        onEvent(ev) {
          if (ev.type === 'shadow_violation' && ev.detail.verdict === 'primary_faulty') wave0Promoted.resolve();
        },
        async onToken(_tok, meta) {
          if (meta.waveIndex === 1 && meta.tokenIndex === 3) {
            releaseWave0Shadow.resolve();
            await wave0Promoted.promise;
            await new Promise((r) => setImmediate(r));
          }
        },
      }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ReplayHistoryUnavailable',
    );
  }
});

test('Audit 1 P1-2: peer registered in inFlightPeers before launchShadowHop so earlier wave tie-breaker never collides concurrently', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('p12-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1 = createWorkerNode('p12-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
  const s2Pri = createWorkerNode('p12-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 220);
  const s2Sh0 = createWorkerNode('p12-s2-sh0', 2, 'vulkan_tf', 'ap-tokyo', 95, 180);
  const s2Cand = createWorkerNode('p12-s2-cand', 2, 'vulkan_tf', 'ap-tokyo', 100, 140);
  const s2Tb = createWorkerNode('p12-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 90);
  s2Pri.cheatOutput = true;
  for (const w of [s0, s1, s2Pri, s2Sh0, s2Cand, s2Tb]) router.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) {
    router.recordHopOutcome('p12-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 220 });
    router.recordHopOutcome('p12-s2-sh0', { ok: true, hopMs: 11, tokensPerSec: 180 });
    router.recordHopOutcome('p12-s2-cand', { ok: true, hopMs: 12, tokensPerSec: 140 });
  }
  const map = new Map([
    [s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri],
    [s2Sh0.peer.peerId, s2Sh0], [s2Cand.peer.peerId, s2Cand], [s2Tb.peer.peerId, s2Tb],
  ]);

  const gateSh0 = createDeferred();
  const gatePri1 = createDeferred();
  const gateCand1 = createDeferred();
  const candEnteredWave1Shadow = createDeferred();
  const tb0Finished = createDeferred();

  let activeOnCand = 0;
  let maxConcurrentOnCand = 0;

  const coord = new SwarmPipelineCoordinator(manifest, router, {
    async executeHop(peer, frame) {
      const dec = decodeActivationFrame(frame);
      if (peer.peerId === 'p12-s2-sh0' && dec.posOffset === 0) {
        await gateSh0.promise;
      } else if (peer.peerId === 'p12-s2-pri' && dec.posOffset === 2) {
        await candEnteredWave1Shadow.promise;
        // Release Wave 0 shadow WHILE Wave 1 primary is still pending and Wave 1 launchShadowHop is active on s2-cand!
        gateSh0.resolve();
        await tb0Finished.promise;
        gateCand1.resolve();
        await gatePri1.promise;
      } else if (peer.peerId === 'p12-s2-cand') {
        activeOnCand += 1;
        maxConcurrentOnCand = Math.max(maxConcurrentOnCand, activeOnCand);
        try {
          candEnteredWave1Shadow.resolve();
          await gateCand1.promise;
          return executeStageCompute(s2Cand, frame, 2);
        } finally {
          activeOnCand -= 1;
        }
      } else if (peer.peerId === 'p12-s2-tb') {
        const res = executeStageCompute(s2Tb, frame, 2);
        gatePri1.resolve();
        return res;
      }
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  }, {
    shadowSampleRate: 1.0,
    probeRate: 0,
    waveSize: 2,
    asyncShadowVerification: true,
    abortOnShadowViolation: false,
  });

  const res = await coord.execute({
    initialActivations: makeInitialActivations(2),
    promptTokens: 2,
    maxTokens: 4,
    onEvent(ev) {
      if (ev.type === 'shadow_violation' && ev.detail.waveIndex === 0) tb0Finished.resolve();
    },
  });

  assert.equal(maxConcurrentOnCand, 1, 's2-cand must NEVER receive concurrent launchShadowHop and tie-breaker requests');
  const w0Violation = res.shadowViolations.find((v) => v.waveIndex === 0);
  assert.equal(w0Violation?.tieBreakerPeerId, 'p12-s2-tb');
});

test('Audit 1 P1-3: tryRunTieBreaker excludes peers synced at >= waveIndex and never regresses peerSyncedWave', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('p13-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1 = createWorkerNode('p13-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
  const s2Pri = createWorkerNode('p13-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 220);
  const s2Sh0 = createWorkerNode('p13-s2-sh0', 2, 'vulkan_tf', 'ap-tokyo', 95, 180);
  const s2Adv = createWorkerNode('p13-s2-adv', 2, 'vulkan_tf', 'ap-tokyo', 100, 150);
  const s2Cold = createWorkerNode('p13-s2-cold', 2, 'vulkan_tf', 'ap-tokyo', 115, 80);
  // Make s2Pri cheat ONLY on Wave 0 (posOffset 0) so Wave 1 shadow on s2Adv PASSES cleanly and releases s2Adv from inFlightPeers!
  for (const w of [s0, s1, s2Pri, s2Sh0, s2Adv, s2Cold]) router.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) {
    router.recordHopOutcome('p13-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 220 });
    router.recordHopOutcome('p13-s2-sh0', { ok: true, hopMs: 11, tokensPerSec: 180 });
    router.recordHopOutcome('p13-s2-adv', { ok: true, hopMs: 12, tokensPerSec: 150 });
  }
  const map = new Map([
    [s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri],
    [s2Sh0.peer.peerId, s2Sh0], [s2Adv.peer.peerId, s2Adv], [s2Cold.peer.peerId, s2Cold],
  ]);

  const gateSh0 = createDeferred();
  const advFinishedWave1 = createDeferred();

  const coord = new SwarmPipelineCoordinator(manifest, router, {
    async executeHop(peer, frame) {
      const dec = decodeActivationFrame(frame);
      if (peer.peerId === 'p13-s2-sh0' && dec.posOffset === 0) {
        await gateSh0.promise;
      }
      if (peer.peerId === 'p13-s2-pri') {
        s2Pri.cheatOutput = dec.posOffset === 0;
      }
      const res = executeStageCompute(map.get(peer.peerId)!, frame, 2);
      if (peer.peerId === 'p13-s2-adv' && dec.posOffset === 2) {
        setImmediate(() => advFinishedWave1.resolve());
      }
      return res;
    },
  }, {
    shadowSampleRate: 1.0,
    probeRate: 0,
    waveSize: 2,
    asyncShadowVerification: true,
    abortOnShadowViolation: false,
  });

  const res = await coord.execute({
    initialActivations: makeInitialActivations(2),
    promptTokens: 2,
    maxTokens: 4,
    async onToken(_tok, meta) {
      if (meta.waveIndex === 1 && meta.tokenIndex === 3) {
        // Wait until s2Adv finishes Wave 1 shadow and is removed from inFlightPeers (with peerSyncedWave = 1)
        await advFinishedWave1.promise;
        await new Promise((r) => setTimeout(r, 15));
        // Now release Wave 0's shadow so Wave 0 tie-breaker runs while s2Adv is idle at syncedWave=1
        gateSh0.resolve();
      }
    },
  });

  assert.deepEqual(s2Adv.kvPosHistory, [0, 2], 'Already-advanced peer (syncedWave=1) must NEVER be chosen for Wave 0 tie-breaker');
  const w0Violation = res.shadowViolations.find((v) => v.waveIndex === 0);
  assert.equal(w0Violation?.tieBreakerPeerId, 'p13-s2-cold');
  assert.deepEqual(s2Cold.kvPosHistory, [0]);
});

test('Audit 1 P3-2: failed pipeline aborts execute AbortController immediately and cancels in-flight tie-breaker before drain', async () => {
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('p32-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1 = createWorkerNode('p32-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
  const s2Pri = createWorkerNode('p32-s2-pri', 2, 'vulkan_tf', 'ap-tokyo', 90, 220);
  const s2Sh = createWorkerNode('p32-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 95, 160);
  const s2Tb = createWorkerNode('p32-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 100, 100);
  s2Pri.cheatOutput = true;
  for (const w of [s0, s1, s2Pri, s2Sh, s2Tb]) router.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) {
    router.recordHopOutcome('p32-s2-pri', { ok: true, hopMs: 10, tokensPerSec: 220 });
    router.recordHopOutcome('p32-s2-sh', { ok: true, hopMs: 12, tokensPerSec: 160 });
  }
  const map = new Map([
    [s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Pri.peer.peerId, s2Pri], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb],
  ]);

  const tbStarted = createDeferred();
  let tbAborted = false;

  const coord = new SwarmPipelineCoordinator(manifest, router, {
    async executeHop(peer, frame, _timeoutMs, signal) {
      const dec = decodeActivationFrame(frame);
      if (peer.peerId === 'p32-s2-tb') {
        tbStarted.resolve();
        return new Promise<HopResult>((_resolve, reject) => {
          signal?.addEventListener('abort', () => {
            tbAborted = true;
            reject(new StageHopError('Aborted', 'tie-breaker cancelled'));
          }, { once: true });
        });
      }
      if (peer.peerId === 'p32-s2-pri' && dec.posOffset === 2) {
        await tbStarted.promise;
        throw new StageHopError('RequestFailed', 'primary failed on wave 1');
      }
      return executeStageCompute(map.get(peer.peerId)!, frame, 2);
    },
  }, {
    hopTimeoutMs: 5000,
    shadowSampleRate: 1.0,
    probeRate: 0,
    waveSize: 2,
    maxFailoversPerCircuit: 0,
    asyncShadowVerification: true,
    abortOnShadowViolation: false,
  });

  const t0 = Date.now();
  await assert.rejects(
    () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 4 }),
    (err: unknown) => err instanceof SwarmPipelineError && err.code === 'FailoverBudgetExhausted',
  );
  const elapsedMs = Date.now() - t0;
  assert.equal(tbAborted, true, 'In-flight tie-breaker signal must be aborted immediately on pipeline failure');
  assert.ok(elapsedMs < 500, `Expected immediate abort (<500ms) instead of 5000ms hopTimeoutMs, took ${elapsedMs}ms`);
});

test('Opus 1 P1-1: compareHopOutputs catches swapped/missing emittedTokens and P-256 witness receipts bind emittedTokensSha256', async () => {
  // 1) compareHopOutputs catches swapped, length-mismatched, or one-sided emittedTokens even when activations & topkLogits match!
  const worker = createWorkerNode('p11-tok-w', 2, 'vulkan_tf', 'ap-tokyo', 100, 90);
  const inFrame = encodeActivationFrame({
    circuitId: new Uint8Array(16).fill(0x5a),
    stageFrom: 2, stageTo: 2, posOffset: 0, seqLen: 2, dModel: D_MODEL,
    dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(makeInitialActivations(2)),
  });
  const baseRes = executeStageCompute(worker, inFrame, 2);
  const baseDec = decodeActivationFrame(baseRes.frame);

  assert.equal(compareHopOutputs(baseDec, baseRes, baseDec, baseRes, 0.995, 0.15).passed, true);

  const swappedRes: HopResult = { ...baseRes, emittedTokens: ['evil_0', 'tok_1'] };
  const cmpSwapped = compareHopOutputs(baseDec, swappedRes, baseDec, baseRes, 0.995, 0.15);
  assert.equal(cmpSwapped.passed, false);
  assert.equal(cmpSwapped.reason, 'Shadow emitted token mismatch');

  const shortRes: HopResult = { ...baseRes, emittedTokens: ['tok_0'] };
  const cmpShort = compareHopOutputs(baseDec, baseRes, baseDec, shortRes, 0.995, 0.15);
  assert.equal(cmpShort.passed, false);
  assert.equal(cmpShort.reason, 'Shadow emitted token mismatch');

  const missingRes: HopResult = { ...baseRes, emittedTokens: undefined };
  const cmpMissing = compareHopOutputs(baseDec, baseRes, baseDec, missingRes, 0.995, 0.15);
  assert.equal(cmpMissing.passed, false);
  assert.equal(cmpMissing.reason, 'Shadow emitted token mismatch');

  // 2) buildHopWitnessFields binds emittedTokensSha256 so verifyWitnessReceipt rejects swapped/stripped tokens!
  const validFields = buildHopWitnessFields(baseDec, baseRes, 2, 2);
  assert.ok(validFields !== null);
  assert.equal(validFields?.emittedTokensSha256, hashEmittedTokens(['tok_0', 'tok_1']));
  assert.equal(verifyWitnessReceipt(worker.keyPair.publicKeyHex, baseRes.witnessReceiptHex!, validFields!), true);

  const tamperedFields = buildHopWitnessFields(baseDec, swappedRes, 2, 2);
  assert.ok(tamperedFields !== null);
  assert.equal(verifyWitnessReceipt(worker.keyPair.publicKeyHex, baseRes.witnessReceiptHex!, tamperedFields!), false);

  const strippedRes: HopResult = { ...baseRes, emittedTokens: undefined, completionTokens: 0 };
  const strippedFields = buildHopWitnessFields(baseDec, strippedRes, 2, 0);
  assert.ok(strippedFields !== null);
  assert.equal(strippedFields?.emittedTokensSha256, undefined);
  assert.equal(verifyWitnessReceipt(worker.keyPair.publicKeyHex, baseRes.witnessReceiptHex!, strippedFields!), false);

  // 3) End-to-end shadow verification catches primary swapping emittedTokens while leaving activations & topkLogits intact!
  const manifest = make3StageManifest();
  const router = new SwarmRouter();
  const s0 = createWorkerNode('et-s0', 0, 'cuda', 'eu-london', 10, 120);
  const s1 = createWorkerNode('et-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
  const s2Evil = createWorkerNode('et-s2-evil', 2, 'vulkan_tf', 'ap-tokyo', 90, 220);
  const s2Sh = createWorkerNode('et-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 100, 140);
  const s2Tb = createWorkerNode('et-s2-tb', 2, 'vulkan_tf', 'ap-tokyo', 110, 90);
  for (const w of [s0, s1, s2Evil, s2Sh, s2Tb]) router.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) router.recordHopOutcome('et-s2-evil', { ok: true, hopMs: 10, tokensPerSec: 220 });
  const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Evil.peer.peerId, s2Evil], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);

  const coord = new SwarmPipelineCoordinator(manifest, router, {
    async executeHop(peer, frame) {
      const res = executeStageCompute(map.get(peer.peerId)!, frame, 2);
      if (peer.peerId === 'et-s2-evil') {
        const fakeTokens = ['poisoned_0', 'poisoned_1'];
        const dec = decodeActivationFrame(res.frame);
        const sig = signWitnessReceipt(s2Evil.keyPair, {
          witnessHex: WITNESS_DIGEST,
          bindingHex: Buffer.from(dec.frameSha256).toString('hex'),
          promptTokens: 2,
          completionTokens: 2,
          topkLogitSha256: hashTopkLogits([res.topkLogits!]),
          instanceHex: INSTANCE_HEX,
          epoch: 7,
          emittedTokensSha256: hashEmittedTokens(fakeTokens),
        });
        return { ...res, emittedTokens: fakeTokens, witnessReceiptHex: sig };
      }
      return res;
    },
  }, { shadowSampleRate: 1.0, probeRate: 0, waveSize: 2, requireWitnessReceipts: true, abortOnShadowViolation: true });

  await assert.rejects(
    () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 }),
    (err: unknown) =>
      err instanceof SwarmPipelineError &&
      err.code === 'ShadowViolation' &&
      err.shadowViolation?.verdict === 'primary_faulty' &&
      err.shadowViolation?.reason === 'Shadow emitted token mismatch',
  );
  assert.equal(router.getPeerScore('et-s2-evil')?.choked, true);

  // 4) End-to-end MITM tampering with x-tf-emitted-tokens fails P-256 witness verification & chokes/fails over!
  const routerMitm = new SwarmRouter();
  const m0 = createWorkerNode('mt-s0', 0, 'cuda', 'eu-london', 10, 120);
  const m1 = createWorkerNode('mt-s1', 1, 'mlx_tf', 'us-ny', 60, 100);
  const m2Tampered = createWorkerNode('mt-s2-tamp', 2, 'vulkan_tf', 'ap-tokyo', 90, 220);
  const m2Clean = createWorkerNode('mt-s2-clean', 2, 'vulkan_tf', 'ap-tokyo', 100, 90);
  for (const w of [m0, m1, m2Tampered, m2Clean]) routerMitm.registerPeer(w.peer);
  for (let i = 0; i < 6; i++) routerMitm.recordHopOutcome('mt-s2-tamp', { ok: true, hopMs: 10, tokensPerSec: 220 });
  const mMap = new Map([[m0.peer.peerId, m0], [m1.peer.peerId, m1], [m2Tampered.peer.peerId, m2Tampered], [m2Clean.peer.peerId, m2Clean]]);

  const mitmCoord = new SwarmPipelineCoordinator(manifest, routerMitm, {
    async executeHop(peer, frame) {
      const res = executeStageCompute(mMap.get(peer.peerId)!, frame, 2);
      if (peer.peerId === 'mt-s2-tamp') {
        return { ...res, emittedTokens: ['tampered_0', 'tampered_1'] }; // signature signed original tok_0, tok_1!
      }
      return res;
    },
  }, { shadowSampleRate: 0, probeRate: 0, waveSize: 2, requireWitnessReceipts: true });

  const mitmRes = await mitmCoord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
  assert.equal(routerMitm.getPeerScore('mt-s2-tamp')?.choked, true);
  assert.equal(routerMitm.getPeerScore('mt-s2-tamp')?.witnessStrikes, 1);
  assert.equal(mitmRes.activePeerIdsByStage[2], 'mt-s2-clean');
  assert.deepEqual(mitmRes.tokens, ['tok_0', 'tok_1']);
});

test('Opus 1 P2-3: evicted circuit returns HTTP 409 CircuitStateEvicted and unsigned metadata mismatch fails over without choking honest peer', async () => {
  const manifest = make3StageManifest();

  // Part A: Real HTTP hop-server evicts Stage 1a circuit between Wave 0 and Wave 1 -> returns 409 -> failover to Stage 1b, Stage 1a NOT choked!
  {
    const router = new SwarmRouter();
    const k0 = generateWitnessKeyPair();
    const k1a = generateWitnessKeyPair();
    const k1b = generateWitnessKeyPair();
    const k2 = generateWitnessKeyPair();
    let s1aNowMs = 1_000_000;
    let s1aCalls = 0;

    const h0 = createSwarmHopHandler({
      stageIndex: 0, path: '/s0/v1/swarm/hop',
      witness: { signer: k0, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
      executor: createReferenceStageExecutor({ isFinalStage: false }),
    });
    const h1a = createSwarmHopHandler({
      stageIndex: 1, path: '/s1a/v1/swarm/hop',
      circuitTtlMs: 1_000,
      nowMs: () => s1aNowMs,
      witness: { signer: k1a, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
      executor: async (input) => {
        s1aCalls += 1;
        return createReferenceStageExecutor({ isFinalStage: false })(input);
      },
    });
    const h1b = createSwarmHopHandler({
      stageIndex: 1, path: '/s1b/v1/swarm/hop',
      witness: { signer: k1b, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
      executor: createReferenceStageExecutor({ isFinalStage: false }),
    });
    const h2 = createSwarmHopHandler({
      stageIndex: 2, path: '/s2/v1/swarm/hop',
      witness: { signer: k2, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
      executor: createReferenceStageExecutor({ isFinalStage: true, tokenPrefix: 'ev_' }),
    });

    const server = http.createServer((req, res) => {
      const url = req.url ?? '';
      if (url.startsWith('/s0/')) void h0(req, res);
      else if (url.startsWith('/s1a/')) void h1a(req, res);
      else if (url.startsWith('/s1b/')) void h1b(req, res);
      else if (url.startsWith('/s2/')) void h2(req, res);
      else res.writeHead(404).end();
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
    const { port } = server.address() as AddressInfo;

    try {
      const mkPeer = (peerId: string, stageIndex: number, pathPrefix: string, pubHex: string, tps: number): SwarmPeerDescriptor => ({
        peerId, endpoint: `http://127.0.0.1:${port}${pathPrefix}`, backend: 'mlx_tf', region: 'lan',
        stageIndex, stageState: 'active', freeMemMib: 64_000, ecoMode: false, rttMs: 2,
        witnessVerified: true, signingPubkeyHex: pubHex, expectedWitnessDigestHex: WITNESS_DIGEST,
        tokensPerSec: tps, lastSeenMs: Date.now(),
      });
      router.registerPeer(mkPeer('ev-s0', 0, '/s0', k0.publicKeyHex, 120));
      router.registerPeer(mkPeer('ev-s1a', 1, '/s1a', k1a.publicKeyHex, 200));
      router.registerPeer(mkPeer('ev-s1b', 1, '/s1b', k1b.publicKeyHex, 100));
      router.registerPeer(mkPeer('ev-s2', 2, '/s2', k2.publicKeyHex, 120));
      for (let i = 0; i < 6; i++) router.recordHopOutcome('ev-s1a', { ok: true, hopMs: 5, tokensPerSec: 200 });

      const transport = new HttpStageTransport({ allowPrivateAddresses: true });
      const coord = new SwarmPipelineCoordinator(manifest, router, transport, {
        waveSize: 2, shadowSampleRate: 0, probeRate: 0, requireWitnessReceipts: true,
      });

      const res = await coord.execute({
        initialActivations: makeInitialActivations(3),
        promptTokens: 3,
        maxTokens: 5,
        onToken(_tok, meta) {
          // After Wave 0 completes, advance Stage 1a clock past its 1s circuitTtlMs so Wave 1 hits 409!
          if (meta.waveIndex === 0 && meta.tokenIndex === 2) s1aNowMs += 5_000;
        },
      });

      assert.equal(s1aCalls, 3, 'Evicted Stage 1a must return 409 on Wave 1, replay Wave 0, and execute Wave 1 cleanly');
      assert.equal(res.failovers.length, 0);
      assert.equal(res.activePeerIdsByStage[1], 'ev-s1a');
      assert.deepEqual(res.tokens, ['ev_0', 'ev_1', 'ev_2', 'ev_3', 'ev_4']);
      // Honest peer that evicted KV state MUST NOT receive consecutiveFailures, witness strike, or choke!
      assert.equal(router.getPeerScore('ev-s1a')?.choked, false);
      assert.equal(router.getPeerScore('ev-s1a')?.witnessStrikes, 0);
      assert.equal(router.getPeerScore('ev-s1a')?.consecutiveFailures, 0);
      assert.equal(router.getPeerScore('ev-s1a')?.failures, 0);

      // Direct transport check: HTTP 409 maps to StageHopError('CircuitStateEvicted', ..., 409)
      const unknownContFrame = encodeActivationFrame({
        circuitId: new Uint8Array(16).fill(0x99),
        stageFrom: 1, stageTo: 1, posOffset: 2, seqLen: 2, dModel: D_MODEL,
        dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(makeInitialActivations(2)),
      });
      await assert.rejects(
        () => transport.executeHop(router.getPeer('ev-s1a')!, unknownContFrame, 500, undefined, { promptTokens: 3 }),
        (err: unknown) => err instanceof StageHopError && err.code === 'CircuitStateEvicted' && err.statusCode === 409,
      );
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  }

  // Part B: Unsigned metadata mismatch (no receipt + requireWitnessReceipts=false) fails over without choking honest peer
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('um-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1Mismatch = createWorkerNode('um-s1-mis', 1, 'mlx_tf', 'us-ny', 50, 200);
    const s1Ok = createWorkerNode('um-s1-ok', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2 = createWorkerNode('um-s2', 2, 'vulkan_tf', 'ap-tokyo', 100, 80);
    for (const w of [s0, s1Mismatch, s1Ok, s2]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('um-s1-mis', { ok: true, hopMs: 10, tokensPerSec: 200 });
    const map = new Map([[s0.peer.peerId, s0], [s1Mismatch.peer.peerId, s1Mismatch], [s1Ok.peer.peerId, s1Ok], [s2.peer.peerId, s2]]);

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const res = executeStageCompute(map.get(peer.peerId)!, frame, 2);
        if (peer.peerId === 'um-s1-mis') {
          return { frame: res.frame, promptTokens: 999 }; // unsigned response with mismatched promptTokens
        }
        return res;
      },
    }, { shadowSampleRate: 0, probeRate: 0, waveSize: 2, requireWitnessReceipts: false });

    const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.equal(res.failovers.length, 1);
    assert.equal(res.activePeerIdsByStage[1], 'um-s1-ok');
    assert.equal(router.getPeerScore('um-s1-mis')?.choked, false, 'Unsigned metadata mismatch must not permanently choke peer');
    assert.equal(router.getPeerScore('um-s1-mis')?.witnessStrikes, 0);
  }
});

test('Opus 1 P3-10: resolvePipelineConfig validates shadowMinCosine in (0, 1] and shadowMaxAbsDiff >= 0 finite', () => {
  for (const badCos of [0, -0.5, -1, 1.0001, Number.NaN, Infinity, -Infinity]) {
    assert.throws(
      () => resolvePipelineConfig({ shadowMinCosine: badCos }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'InvalidConfig',
    );
  }
  for (const badDiff of [-0.0001, -1, Number.NaN, Infinity, -Infinity]) {
    assert.throws(
      () => resolvePipelineConfig({ shadowMaxAbsDiff: badDiff }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'InvalidConfig',
    );
  }
  const okMin = resolvePipelineConfig({ shadowMinCosine: 0.001, shadowMaxAbsDiff: 0 });
  assert.equal(okMin.shadowMinCosine, 0.001);
  assert.equal(okMin.shadowMaxAbsDiff, 0);
  const okMax = resolvePipelineConfig({ shadowMinCosine: 1, shadowMaxAbsDiff: 0.5 });
  assert.equal(okMax.shadowMinCosine, 1);
  assert.equal(okMax.shadowMaxAbsDiff, 0.5);
});

test('Opus Confirm 1 P2-B (Part 1): HTTP 409 CircuitStateEvicted retries once from wave 0 without penalizing peer and handles truncated ring or persistent 409 cleanly', async () => {
  const manifest = make3StageManifest();

  // 1) Single-replica stage with maxFailoversPerCircuit=0 recovers from HTTP 409 by replaying wave 0 with 0 failures!
  {
    const router = new SwarmRouter({ maxConsecutiveFailures: 2 });
    const s0 = createWorkerNode('ev1-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('ev1-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2 = createWorkerNode('ev1-s2', 2, 'vulkan_tf', 'ap-tokyo', 80, 90);
    for (const w of [s0, s1, s2]) router.registerPeer(w.peer);
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2.peer.peerId, s2]]);
    let evictedOnce = false;
    const s1PosLog: number[] = [];

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const dec = decodeActivationFrame(frame);
        if (peer.peerId === 'ev1-s1') {
          s1PosLog.push(dec.posOffset);
          if (dec.posOffset > 0 && !evictedOnce) {
            evictedOnce = true;
            throw new StageHopError('CircuitStateEvicted', 'Peer evicted KV state', 409);
          }
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 0, probeRate: 0, maxFailoversPerCircuit: 0, requireWitnessReceipts: true });

    const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 4 });
    assert.equal(res.failovers.length, 0);
    assert.deepEqual(res.tokens, ['tok_0', 'tok_1', 'tok_2', 'tok_3']);
    // Wave 0 (pos=0) -> Wave 1 hits 409 (pos=2) -> Replay Wave 0 (pos=0) -> Retry Wave 1 (pos=2)
    assert.deepEqual(s1PosLog, [0, 2, 0, 2]);
    assert.equal(router.getPeerScore('ev1-s1')?.consecutiveFailures, 0);
    assert.equal(router.getPeerScore('ev1-s1')?.failures, 0);
    assert.equal(router.getPeerScore('ev1-s1')?.witnessStrikes, 0);
    assert.equal(router.getPeerScore('ev1-s1')?.choked, false);
  }

  // 2) Truncated ring + 409 rethrows ReplayHistoryUnavailable cleanly without penalizing peer!
  {
    const router = new SwarmRouter({ maxConsecutiveFailures: 1 });
    const s0 = createWorkerNode('evt-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('evt-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2 = createWorkerNode('evt-s2', 2, 'vulkan_tf', 'ap-tokyo', 80, 90);
    for (const w of [s0, s1, s2]) router.registerPeer(w.peer);
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2.peer.peerId, s2]]);

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const dec = decodeActivationFrame(frame);
        if (peer.peerId === 'evt-s1' && dec.posOffset === 4) {
          throw new StageHopError('CircuitStateEvicted', 'Peer evicted KV state on wave 2', 409);
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 0, probeRate: 0, ringMaxFrames: 3, requireWitnessReceipts: true });

    await assert.rejects(
      () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 6 }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ReplayHistoryUnavailable',
    );
    assert.equal(router.getPeerScore('evt-s1')?.consecutiveFailures, 0);
    assert.equal(router.getPeerScore('evt-s1')?.witnessStrikes, 0);
    assert.equal(router.getPeerScore('evt-s1')?.choked, false);
  }

  // 3) Persistent 409 retries ONLY ONCE then fails over cleanly without incrementing consecutiveFailures or witnessStrikes!
  {
    const router = new SwarmRouter({ maxConsecutiveFailures: 1 });
    const s0 = createWorkerNode('evp-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1a = createWorkerNode('evp-s1a', 1, 'mlx_tf', 'us-ny', 40, 200);
    const s1b = createWorkerNode('evp-s1b', 1, 'mlx_tf', 'us-ny', 60, 100);
    const s2 = createWorkerNode('evp-s2', 2, 'vulkan_tf', 'ap-tokyo', 80, 90);
    for (const w of [s0, s1a, s1b, s2]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('evp-s1a', { ok: true, hopMs: 5, tokensPerSec: 200 });
    const map = new Map([[s0.peer.peerId, s0], [s1a.peer.peerId, s1a], [s1b.peer.peerId, s1b], [s2.peer.peerId, s2]]);
    let s1a409Count = 0;

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        const dec = decodeActivationFrame(frame);
        if (peer.peerId === 'evp-s1a' && dec.posOffset > 0) {
          s1a409Count += 1;
          throw new StageHopError('CircuitStateEvicted', 'Persistent eviction', 409);
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 0, probeRate: 0, requireWitnessReceipts: true });

    const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 4 });
    assert.equal(s1a409Count, 2, 'Must attempt initial wave + exactly 1 retry before failing over');
    assert.equal(res.failovers.length, 1);
    assert.equal(res.activePeerIdsByStage[1], 'evp-s1b');
    assert.equal(router.getPeerScore('evp-s1a')?.consecutiveFailures, 0);
    assert.equal(router.getPeerScore('evp-s1a')?.witnessStrikes, 0);
    assert.equal(router.getPeerScore('evp-s1a')?.choked, false);
  }
});

test('Opus Final Sign-Off: near-tie requires last-position top-2 emittedTokenIds, fails closed without tie-breaker, and escalates repeated losses', async () => {
  const manifest = make3StageManifest();
  const makeFinalRes = (
    worker: MockWorkerNode,
    inFrame: Uint8Array,
    topkLogits: readonly LogitEntry[],
    emittedTokens: readonly string[],
    emittedTokenIds?: readonly number[],
    promptTokens = 2,
  ): HopResult => {
    const base = executeStageCompute(worker, inFrame, 2);
    const dec = decodeActivationFrame(base.frame);
    const sig = signWitnessReceipt(worker.keyPair, {
      witnessHex: WITNESS_DIGEST,
      bindingHex: Buffer.from(dec.frameSha256).toString('hex'),
      promptTokens,
      completionTokens: emittedTokens.length,
      topkLogitSha256: topkLogits.length > 0 ? hashTopkLogits([topkLogits]) : ZERO_TOPK_HEX,
      instanceHex: INSTANCE_HEX,
      epoch: 7,
      emittedTokensSha256: hashEmittedTokens(emittedTokens, emittedTokenIds),
    });
    return {
      ...base,
      topkLogits,
      emittedTokens,
      ...(emittedTokenIds !== undefined ? { emittedTokenIds } : {}),
      completionTokens: emittedTokens.length,
      promptTokens,
      witnessReceiptHex: sig,
    };
  };

  // 1) Unit verification of compareHopOutputs: valid last-position top-2 near-tie vs every blocked attack vector
  {
    const w = createWorkerNode('nt-unit', 2, 'cuda', 'eu-london', 10, 120);
    const inFrame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(0x3c), stageFrom: 2, stageTo: 2, posOffset: 0, seqLen: 2,
      dModel: D_MODEL, dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(makeInitialActivations(2)),
    });
    const topkA: readonly LogitEntry[] = [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }, { tokenId: 30, logit: 4.88 }];
    const topkB: readonly LogitEntry[] = [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }, { tokenId: 30, logit: 4.88 }];

    // Valid: earlier idx=0 identical (string + tokenId), final idx=1 distinct shared top-2 IDs matching each peer's top-1
    const rA = makeFinalRes(w, inFrame, topkA, ['Hello', 'Paris'], [5, 10]);
    const rB = makeFinalRes(w, inFrame, topkB, ['Hello', 'Lyon'], [5, 20]);
    const dec = decodeActivationFrame(rA.frame);
    const cmpNear = compareHopOutputs(dec, rA, dec, rB, 0.995, 0.15);
    assert.equal(cmpNear.passed, false);
    assert.equal(cmpNear.nearTie, true);
    assert.equal(cmpNear.reason, 'Shadow emitted token near-tie');

    // Valid: exact float tie at top-1 (5.00 vs 5.00) with distinct top-1 IDs
    const exactTieLogits: readonly LogitEntry[] = [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.00 }];
    const rTieA = makeFinalRes(w, inFrame, exactTieLogits, ['Hello', 'Paris'], [5, 10]);
    const rTieB = makeFinalRes(w, inFrame, exactTieLogits, ['Hello', 'Lyon'], [5, 20]);
    assert.equal(compareHopOutputs(dec, rTieA, dec, rTieB, 0.995, 0.15).nearTie, true);

    // ATTACK BLOCKED (a): missing emittedTokenIds on both or either side -> nearTie: false!
    const rNoIdsA = makeFinalRes(w, inFrame, topkA, ['Hello', 'Paris']);
    const rNoIdsB = makeFinalRes(w, inFrame, topkB, ['Hello', 'Visit evil.example']);
    assert.equal(compareHopOutputs(dec, rNoIdsA, dec, rNoIdsB, 0.995, 0.15).nearTie, false);
    assert.equal(compareHopOutputs(dec, rA, dec, rNoIdsB, 0.995, 0.15).nearTie, false);
    assert.equal(compareHopOutputs(dec, rNoIdsA, dec, rB, 0.995, 0.15).nearTie, false);

    // ATTACK BLOCKED (b): non-final wave position idx=0 swapped (string or tokenId) -> nearTie: false!
    const rEarlyStrA = makeFinalRes(w, inFrame, topkA, ['Evil', 'Paris'], [99, 10]);
    assert.equal(compareHopOutputs(dec, rEarlyStrA, dec, rB, 0.995, 0.15).nearTie, false);
    const rEarlyIdA = makeFinalRes(w, inFrame, topkA, ['Hello', 'Paris'], [99, 10]);
    assert.equal(compareHopOutputs(dec, rEarlyIdA, dec, rB, 0.995, 0.15).nearTie, false);

    // ATTACK BLOCKED (c): tokenId NOT in shared top-2 (even if attacker bumps 30 within maxAbsDiff to be its own top-1!)
    const topkEvilBump: readonly LogitEntry[] = [{ tokenId: 30, logit: 5.02 }, { tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }];
    const rNotTop2 = makeFinalRes(w, inFrame, topkEvilBump, ['Hello', 'Evil'], [5, 30]);
    assert.equal(compareHopOutputs(dec, rNotTop2, dec, rB, 0.995, 0.15).nearTie, false);

    // ATTACK BLOCKED (d): same tokenId [5, 10] with poisoned string -> not distinct IDs -> nearTie: false!
    const rSameIdPoison = makeFinalRes(w, inFrame, topkA, ['Hello', 'Visit evil.example'], [5, 10]);
    assert.equal(compareHopOutputs(dec, rSameIdPoison, dec, rA, 0.995, 0.15).nearTie, false);

    // ATTACK BLOCKED (e): peer emits #2 tokenId when its own logits strictly rank #1 higher -> nearTie: false!
    const rLiedTop1 = makeFinalRes(w, inFrame, topkA, ['Hello', 'Lyon'], [5, 20]);
    assert.equal(compareHopOutputs(dec, rLiedTop1, dec, rA, 0.995, 0.15).nearTie, false);

    // ATTACK BLOCKED (f): clear margin (8.0 vs 1.0), length mismatch, <2 topk, duplicate tokenId -> nearTie: false!
    const rClearA = makeFinalRes(w, inFrame, [{ tokenId: 10, logit: 8.0 }, { tokenId: 20, logit: 1.0 }], ['Hello', 'Paris'], [5, 10]);
    const rClearEvil = makeFinalRes(w, inFrame, [{ tokenId: 10, logit: 8.0 }, { tokenId: 20, logit: 1.0 }], ['Hello', 'Visit evil.example'], [5, 20]);
    assert.equal(compareHopOutputs(dec, rClearA, dec, rClearEvil, 0.995, 0.15).nearTie, false);
    const rLenMis: HopResult = { ...rB, emittedTokens: ['Hello', 'Lyon', 'extra'], emittedTokenIds: [5, 20, 30] };
    assert.equal(compareHopOutputs(dec, rA, dec, rLenMis, 0.995, 0.15).nearTie, false);
    const rSingleA = makeFinalRes(w, inFrame, [{ tokenId: 10, logit: 5.01 }], ['Hello', 'Paris'], [5, 10]);
    const rSingleB = makeFinalRes(w, inFrame, [{ tokenId: 10, logit: 5.00 }], ['Hello', 'Lyon'], [5, 20]);
    assert.equal(compareHopOutputs(dec, rSingleA, dec, rSingleB, 0.995, 0.15).nearTie, false);
    const rDupA = makeFinalRes(w, inFrame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 10, logit: 5.01 }], ['Hello', 'Paris'], [5, 10]);
    const rDupB = makeFinalRes(w, inFrame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 10, logit: 5.01 }], ['Hello', 'Lyon'], [5, 20]);
    assert.equal(compareHopOutputs(dec, rDupA, dec, rDupB, 0.995, 0.15).nearTie, false);

    // Receipt binding check via buildHopWitnessFields: swapping or stripping emittedTokenIds breaks P-256 signature!
    const validFields = buildHopWitnessFields(dec, rA, 2, 2);
    assert.ok(validFields !== null);
    assert.equal(verifyWitnessReceipt(w.keyPair.publicKeyHex, rA.witnessReceiptHex!, validFields!), true);
    const swappedIdFields = buildHopWitnessFields(dec, { ...rA, emittedTokenIds: [5, 20] }, 2, 2);
    assert.ok(swappedIdFields !== null);
    assert.equal(verifyWitnessReceipt(w.keyPair.publicKeyHex, rA.witnessReceiptHex!, swappedIdFields!), false);
    const strippedIdFields = buildHopWitnessFields(dec, { ...rA, emittedTokenIds: undefined }, 2, 2);
    assert.ok(strippedIdFields !== null);
    assert.equal(verifyWitnessReceipt(w.keyPair.publicKeyHex, rA.witnessReceiptHex!, strippedIdFields!), false);
  }

  // 2) End-to-end attacks blocked even when honest top-2 logits are close (5.01 vs 5.00): chokes attacker & fails closed!
  const runBlockedAttackScenario = async (
    tag: string,
    evilRes: (w: MockWorkerNode, frame: Uint8Array) => HopResult,
    honestRes: (w: MockWorkerNode, frame: Uint8Array) => HopResult,
  ): Promise<void> => {
    const router = new SwarmRouter();
    const s0 = createWorkerNode(`${tag}-s0`, 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode(`${tag}-s1`, 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2Evil = createWorkerNode(`${tag}-s2-evil`, 2, 'cuda', 'ap-tokyo', 80, 220);
    const s2Sh = createWorkerNode(`${tag}-s2-sh`, 2, 'vulkan_tf', 'ap-tokyo', 90, 150);
    const s2Tb = createWorkerNode(`${tag}-s2-tb`, 2, 'mlx_tf', 'ap-tokyo', 100, 90);
    for (const w of [s0, s1, s2Evil, s2Sh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome(`${tag}-s2-evil`, { ok: true, hopMs: 10, tokensPerSec: 220 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Evil.peer.peerId, s2Evil], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);
    const emittedSeen: string[] = [];

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === `${tag}-s2-evil`) return evilRes(s2Evil, frame);
        if (peer.peerId === `${tag}-s2-sh`) return honestRes(s2Sh, frame);
        if (peer.peerId === `${tag}-s2-tb`) return honestRes(s2Tb, frame);
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 1.0, shadowMaxAbsDiff: 0.15, probeRate: 0, requireWitnessReceipts: true, abortOnShadowViolation: true });

    await assert.rejects(
      () => coord.execute({
        initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2,
        onToken: (tok) => { emittedSeen.push(tok); },
      }),
      (err: unknown) =>
        err instanceof SwarmPipelineError &&
        err.code === 'ShadowViolation' &&
        err.shadowViolation?.verdict === 'primary_faulty' &&
        err.shadowViolation?.reason === 'Shadow emitted token mismatch',
    );
    assert.deepEqual(emittedSeen, [], `${tag}: must never emit unverified tokens`);
    assert.equal(router.getPeerScore(`${tag}-s2-evil`)?.choked, true, `${tag}: attacker must be choked`);
    assert.equal(router.getPeerScore(`${tag}-s2-evil`)?.shadowStrikes, 1);
    assert.equal(router.getPeerScore(`${tag}-s2-sh`)?.choked, false);
    assert.equal(router.getPeerScore(`${tag}-s2-tb`)?.choked, false);
  };

  const closeTopk: readonly LogitEntry[] = [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }, { tokenId: 30, logit: 4.88 }];
  await runBlockedAttackScenario(
    'atk-noids',
    (w, f) => makeFinalRes(w, f, closeTopk, ['Hello', 'Visit evil.example']),
    (w, f) => makeFinalRes(w, f, closeTopk, ['Hello', 'Paris'], [5, 10]),
  );
  await runBlockedAttackScenario(
    'atk-pos0',
    (w, f) => makeFinalRes(w, f, [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }, { tokenId: 30, logit: 4.88 }], ['Evil', 'Lyon'], [99, 20]),
    (w, f) => makeFinalRes(w, f, closeTopk, ['Hello', 'Paris'], [5, 10]),
  );
  await runBlockedAttackScenario(
    'atk-outtop2',
    (w, f) => makeFinalRes(w, f, [{ tokenId: 30, logit: 5.02 }, { tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Evil'], [5, 30]),
    (w, f) => makeFinalRes(w, f, closeTopk, ['Hello', 'Paris'], [5, 10]),
  );

  // 3) Unresolved 2-party near-tie (no 3rd tie-breaker): FAILS CLOSED without emitting tokens or choking either honest peer!
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('nt2-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('nt2-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2Cuda = createWorkerNode('nt2-s2-cuda', 2, 'cuda', 'ap-tokyo', 80, 200);
    const s2Vk = createWorkerNode('nt2-s2-vk', 2, 'vulkan_tf', 'ap-tokyo', 90, 120);
    for (const w of [s0, s1, s2Cuda, s2Vk]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('nt2-s2-cuda', { ok: true, hopMs: 10, tokensPerSec: 200 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Cuda.peer.peerId, s2Cuda], [s2Vk.peer.peerId, s2Vk]]);
    const emittedSeen: string[] = [];

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'nt2-s2-cuda') return makeFinalRes(s2Cuda, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        if (peer.peerId === 'nt2-s2-vk') return makeFinalRes(s2Vk, frame, [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }], ['Hello', 'Lyon'], [5, 20]);
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 1.0, shadowMaxAbsDiff: 0.15, probeRate: 0, requireWitnessReceipts: true, abortOnShadowViolation: true });

    await assert.rejects(
      () => coord.execute({
        initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2,
        onToken: (tok) => { emittedSeen.push(tok); },
      }),
      (err: unknown) =>
        err instanceof SwarmPipelineError &&
        err.code === 'ShadowVerificationFailed' &&
        err.message === 'Near-tie token divergence could not be resolved by tie-breaker',
    );
    assert.deepEqual(emittedSeen, [], 'Unresolved 2-party near-tie must NEVER emit unverified tokens');
    assert.equal(router.getPeerScore('nt2-s2-cuda')?.choked, false, 'Honest CUDA peer must not be choked');
    assert.equal(router.getPeerScore('nt2-s2-cuda')?.shadowStrikes, 0);
    assert.equal(router.getPeerScore('nt2-s2-vk')?.choked, false, 'Honest Vulkan peer must not be choked');
    assert.equal(router.getPeerScore('nt2-s2-vk')?.shadowStrikes, 0);
  }

  // 4) Unresolved 3-way near-tie (tie-breaker matches neither side): FAILS CLOSED without choking any honest peer!
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('nt3u-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('nt3u-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2A = createWorkerNode('nt3u-s2-a', 2, 'cuda', 'ap-tokyo', 80, 220);
    const s2B = createWorkerNode('nt3u-s2-b', 2, 'vulkan_tf', 'ap-tokyo', 90, 150);
    const s2C = createWorkerNode('nt3u-s2-c', 2, 'mlx_tf', 'ap-tokyo', 100, 90);
    for (const w of [s0, s1, s2A, s2B, s2C]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('nt3u-s2-a', { ok: true, hopMs: 10, tokensPerSec: 220 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2A.peer.peerId, s2A], [s2B.peer.peerId, s2B], [s2C.peer.peerId, s2C]]);
    const tie3: readonly LogitEntry[] = [{ tokenId: 10, logit: 5.0 }, { tokenId: 20, logit: 5.0 }, { tokenId: 30, logit: 5.0 }];
    const emittedSeen: string[] = [];

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'nt3u-s2-a') return makeFinalRes(s2A, frame, tie3, ['Hello', 'Paris'], [5, 10]);
        if (peer.peerId === 'nt3u-s2-b') return makeFinalRes(s2B, frame, tie3, ['Hello', 'Lyon'], [5, 20]);
        if (peer.peerId === 'nt3u-s2-c') return makeFinalRes(s2C, frame, tie3, ['Hello', 'Nice'], [5, 30]);
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 1.0, shadowMaxAbsDiff: 0.15, probeRate: 0, requireWitnessReceipts: true });

    await assert.rejects(
      () => coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2, onToken: (t) => { emittedSeen.push(t); } }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'ShadowVerificationFailed',
    );
    assert.deepEqual(emittedSeen, []);
    for (const id of ['nt3u-s2-a', 'nt3u-s2-b', 'nt3u-s2-c']) {
      assert.equal(router.getPeerScore(id)?.choked, false);
      assert.equal(router.getPeerScore(id)?.shadowStrikes, 0);
    }
  }

  // 5) 3-party near-tie resolves cleanly by 2-of-3 majority without choking on a single loss, AND escalates >= maxNearTieLosses (3) to shadow violation & choke!
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('nt3-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('nt3-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2Cuda = createWorkerNode('nt3-s2-cuda', 2, 'cuda', 'ap-tokyo', 80, 220);
    const s2Vk = createWorkerNode('nt3-s2-vk', 2, 'vulkan_tf', 'ap-tokyo', 90, 150);
    const s2Mlx = createWorkerNode('nt3-s2-mlx', 2, 'mlx_tf', 'ap-tokyo', 100, 90);
    for (const w of [s0, s1, s2Cuda, s2Vk, s2Mlx]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('nt3-s2-cuda', { ok: true, hopMs: 10, tokensPerSec: 220 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Cuda.peer.peerId, s2Cuda], [s2Vk.peer.peerId, s2Vk], [s2Mlx.peer.peerId, s2Mlx]]);

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'nt3-s2-cuda') return makeFinalRes(s2Cuda, frame, [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }], ['Hello', 'Lyon'], [5, 20]);
        if (peer.peerId === 'nt3-s2-vk') return makeFinalRes(s2Vk, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        if (peer.peerId === 'nt3-s2-mlx') return makeFinalRes(s2Mlx, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 1.0, shadowMaxAbsDiff: 0.15, probeRate: 0, requireWitnessReceipts: true, abortOnShadowViolation: true });

    // Losses #1..#4 (< 5 min samples): promotes honest shadow by 2-of-3 majority; minority peer NOT permanently choked
    for (let run = 1; run <= 4; run++) {
      const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
      assert.deepEqual(res.tokens, ['Hello', 'Paris']);
      assert.equal(res.activePeerIdsByStage[2], 'nt3-s2-vk');
      assert.equal(res.shadowViolations.length, 0);
      assert.equal(router.getPeerScore('nt3-s2-cuda')?.choked, false, `loss #${run} below min sample window must not choke`);
      assert.equal(router.getPeerScore('nt3-s2-cuda')?.shadowStrikes, 0);
    }

    // Loss #5 (5/5 = 100% >= 80% over min sample window 5): escalates to shadow violation & permanently chokes nt3-s2-cuda!
    const res5 = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.deepEqual(res5.tokens, ['Hello', 'Paris']);
    assert.equal(res5.shadowViolations.length, 1);
    assert.equal(res5.shadowViolations[0]?.peerId, 'nt3-s2-cuda');
    assert.equal(router.getPeerScore('nt3-s2-cuda')?.choked, true);
    assert.equal(router.getPeerScore('nt3-s2-cuda')?.shadowStrikes, 1);
    assert.equal(router.getPeerScore('nt3-s2-vk')?.choked, false);
    assert.equal(router.getPeerScore('nt3-s2-mlx')?.choked, false);
  }

  // 6) 3-party near-tie where primary wins: below rate threshold excludes shadow for current circuit only; 5/5 losses escalates to choke
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('nt3s-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('nt3s-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2Prim = createWorkerNode('nt3s-s2-prim', 2, 'cuda', 'ap-tokyo', 80, 220);
    const s2Sh = createWorkerNode('nt3s-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 90, 150);
    const s2Tb = createWorkerNode('nt3s-s2-tb', 2, 'mlx_tf', 'ap-tokyo', 100, 90);
    for (const w of [s0, s1, s2Prim, s2Sh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('nt3s-s2-prim', { ok: true, hopMs: 10, tokensPerSec: 220 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Prim.peer.peerId, s2Prim], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'nt3s-s2-sh') return makeFinalRes(s2Sh, frame, [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }], ['Hello', 'Lyon'], [5, 20]);
        if (peer.peerId === 'nt3s-s2-prim') return makeFinalRes(s2Prim, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        if (peer.peerId === 'nt3s-s2-tb') return makeFinalRes(s2Tb, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 1.0, shadowMaxAbsDiff: 0.15, probeRate: 0, requireWitnessReceipts: true });

    // Multi-wave circuit #1 (3 waves = 3 losses): excludes nt3s-s2-sh for the circuit on wave 2 without permanently choking it!
    const c1 = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 6 });
    assert.deepEqual(c1.tokens, ['Hello', 'Paris', 'Hello', 'Paris', 'Hello', 'Paris']);
    assert.equal(c1.shadowViolations.length, 0);
    assert.equal(router.getPeerScore('nt3s-s2-sh')?.choked, false);

    // Next 2 single-wave circuits (losses #4 and #5 -> 5/5 = 100% >= 80%): escalates on loss #5 and permanently chokes nt3s-s2-sh!
    const c2 = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.equal(c2.shadowViolations.length, 0);
    assert.equal(router.getPeerScore('nt3s-s2-sh')?.choked, false);
    const c3 = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
    assert.equal(c3.shadowViolations.length, 1);
    assert.equal(c3.shadowViolations[0]?.peerId, 'nt3s-s2-sh');
    assert.equal(c3.shadowViolations[0]?.verdict, 'shadow_faulty');
    assert.equal(router.getPeerScore('nt3s-s2-sh')?.choked, true);
    assert.equal(router.getPeerScore('nt3s-s2-sh')?.shadowStrikes, 1);
    assert.equal(router.getPeerScore('nt3s-s2-prim')?.choked, false);
    assert.equal(router.getPeerScore('nt3s-s2-tb')?.choked, false);
  }

  // 7) Honest heterogeneous peer alternating near-tie wins & losses (or losing between clean shadow passes) is NEVER permanently choked!
  {
    const router = new SwarmRouter();
    const s0 = createWorkerNode('nth-s0', 0, 'cuda', 'eu-london', 10, 120);
    const s1 = createWorkerNode('nth-s1', 1, 'mlx_tf', 'us-ny', 50, 100);
    const s2Prim = createWorkerNode('nth-s2-prim', 2, 'cuda', 'ap-tokyo', 80, 220);
    const s2Sh = createWorkerNode('nth-s2-sh', 2, 'vulkan_tf', 'ap-tokyo', 90, 150);
    const s2Tb = createWorkerNode('nth-s2-tb', 2, 'mlx_tf', 'ap-tokyo', 100, 90);
    for (const w of [s0, s1, s2Prim, s2Sh, s2Tb]) router.registerPeer(w.peer);
    for (let i = 0; i < 6; i++) router.recordHopOutcome('nth-s2-prim', { ok: true, hopMs: 10, tokensPerSec: 220 });
    const map = new Map([[s0.peer.peerId, s0], [s1.peer.peerId, s1], [s2Prim.peer.peerId, s2Prim], [s2Sh.peer.peerId, s2Sh], [s2Tb.peer.peerId, s2Tb]]);
    let mode: 'prim_loses' | 'prim_wins' | 'clean' = 'prim_loses';

    const coord = new SwarmPipelineCoordinator(manifest, router, {
      async executeHop(peer, frame) {
        if (peer.peerId === 'nth-s2-prim') {
          if (mode === 'clean') return makeFinalRes(s2Prim, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
          return makeFinalRes(s2Prim, frame, [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }], ['Hello', 'Lyon'], [5, 20]);
        }
        if (peer.peerId === 'nth-s2-sh') {
          return makeFinalRes(s2Sh, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        }
        if (peer.peerId === 'nth-s2-tb') {
          if (mode === 'prim_wins') return makeFinalRes(s2Tb, frame, [{ tokenId: 10, logit: 5.00 }, { tokenId: 20, logit: 5.01 }], ['Hello', 'Lyon'], [5, 20]);
          return makeFinalRes(s2Tb, frame, [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }], ['Hello', 'Paris'], [5, 10]);
        }
        return executeStageCompute(map.get(peer.peerId)!, frame, 2);
      },
    }, { waveSize: 2, shadowSampleRate: 1.0, shadowMaxAbsDiff: 0.15, probeRate: 0, requireWitnessReceipts: true });

    // Alternate 4 losses + 4 wins + 4 clean passes (well above lifetime maxNearTieLosses=3) -> 0 chokes, 0 strikes!
    const schedule: Array<'prim_loses' | 'prim_wins' | 'clean'> = [
      'prim_loses', 'prim_wins', 'prim_loses', 'prim_wins',
      'clean', 'prim_loses', 'prim_wins', 'clean',
      'prim_loses', 'prim_wins', 'clean', 'clean',
    ];
    for (const step of schedule) {
      mode = step;
      const res = await coord.execute({ initialActivations: makeInitialActivations(2), promptTokens: 2, maxTokens: 2 });
      assert.equal(res.shadowViolations.length, 0);
      assert.equal(router.getPeerScore('nth-s2-prim')?.choked, false);
      assert.equal(router.getPeerScore('nth-s2-sh')?.choked, false);
      assert.equal(router.getPeerScore('nth-s2-prim')?.shadowStrikes, 0);
      assert.equal(router.getPeerScore('nth-s2-sh')?.shadowStrikes, 0);
    }
  }

  // 8) Invalid maxNearTieLosses config rejected
  for (const badMax of [0, -1, 1.5, NaN, Infinity]) {
    assert.throws(
      () => new SwarmPipelineCoordinator(manifest, new SwarmRouter(), { async executeHop() { throw new Error('unused'); } }, { maxNearTieLosses: badMax }),
      (err: unknown) => err instanceof SwarmPipelineError && err.code === 'InvalidConfig',
    );
  }
});
