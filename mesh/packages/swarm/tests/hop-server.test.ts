import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import * as net from 'node:net';
import type { AddressInfo } from 'node:net';
import {
  TF_ACT_DTYPE,
  TF_ACT_HEADER_BYTES,
  TF_ACT_MAX_FRAME_BYTES,
  decodeActivationFrame,
  encodeActivationFrame,
  encodeBf16,
  generateWitnessKeyPair,
  hashEmittedTokens,
  hashTopkLogits,
  verifyWitnessReceipt,
} from '@tensorfold/core';
import {
  ComputeWindowScheduler,
  HttpStageTransport,
  StageHopError,
  SwarmPipelineCoordinator,
  SwarmRouter,
  buildHopWitnessFields,
  createReferenceStageExecutor,
  createSwarmHopHandler,
  encodeSwarmHopHeaderJson,
  type SwarmManifest,
  type SwarmPeerDescriptor,
  type SwarmStageState,
} from '../src/index.js';

const D_MODEL = 64;
const WITNESS_DIGEST = 'a'.repeat(64);
const INSTANCE_HEX = 'b'.repeat(32);

function makeManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: 'Qwen/Qwen3-235B-A22B',
    modelCommitSha: 'c'.repeat(40),
    totalLayers: 48,
    dModel: D_MODEL,
    createdAtMs: 1_765_000_000_000,
    stages: [
      { stageIndex: 0, startLayer: 0, endLayer: 15, minVramMib: 16_000, requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16', weightShardSha256: '1'.repeat(64) },
      { stageIndex: 1, startLayer: 16, endLayer: 31, minVramMib: 16_000, requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16', weightShardSha256: '2'.repeat(64) },
      { stageIndex: 2, startLayer: 32, endLayer: 47, minVramMib: 16_000, requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16', weightShardSha256: '3'.repeat(64) },
    ],
  };
}

function rawRequest(
  port: number,
  options: { method?: string; path?: string; headers?: Record<string, string>; body?: Buffer | Uint8Array },
): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: Buffer }> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { hostname: '127.0.0.1', port, method: options.method ?? 'POST', path: options.path ?? '/v1/swarm/hop', headers: options.headers, agent: false },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => resolve({ status: res.statusCode ?? 0, headers: res.headers, body: Buffer.concat(chunks) }));
      },
    );
    req.on('error', reject);
    if (options.body) req.write(options.body);
    req.end();
  });
}

test('createSwarmHopHandler executes full 3-stage pipeline over real HTTP with P-256 witness signing and buffer zeroization', async () => {
  const manifest = makeManifest();
  const router = new SwarmRouter();
  const capturedInputs: Float32Array[] = [];
  const capturedOutputs: Float32Array[] = [];
  const k0 = generateWitnessKeyPair();
  const k1 = generateWitnessKeyPair();
  const k2 = generateWitnessKeyPair();

  const ref0 = createReferenceStageExecutor({ isFinalStage: false });
  const ref1 = createReferenceStageExecutor({ isFinalStage: false });
  const ref2 = createReferenceStageExecutor({ isFinalStage: true, tokenPrefix: 'hop_' });

  const h0 = createSwarmHopHandler({
    stageIndex: 0,
    path: '/s0/v1/swarm/hop',
    apiKey: 'secret-swarm-key',
    witness: { signer: k0, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
    async executor(input) {
      capturedInputs.push(input.activations);
      const out = await ref0(input);
      capturedOutputs.push(out.activations);
      return out;
    },
  });
  const h1 = createSwarmHopHandler({
    stageIndex: 1,
    path: '/s1/v1/swarm/hop',
    apiKey: 'secret-swarm-key',
    witness: { signer: k1, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
    executor: ref1,
  });
  const h2 = createSwarmHopHandler({
    stageIndex: 2,
    path: '/s2/v1/swarm/hop',
    apiKey: 'secret-swarm-key',
    witness: { signer: k2, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 1 },
    executor: ref2,
  });

  const server = http.createServer((req, res) => {
    const url = req.url ?? '';
    if (url.startsWith('/s0/')) void h0(req, res);
    else if (url.startsWith('/s1/')) void h1(req, res);
    else if (url.startsWith('/s2/')) void h2(req, res);
    else res.writeHead(404).end();
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  try {
    const makePeer = (id: string, stageIndex: number, pubHex: string): SwarmPeerDescriptor => ({
      peerId: id, endpoint: `http://127.0.0.1:${port}/s${stageIndex}`, backend: 'mlx_tf', region: 'lan',
      stageIndex, stageState: 'active', freeMemMib: 64_000, ecoMode: false, rttMs: 2,
      witnessVerified: true, signingPubkeyHex: pubHex, expectedWitnessDigestHex: WITNESS_DIGEST,
      tokensPerSec: 120, lastSeenMs: Date.now(),
    });
    router.registerPeer(makePeer('hop-s0', 0, k0.publicKeyHex));
    router.registerPeer(makePeer('hop-s1', 1, k1.publicKeyHex));
    router.registerPeer(makePeer('hop-s2', 2, k2.publicKeyHex));

    const transport = new HttpStageTransport({ allowPrivateAddresses: true, apiKey: 'secret-swarm-key' });
    const coord = new SwarmPipelineCoordinator(manifest, router, transport, {
      waveSize: 2, shadowSampleRate: 0, probeRate: 0, requireWitnessReceipts: true,
    });
    const init = new Float32Array(2 * D_MODEL).fill(0.5);
    const res = await coord.execute({ initialActivations: init, promptTokens: 2, maxTokens: 4 });
    assert.deepEqual(res.tokens, ['hop_0', 'hop_1', 'hop_2', 'hop_3']);
    assert.equal(res.witnessReceiptsVerified, 6);
    assert.ok(capturedInputs.length === 2 && capturedOutputs.length === 2);
    for (const buf of [...capturedInputs, ...capturedOutputs]) {
      assert.ok(buf.every((v) => v === 0), 'Handler must zeroize input and output activation buffers in finally');
    }
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('createSwarmHopHandler enforces Host guard, auth, content-type, frame limits, and live ComputeWindowScheduler 503 draining/paused', async () => {
  // Monday 2026-06-15 09:00..17:00 UTC with 120s drain lead
  let currentNowMs = Date.parse('2026-06-15T12:00:00Z');
  const scheduler = new ComputeWindowScheduler([
    { days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 120 },
  ]);
  let manualOverride: SwarmStageState | null = null;
  const handler = createSwarmHopHandler({
    stageIndex: 0,
    apiKey: 'tok-123',
    maxFrameBytes: 512,
    scheduler: undefined,
    stageState: () => manualOverride ?? scheduler.currentStageState(new Date(currentNowMs)),
    executor: createReferenceStageExecutor({ isFinalStage: true }),
  });

  const server = http.createServer((req, res) => { void handler(req, res); });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  try {
    const validFrame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(0x11),
      stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(D_MODEL).fill(0.25)),
    });
    const baseHeaders = {
      host: `127.0.0.1:${port}`,
      authorization: 'Bearer tok-123',
      'content-type': 'application/octet-stream',
    };

    // 403 forbidden non-loopback Host header
    const badHost = await rawRequest(port, { headers: { ...baseHeaders, host: 'evil.attacker.example' }, body: validFrame });
    assert.equal(badHost.status, 403);

    // 401 bad API key
    const badAuth = await rawRequest(port, { headers: { ...baseHeaders, authorization: 'Bearer wrong' }, body: validFrame });
    assert.equal(badAuth.status, 401);

    // 405 GET not allowed
    const badMethod = await rawRequest(port, { method: 'GET', headers: baseHeaders });
    assert.equal(badMethod.status, 405);

    // 415 wrong content-type
    const badCt = await rawRequest(port, { headers: { ...baseHeaders, 'content-type': 'application/json' }, body: validFrame });
    assert.equal(badCt.status, 415);

    // 413 frame exceeding maxFrameBytes (512)
    const tooLarge = await rawRequest(port, { headers: baseHeaders, body: Buffer.alloc(600, 1) });
    assert.equal(tooLarge.status, 413);

    // 400 corrupt TF-ACT frame
    const badFrame = await rawRequest(port, { headers: baseHeaders, body: Buffer.from('not-a-frame') });
    assert.equal(badFrame.status, 400);

    // 200 active circuit 0x11 established while active
    const okWave0 = await rawRequest(port, { headers: baseHeaders, body: validFrame });
    assert.equal(okWave0.status, 200);
    assert.equal(okWave0.headers['x-tf-stage-state'], 'active');

    // Enter STAGE_DRAINING at 16:58:30Z (90s before 17:00 pause)
    currentNowMs = Date.parse('2026-06-15T16:58:30Z');
    // New circuit (0x22) rejected with 503 + x-tf-stage-state: draining
    const newCircuitFrame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(0x22),
      stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(D_MODEL).fill(0.25)),
    });
    const rejectNew = await rawRequest(port, { headers: baseHeaders, body: newCircuitFrame });
    assert.equal(rejectNew.status, 503);
    assert.equal(rejectNew.headers['x-tf-stage-state'], 'draining');

    // Existing in-flight circuit (0x11) allowed to finish with 200 + x-tf-stage-state: draining
    const contFrame = encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(0x11),
      stageFrom: 0, stageTo: 0, posOffset: 1, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(D_MODEL).fill(0.25)),
    });
    const okDrainingInFlight = await rawRequest(port, { headers: baseHeaders, body: contFrame });
    assert.equal(okDrainingInFlight.status, 200);
    assert.equal(okDrainingInFlight.headers['x-tf-stage-state'], 'draining');

    // Enter STAGE_PAUSED at 17:00:00Z -> 503 + x-tf-stage-state: paused for all requests
    currentNowMs = Date.parse('2026-06-15T17:00:00Z');
    const pausedRes = await rawRequest(port, { headers: baseHeaders, body: contFrame });
    assert.equal(pausedRes.status, 503);
    assert.equal(pausedRes.headers['x-tf-stage-state'], 'paused');
    manualOverride = null;
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('Audit 1 P1-5: hop-server blocks reused-circuit posOffset=0 while draining, expires circuit TTL, and re-evaluates liveState post-upload', async () => {
  let currentNowMs = 1_000_000;
  let state: SwarmStageState = 'active';
  const handler = createSwarmHopHandler({
    stageIndex: 0,
    circuitTtlMs: 5_000,
    nowMs: () => currentNowMs,
    stageState: () => state,
    executor: createReferenceStageExecutor({ isFinalStage: true }),
  });

  const server = http.createServer((req, res) => { void handler(req, res); });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  try {
    const mkFrame = (cidByte: number, posOffset: number): Uint8Array => encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(cidByte),
      stageFrom: 0, stageTo: 0, posOffset, seqLen: 1, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(D_MODEL).fill(0.25)),
    });
    const headers = { host: `127.0.0.1:${port}`, 'content-type': 'application/octet-stream' };

    // Establish circuit 0x33 while active
    const initRes = await rawRequest(port, { headers, body: mkFrame(0x33, 0) });
    assert.equal(initRes.status, 200);
    assert.equal(initRes.headers['x-tf-stage-state'], 'active');

    // Enter draining: reused circuit 0x33 with posOffset=0 MUST be rejected with 503!
    state = 'draining';
    currentNowMs += 1_000;
    const reusedNewPrompt = await rawRequest(port, { headers, body: mkFrame(0x33, 0) });
    assert.equal(reusedNewPrompt.status, 503);
    assert.equal(reusedNewPrompt.headers['x-tf-stage-state'], 'draining');

    // Genuine continuation (posOffset > 0) for known circuit 0x33 succeeds and refreshes TTL
    const contOk = await rawRequest(port, { headers, body: mkFrame(0x33, 1) });
    assert.equal(contOk.status, 200);
    assert.equal(contOk.headers['x-tf-stage-state'], 'draining');

    // Advance clock past circuitTtlMs (5_000ms) -> circuit 0x33 pruned -> continuation now rejected with 503!
    currentNowMs += 5_001;
    const expiredCircuit = await rawRequest(port, { headers, body: mkFrame(0x33, 2) });
    assert.equal(expiredCircuit.status, 503);
    assert.equal(expiredCircuit.headers['x-tf-stage-state'], 'draining');

    // Mid-upload transition from active -> paused rejected with 503 after body decode
    state = 'active';
    const sendMidUploadTransition = (frame: Uint8Array, nextState: SwarmStageState): Promise<{ status: number; headers: http.IncomingHttpHeaders }> =>
      new Promise((resolve, reject) => {
        const req = http.request(
          { hostname: '127.0.0.1', port, method: 'POST', path: '/v1/swarm/hop', headers, agent: false },
          (res) => {
            res.resume();
            res.on('end', () => resolve({ status: res.statusCode ?? 0, headers: res.headers }));
          },
        );
        req.on('error', reject);
        req.write(frame.subarray(0, 32));
        setTimeout(() => {
          state = nextState;
          req.end(frame.subarray(32));
        }, 25);
      });

    const midPause = await sendMidUploadTransition(mkFrame(0x44, 0), 'paused');
    assert.equal(midPause.status, 503);
    assert.equal(midPause.headers['x-tf-stage-state'], 'paused');

    // Mid-upload transition from active -> draining blocks posOffset=0
    state = 'active';
    const midDrainNew = await sendMidUploadTransition(mkFrame(0x55, 0), 'draining');
    assert.equal(midDrainNew.status, 503);
    assert.equal(midDrainNew.headers['x-tf-stage-state'], 'draining');

    // Mid-upload transition from active -> draining on known continuation emits liveState 'draining' header
    state = 'active';
    const estRes = await rawRequest(port, { headers, body: mkFrame(0x66, 0) });
    assert.equal(estRes.status, 200);
    const midDrainCont = await sendMidUploadTransition(mkFrame(0x66, 1), 'draining');
    assert.equal(midDrainCont.status, 200);
    assert.equal(midDrainCont.headers['x-tf-stage-state'], 'draining');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('Audit 1 P2-1/P2-2 & Duplicate Host: hop-server validates options, closes socket on chunked 413, and rejects duplicate Host headers', async () => {
  const executor = createReferenceStageExecutor({ isFinalStage: true });
  for (const badMax of [NaN, 0, -1, TF_ACT_HEADER_BYTES - 1, TF_ACT_MAX_FRAME_BYTES + 1, 1.5, Infinity]) {
    assert.throws(() => createSwarmHopHandler({ stageIndex: 0, executor, maxFrameBytes: badMax }));
  }
  for (const badTtl of [NaN, 0, -1, 1.5, Infinity]) {
    assert.throws(() => createSwarmHopHandler({ stageIndex: 0, executor, circuitTtlMs: badTtl }));
  }
  assert.throws(() => createSwarmHopHandler({ stageIndex: 0, executor, apiKey: '' }));

  // Duplicate Host header in req.rawHeaders rejected with 403
  const handler = createSwarmHopHandler({ stageIndex: 0, executor, maxFrameBytes: 256 });
  let dupStatus = 0;
  const fakeReq = {
    url: '/v1/swarm/hop',
    method: 'POST',
    headers: { host: '127.0.0.1:8080', 'content-type': 'application/octet-stream' },
    rawHeaders: ['Host', '127.0.0.1:8080', 'Host', 'evil.attacker.example'],
  } as unknown as http.IncomingMessage;
  const fakeRes = {
    writeHead(status: number) { dupStatus = status; return this; },
    end() { return this; },
  } as unknown as http.ServerResponse;
  await handler(fakeReq, fakeRes);
  assert.equal(dupStatus, 403);

  // Chunked 413 overflow sends Connection: close and closes socket without waiting for end of chunked stream
  const server = http.createServer((req, res) => { void handler(req, res); });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;
  try {
    const rawResponse = await new Promise<{ head: string; closed: boolean }>((resolve, reject) => {
      const sock = net.connect(port, '127.0.0.1', () => {
        const chunkPayload = Buffer.alloc(300, 0x41);
        sock.write(
          `POST /v1/swarm/hop HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\n\r\n` +
          `${chunkPayload.length.toString(16)}\r\n`,
        );
        // Intentionally DO NOT send terminating 0\r\n\r\n chunk!
        sock.write(chunkPayload);
        sock.write('\r\n');
      });
      const chunks: Buffer[] = [];
      let timer = setTimeout(() => { sock.destroy(); reject(new Error('Socket did not close after chunked 413')); }, 2000);
      sock.on('data', (c) => chunks.push(c));
      sock.on('close', () => {
        clearTimeout(timer);
        resolve({ head: Buffer.concat(chunks).toString('utf8'), closed: true });
      });
      sock.on('error', () => { /* RST after 413 close is acceptable */ });
    });
    assert.equal(rawResponse.closed, true);
    assert.match(rawResponse.head, /^HTTP\/1\.1 413 /);
    assert.match(rawResponse.head.toLowerCase(), /connection:\s*close/);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('Opus 1 P1-1 & P2-3: hop-server binds emittedTokensSha256, honors x-tf-prompt-tokens, and returns 409 without receipt on evicted circuit', async () => {
  const witnessKey = generateWitnessKeyPair();
  let currentNowMs = 2_000_000;
  const seenPromptTokens: Array<number | undefined> = [];
  const baseExec = createReferenceStageExecutor({ isFinalStage: true, tokenPrefix: 't_' });
  const handler = createSwarmHopHandler({
    stageIndex: 0,
    circuitTtlMs: 2_000,
    nowMs: () => currentNowMs,
    witness: { signer: witnessKey, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 3 },
    executor: async (input) => {
      seenPromptTokens.push(input.promptTokens);
      return baseExec(input);
    },
  });

  const server = http.createServer((req, res) => { void handler(req, res); });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  try {
    const mkFrame = (cidByte: number, posOffset: number, seqLen: number): Uint8Array => encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(cidByte),
      stageFrom: 0, stageTo: 0, posOffset, seqLen, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(seqLen * D_MODEL).fill(0.5)),
    });
    const baseHeaders = { host: `127.0.0.1:${port}`, 'content-type': 'application/octet-stream' };

    // 1) Unknown circuit with posOffset > 0 returns 409 circuit_state_evicted and ZERO witness receipt header!
    const unknownCont = await rawRequest(port, {
      headers: { ...baseHeaders, 'x-tf-prompt-tokens': '4' },
      body: mkFrame(0x71, 4, 2),
    });
    assert.equal(unknownCont.status, 409);
    assert.equal(unknownCont.headers['x-tf-witness-receipt'], undefined);
    assert.deepEqual(JSON.parse(unknownCont.body.toString('utf8')), {
      error: { code: 'circuit_state_evicted', message: 'Circuit KV state evicted; replay from position 0' },
    });

    // 2) Initial wave (posOffset=0, seqLen=2) with explicit x-tf-prompt-tokens: 4 signs emittedTokensSha256 & promptTokens=4
    const initRes = await rawRequest(port, {
      headers: { ...baseHeaders, 'x-tf-prompt-tokens': '4' },
      body: mkFrame(0x72, 0, 2),
    });
    assert.equal(initRes.status, 200);
    assert.equal(initRes.headers['x-tf-prompt-tokens'], '4');
    assert.equal(seenPromptTokens[0], 4);
    const outDec = decodeActivationFrame(new Uint8Array(initRes.body.buffer, initRes.body.byteOffset, initRes.body.byteLength));
    const receiptHex = String(initRes.headers['x-tf-witness-receipt']);
    const emitted = JSON.parse(Buffer.from(String(initRes.headers['x-tf-emitted-tokens']), 'base64url').toString('utf8')) as string[];
    const topk = JSON.parse(Buffer.from(String(initRes.headers['x-tf-topk-logits']), 'base64url').toString('utf8')) as Array<{ tokenId: number; logit: number }>;
    assert.deepEqual(emitted, ['t_0', 't_1']);
    const baseFields = {
      witnessHex: WITNESS_DIGEST,
      bindingHex: Buffer.from(outDec.frameSha256).toString('hex'),
      promptTokens: 4,
      completionTokens: 2,
      topkLogitSha256: hashTopkLogits([topk]),
      instanceHex: INSTANCE_HEX,
      epoch: 3,
    };
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, receiptHex, { ...baseFields, emittedTokensSha256: hashEmittedTokens(emitted) }), true);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, receiptHex, { ...baseFields, emittedTokensSha256: hashEmittedTokens(['evil_0', 't_1']) }), false);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, receiptHex, baseFields), false);

    // 3) Invalid/mismatched x-tf-prompt-tokens rejected with 400
    const badPrompt = await rawRequest(port, {
      headers: { ...baseHeaders, 'x-tf-prompt-tokens': '99' },
      body: mkFrame(0x72, 2, 1),
    });
    assert.equal(badPrompt.status, 400);

    // 4) Expire circuit TTL -> continuation returns 409 without signing a bogus receipt!
    currentNowMs += 3_000;
    const evictedCont = await rawRequest(port, {
      headers: { ...baseHeaders, 'x-tf-prompt-tokens': '4' },
      body: mkFrame(0x72, 2, 1),
    });
    assert.equal(evictedCont.status, 409);
    assert.equal(evictedCont.headers['x-tf-witness-receipt'], undefined);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('Opus Final Sign-Off: hop-server emits and binds x-tf-emitted-token-ids in P-256 receipts, rejects malformed headers/outputs, and catches MITM swap/strip', async () => {
  const witnessKey = generateWitnessKeyPair();
  const topk = [{ tokenId: 10, logit: 5.01 }, { tokenId: 20, logit: 5.00 }];
  let mode: 'valid' | 'bad_len' | 'no_tokens' | 'bad_neg' | 'bad_float' = 'valid';
  const handler = createSwarmHopHandler({
    stageIndex: 0,
    witness: { signer: witnessKey, witnessDigestHex: WITNESS_DIGEST, instanceHex: INSTANCE_HEX, epoch: 5 },
    executor: ({ activations }) => {
      const out = new Float32Array(activations.length);
      for (let i = 0; i < activations.length; i++) out[i] = activations[i]!;
      if (mode === 'bad_len') return { activations: out, emittedTokens: ['Hello', 'Paris'], emittedTokenIds: [5], topkLogits: topk };
      if (mode === 'no_tokens') return { activations: out, emittedTokenIds: [5, 10], topkLogits: topk };
      if (mode === 'bad_neg') return { activations: out, emittedTokens: ['Hello', 'Paris'], emittedTokenIds: [-1, 10], topkLogits: topk };
      if (mode === 'bad_float') return { activations: out, emittedTokens: ['Hello', 'Paris'], emittedTokenIds: [5, 10.5], topkLogits: topk };
      return { activations: out, emittedTokens: ['Hello', 'Paris'], emittedTokenIds: [5, 10], topkLogits: topk };
    },
  });

  const server = http.createServer((req, res) => { void handler(req, res); });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;

  let mitmMode: 'pass' | 'swap_ids' | 'strip_ids' | 'orphan_ids' | 'bad_len' | 'bad_neg' | 'bad_overflow' | 'bad_json' = 'pass';
  const mitmServer = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      void rawRequest(port, {
        headers: { host: `127.0.0.1:${port}`, 'content-type': 'application/octet-stream', 'x-tf-prompt-tokens': '2' },
        body: Buffer.concat(chunks),
      }).then((upstream) => {
        const hdrs: Record<string, string> = {};
        for (const [k, v] of Object.entries(upstream.headers)) {
          if (typeof v === 'string') hdrs[k] = v;
        }
        if (mitmMode === 'swap_ids') hdrs['x-tf-emitted-token-ids'] = encodeSwarmHopHeaderJson([5, 20]);
        else if (mitmMode === 'strip_ids') delete hdrs['x-tf-emitted-token-ids'];
        else if (mitmMode === 'orphan_ids') delete hdrs['x-tf-emitted-tokens'];
        else if (mitmMode === 'bad_len') hdrs['x-tf-emitted-token-ids'] = encodeSwarmHopHeaderJson([5]);
        else if (mitmMode === 'bad_neg') hdrs['x-tf-emitted-token-ids'] = encodeSwarmHopHeaderJson([-1, 10]);
        else if (mitmMode === 'bad_overflow') hdrs['x-tf-emitted-token-ids'] = encodeSwarmHopHeaderJson([5, 0x1_0000_0000]);
        else if (mitmMode === 'bad_json') hdrs['x-tf-emitted-token-ids'] = encodeSwarmHopHeaderJson({ not: 'array' });
        res.writeHead(upstream.status, hdrs);
        res.end(upstream.body);
      });
    });
  });
  await new Promise<void>((resolve) => mitmServer.listen(0, '127.0.0.1', () => resolve()));
  const { port: mitmPort } = mitmServer.address() as AddressInfo;

  try {
    const mkFrame = (cidByte: number): Uint8Array => encodeActivationFrame({
      circuitId: new Uint8Array(16).fill(cidByte),
      stageFrom: 0, stageTo: 0, posOffset: 0, seqLen: 2, dModel: D_MODEL,
      dtype: TF_ACT_DTYPE.BF16, payload: encodeBf16(new Float32Array(2 * D_MODEL).fill(0.5)),
    });
    const baseHeaders = { host: `127.0.0.1:${port}`, 'content-type': 'application/octet-stream', 'x-tf-prompt-tokens': '2' };

    // 1) Valid emittedTokenIds emitted in header and cryptographically bound in P-256 witness receipt
    const okRes = await rawRequest(port, { headers: baseHeaders, body: mkFrame(0x81) });
    assert.equal(okRes.status, 200);
    const decodedIds = JSON.parse(Buffer.from(String(okRes.headers['x-tf-emitted-token-ids']), 'base64url').toString('utf8')) as number[];
    assert.deepEqual(decodedIds, [5, 10]);
    const outDec = decodeActivationFrame(new Uint8Array(okRes.body.buffer, okRes.body.byteOffset, okRes.body.byteLength));
    const receiptHex = String(okRes.headers['x-tf-witness-receipt']);
    const baseFields = {
      witnessHex: WITNESS_DIGEST,
      bindingHex: Buffer.from(outDec.frameSha256).toString('hex'),
      promptTokens: 2,
      completionTokens: 2,
      topkLogitSha256: hashTopkLogits([topk]),
      instanceHex: INSTANCE_HEX,
      epoch: 5,
    };
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, receiptHex, { ...baseFields, emittedTokensSha256: hashEmittedTokens(['Hello', 'Paris'], [5, 10]) }), true);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, receiptHex, { ...baseFields, emittedTokensSha256: hashEmittedTokens(['Hello', 'Paris'], [5, 20]) }), false);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, receiptHex, { ...baseFields, emittedTokensSha256: hashEmittedTokens(['Hello', 'Paris']) }), false);

    // 2) Server rejects invalid executor emittedTokenIds with 500 and zero receipt header
    for (const badMode of ['bad_len', 'no_tokens', 'bad_neg', 'bad_float'] as const) {
      mode = badMode;
      const badRes = await rawRequest(port, { headers: baseHeaders, body: mkFrame(0x82) });
      assert.equal(badRes.status, 500, `Executor mode ${badMode} must fail with 500`);
      assert.equal(badRes.headers['x-tf-emitted-token-ids'], undefined);
      assert.equal(badRes.headers['x-tf-witness-receipt'], undefined);
    }
    mode = 'valid';

    // 3) HttpStageTransport parses x-tf-emitted-token-ids and buildHopWitnessFields catches swap/strip
    const transport = new HttpStageTransport({ allowPrivateAddresses: true });
    const peer: SwarmPeerDescriptor = {
      peerId: 'ids-p0', endpoint: `http://127.0.0.1:${mitmPort}`, backend: 'mlx_tf', region: 'lan',
      stageIndex: 0, stageState: 'active', freeMemMib: 64_000, ecoMode: false, rttMs: 2,
      witnessVerified: true, signingPubkeyHex: witnessKey.publicKeyHex, expectedWitnessDigestHex: WITNESS_DIGEST,
      tokensPerSec: 120, lastSeenMs: Date.now(),
    };
    const hopPass = await transport.executeHop(peer, mkFrame(0x83), 2000, undefined, { promptTokens: 2 });
    assert.deepEqual(hopPass.emittedTokens, ['Hello', 'Paris']);
    assert.deepEqual(hopPass.emittedTokenIds, [5, 10]);
    const decPass = decodeActivationFrame(hopPass.frame);
    const fieldsPass = buildHopWitnessFields(decPass, hopPass, 2, 2);
    assert.ok(fieldsPass !== null);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, hopPass.witnessReceiptHex!, fieldsPass!), true);

    mitmMode = 'swap_ids';
    const hopSwap = await transport.executeHop(peer, mkFrame(0x84), 2000, undefined, { promptTokens: 2 });
    assert.deepEqual(hopSwap.emittedTokenIds, [5, 20]);
    const fieldsSwap = buildHopWitnessFields(decodeActivationFrame(hopSwap.frame), hopSwap, 2, 2);
    assert.ok(fieldsSwap !== null);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, hopSwap.witnessReceiptHex!, fieldsSwap!), false, 'Swapping x-tf-emitted-token-ids must break P-256 signature');

    mitmMode = 'strip_ids';
    const hopStrip = await transport.executeHop(peer, mkFrame(0x85), 2000, undefined, { promptTokens: 2 });
    assert.equal(hopStrip.emittedTokenIds, undefined);
    const fieldsStrip = buildHopWitnessFields(decodeActivationFrame(hopStrip.frame), hopStrip, 2, 2);
    assert.ok(fieldsStrip !== null);
    assert.equal(verifyWitnessReceipt(witnessKey.publicKeyHex, hopStrip.witnessReceiptHex!, fieldsStrip!), false, 'Stripping x-tf-emitted-token-ids must break P-256 signature');

    // 4) Malformed x-tf-emitted-token-ids headers rejected fail-closed by transport-headers
    for (const badMitm of ['orphan_ids', 'bad_len', 'bad_neg', 'bad_overflow', 'bad_json'] as const) {
      mitmMode = badMitm;
      await assert.rejects(
        () => transport.executeHop(peer, mkFrame(0x86), 2000, undefined, { promptTokens: 2 }),
        (err: unknown) => err instanceof StageHopError && err.code === 'InvalidResponse',
        `Header fault ${badMitm} must throw StageHopError(InvalidResponse)`,
      );
    }
  } finally {
    await new Promise<void>((resolve) => mitmServer.close(() => resolve()));
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
