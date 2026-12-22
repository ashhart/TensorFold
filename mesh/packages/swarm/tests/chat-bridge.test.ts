import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import * as net from 'node:net';
import type { AddressInfo } from 'node:net';
import { ZeroLogLogger, generateWitnessKeyPair } from '@tensorfold/core';
import {
  HttpStageTransport,
  SwarmPipelineCoordinator,
  SwarmRouter,
  createReferenceStageExecutor,
  createSwarmChatBridge,
  createSwarmHopHandler,
  type SwarmManifest,
  type SwarmPeerDescriptor,
} from '../src/index.js';

const D_MODEL = 64;
const MODEL_ID = 'Qwen/Qwen3-235B-A22B';

function make2StageManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: MODEL_ID,
    modelCommitSha: 'd'.repeat(40),
    totalLayers: 32,
    dModel: D_MODEL,
    createdAtMs: 1_765_000_000_000,
    stages: [
      { stageIndex: 0, startLayer: 0, endLayer: 15, minVramMib: 16_000, requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16', weightShardSha256: '1'.repeat(64) },
      { stageIndex: 1, startLayer: 16, endLayer: 31, minVramMib: 16_000, requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16', weightShardSha256: '2'.repeat(64) },
    ],
  };
}

function postJson(
  port: number,
  body: string,
  headers: Record<string, string> = {},
  path = '/v1/chat/completions',
): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: string }> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: '127.0.0.1', port, method: 'POST', path, agent: false,
        headers: { 'content-type': 'application/json', 'content-length': String(Buffer.byteLength(body)), ...headers },
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => resolve({ status: res.statusCode ?? 0, headers: res.headers, body: Buffer.concat(chunks).toString('utf8') }));
      },
    );
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

test('createSwarmChatBridge serves OpenAI non-streaming JSON + SSE streaming with X-TensorFold-Swarm-Stages and zero prompt logging', async () => {
  const manifest = make2StageManifest();
  const router = new SwarmRouter();
  const k0 = generateWitnessKeyPair();
  const k1 = generateWitnessKeyPair();
  const vocab = ['Hello', ' ', 'from', ' ', 'TensorFold', '!'];
  const capturedActBufs: Float32Array[] = [];
  const logLines: string[] = [];
  const logger = new ZeroLogLogger({ service: 'swarm-bridge-test', onForbiddenKey: 'throw', sink: (line) => logLines.push(line) });

  const h0 = createSwarmHopHandler({
    stageIndex: 0, path: '/s0/v1/swarm/hop',
    executor: createReferenceStageExecutor({ isFinalStage: false }),
  });
  const h1 = createSwarmHopHandler({
    stageIndex: 1, path: '/s1/v1/swarm/hop',
    executor: createReferenceStageExecutor({ isFinalStage: true, emitTokenIds: true }),
  });

  const hopServer = http.createServer((req, res) => {
    if ((req.url ?? '').startsWith('/s0/')) void h0(req, res);
    else if ((req.url ?? '').startsWith('/s1/')) void h1(req, res);
    else res.writeHead(404).end();
  });
  await new Promise<void>((resolve) => hopServer.listen(0, '127.0.0.1', () => resolve()));
  const hopPort = (hopServer.address() as AddressInfo).port;

  const makePeer = (id: string, stageIndex: number, pubHex: string): SwarmPeerDescriptor => ({
    peerId: id, endpoint: `http://127.0.0.1:${hopPort}/s${stageIndex}`, backend: 'mlx_tf', region: 'lan',
    stageIndex, stageState: 'active', freeMemMib: 64_000, ecoMode: false, rttMs: 2,
    witnessVerified: true, signingPubkeyHex: pubHex, tokensPerSec: 120, lastSeenMs: Date.now(),
  });
  router.registerPeer(makePeer('cb-s0', 0, k0.publicKeyHex));
  router.registerPeer(makePeer('cb-s1', 1, k1.publicKeyHex));

  const transport = new HttpStageTransport({ allowPrivateAddresses: true });
  const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
    waveSize: 2, shadowSampleRate: 0, probeRate: 0,
  });

  const bridge = createSwarmChatBridge({
    coordinator,
    modelId: MODEL_ID,
    apiKey: 'bridge-key',
    logger,
    encodePrompt(messages) {
      const promptTokens = Math.max(1, messages.length);
      const act = new Float32Array(promptTokens * D_MODEL).fill(0.4);
      capturedActBufs.push(act);
      return { promptTokens, initialActivations: act };
    },
    decodeToken(tokenId) {
      return vocab[tokenId % vocab.length]!;
    },
  });

  const chatServer = http.createServer((req, res) => { void bridge(req, res); });
  await new Promise<void>((resolve) => chatServer.listen(0, '127.0.0.1', () => resolve()));
  const chatPort = (chatServer.address() as AddressInfo).port;

  try {
    const secretPrompt = 'TOP_SECRET_CANARY_PROMPT_98765';
    const authHeaders = { authorization: 'Bearer bridge-key' };

    // 1) Non-streaming chat.completion
    const jsonRes = await postJson(
      chatPort,
      JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: secretPrompt }], max_tokens: 4, stream: false }),
      authHeaders,
    );
    assert.equal(jsonRes.status, 200);
    assert.equal(jsonRes.headers['x-tensorfold-swarm-stages'], '2');
    assert.match(String(jsonRes.headers['x-tensorfold-swarm-circuit']), /^[0-9a-f]{32}$/);
    const parsed = JSON.parse(jsonRes.body) as {
      object: string; model: string;
      choices: Array<{ message: { role: string; content: string }; finish_reason: string }>;
      usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
    };
    assert.equal(parsed.object, 'chat.completion');
    assert.equal(parsed.model, MODEL_ID);
    assert.equal(parsed.choices[0]!.message.role, 'assistant');
    assert.equal(parsed.choices[0]!.message.content, 'Hello from ');
    assert.equal(parsed.choices[0]!.finish_reason, 'length');
    assert.deepEqual(parsed.usage, { prompt_tokens: 1, completion_tokens: 4, total_tokens: 5 });

    // 2) Streaming SSE chat.completion.chunk
    const sseRes = await postJson(
      chatPort,
      JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: secretPrompt }], max_tokens: 6, stream: true }),
      authHeaders,
    );
    assert.equal(sseRes.status, 200);
    assert.equal(sseRes.headers['x-tensorfold-swarm-stages'], '2');
    assert.ok(String(sseRes.headers['content-type']).startsWith('text/event-stream'));
    const dataLines = sseRes.body.split('\n').filter((l) => l.startsWith('data: ')).map((l) => l.slice(6));
    assert.equal(dataLines[dataLines.length - 1], '[DONE]');
    const chunks = dataLines.slice(0, -1).map((line) => JSON.parse(line) as {
      object: string;
      choices: Array<{ delta: { role?: string; content?: string }; finish_reason: string | null }>;
    });
    assert.ok(chunks.every((c) => c.object === 'chat.completion.chunk'));
    const streamedText = chunks.map((c) => c.choices[0]!.delta.content ?? '').join('');
    assert.equal(streamedText, 'Hello from TensorFold!');
    assert.equal(chunks[chunks.length - 1]!.choices[0]!.finish_reason, 'length');

    // 3) Zero prompt logging & activation buffer zeroization
    assert.equal(logLines.length, 2);
    for (const line of logLines) {
      assert.equal(line.includes(secretPrompt), false, 'Prompt content must NEVER appear in logs');
      assert.equal(line.includes('TensorFold!'), false, 'Completion text must NEVER appear in logs');
    }
    assert.equal(capturedActBufs.length, 2);
    for (const act of capturedActBufs) {
      assert.ok(act.every((v) => v === 0), 'initialActivations must be zeroized after chat bridge request');
    }

    // 4) Security guards: forbidden Host, bad auth, prototype pollution JSON, unsupported model
    const badHost = await postJson(chatPort, '{}', { ...authHeaders, host: 'evil.example' });
    assert.equal(badHost.status, 403);
    const badAuth = await postJson(chatPort, '{}', { authorization: 'Bearer nope' });
    assert.equal(badAuth.status, 401);
    const protoPollute = await postJson(
      chatPort,
      '{"__proto__":{"polluted":true},"messages":[{"role":"user","content":"hi"}]}',
      authHeaders,
    );
    assert.equal(protoPollute.status, 400);
    const badModel = await postJson(
      chatPort,
      JSON.stringify({ model: 'other/model', messages: [{ role: 'user', content: 'hi' }] }),
      authHeaders,
    );
    assert.equal(badModel.status, 400);
  } finally {
    await new Promise<void>((resolve) => chatServer.close(() => resolve()));
    await new Promise<void>((resolve) => hopServer.close(() => resolve()));
  }
});

test('Audit 1 P2-1/P2-2 & Duplicate Host: chat-bridge validates options, closes socket on chunked 413, and rejects duplicate Host headers', async () => {
  const manifest = make2StageManifest();
  const router = new SwarmRouter();
  const transport = new HttpStageTransport({ allowPrivateAddresses: true });
  const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, { waveSize: 2, shadowSampleRate: 0, probeRate: 0 });
  const baseOpts = {
    coordinator,
    modelId: MODEL_ID,
    encodePrompt: () => ({ promptTokens: 1, initialActivations: new Float32Array(D_MODEL) }),
  };

  for (const badBody of [NaN, 0, -1, 1.5, Infinity]) {
    assert.throws(() => createSwarmChatBridge({ ...baseOpts, maxBodyBytes: badBody }));
  }
  for (const badMax of [NaN, 0, -1, 1.5, Infinity]) {
    assert.throws(() => createSwarmChatBridge({ ...baseOpts, maxAllowedTokens: badMax }));
    assert.throws(() => createSwarmChatBridge({ ...baseOpts, defaultMaxTokens: badMax }));
  }
  assert.throws(() => createSwarmChatBridge({ ...baseOpts, defaultMaxTokens: 20, maxAllowedTokens: 10 }));
  assert.throws(() => createSwarmChatBridge({ ...baseOpts, apiKey: '' }));
  assert.throws(() => createSwarmChatBridge({ ...baseOpts, modelId: '' }));

  // Duplicate Host header in req.rawHeaders rejected with 403
  const bridge = createSwarmChatBridge({ ...baseOpts, maxBodyBytes: 128 });
  let dupStatus = 0;
  const fakeReq = {
    url: '/v1/chat/completions',
    method: 'POST',
    headers: { host: '127.0.0.1:8080', 'content-type': 'application/json' },
    rawHeaders: ['Host', '127.0.0.1:8080', 'Host', 'evil.example'],
  } as unknown as http.IncomingMessage;
  const fakeRes = {
    writeHead(status: number) { dupStatus = status; return this; },
    end() { return this; },
  } as unknown as http.ServerResponse;
  await bridge(fakeReq, fakeRes);
  assert.equal(dupStatus, 403);

  // Chunked 413 overflow sends Connection: close and closes socket without waiting for end of stream
  const server = http.createServer((req, res) => { void bridge(req, res); });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;
  try {
    const rawResponse = await new Promise<{ head: string; closed: boolean }>((resolve, reject) => {
      const sock = net.connect(port, '127.0.0.1', () => {
        const payload = Buffer.from('{"messages":[{"role":"user","content":"' + 'x'.repeat(200) + '"}]}');
        sock.write(
          `POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n` +
          `${payload.length.toString(16)}\r\n`,
        );
        // Intentionally DO NOT send terminating 0\r\n\r\n chunk!
        sock.write(payload);
        sock.write('\r\n');
      });
      const chunks: Buffer[] = [];
      const timer = setTimeout(() => { sock.destroy(); reject(new Error('Socket did not close after chunked 413')); }, 2000);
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
