import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import { chmod, lstat, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  ZeroLogLogger,
  generateE2eKeyPair,
  sealRequest,
  verifyEngineE2eKeyAnnouncement,
  verifyWitnessDocument,
} from '@tensorfold/core';
import {
  createBlindedVoucherRequest,
  generateVoucherIssuerKeys,
  signBlindedVoucher,
  solveChallenge,
  unblindVoucherSignature,
  type HashcashChallenge,
} from '@tensorfold/privacy';
import type { SwarmManifest } from '@tensorfold/swarm';
import {
  TensorFoldServe,
  encodePowHeader,
  encodeVoucherHeader,
} from '../src/index.js';
import { loadServeConfigFile, parseCliArgs } from '../src/cli.js';
import { startMockEngine } from './helpers.js';

const TEST_MANIFEST: SwarmManifest = {
  version: 1,
  modelId: 'swarm-405b-sharded',
  modelCommitSha: 'a'.repeat(40),
  totalLayers: 80,
  dModel: 8192,
  createdAtMs: 1_700_000_000_000,
  stages: [
    {
      stageIndex: 0,
      startLayer: 0,
      endLayer: 39,
      minVramMib: 24576,
      preferredBackends: ['cuda'],
      requiredDtypeWan: 'int8_blk64',
      requiredDtypeLan: 'bf16',
      weightShardSha256: '1'.repeat(64),
    },
    {
      stageIndex: 1,
      startLayer: 40,
      endLayer: 79,
      minVramMib: 24576,
      preferredBackends: ['mlx_tf'],
      requiredDtypeWan: 'int8_blk64',
      requiredDtypeLan: 'bf16',
      weightShardSha256: '2'.repeat(64),
    },
  ],
};

describe('TensorFoldServe end-to-end HTTP server, streaming SSE, E2EE v4, 413, abort & zero-log', () => {
  it('serves discovery endpoints, SSE streaming, E2EE pass-through, swarm routing, 413, abort cancel & zero logs', async () => {
    const SECRET_BEARER = 'tf-super-secret-bearer-token-777';
    const SECRET_PROMPT = 'SUPER_SECRET_USER_PROMPT_999';
    const SECRET_REPLY = 'SECRET_MODEL_REPLY_888';
    const FAKE_CLIENT_IP = '203.0.113.42';

    const logLines: string[] = [];
    const logger = new ZeroLogLogger({
      service: 'tensorfold-serve-test',
      onForbiddenKey: 'throw',
      sink: (line) => { logLines.push(line); },
    });

    let slowStreamAborted!: () => void;
    const slowAbortSignal = new Promise<void>((r) => { slowStreamAborted = r; });

    const cudaEngine = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      maxParallel: 4,
      witnessDigest: 'd'.repeat(64),
      onInference: async (req, body, res) => {
        const text = body.toString('utf8');
        if (text.includes('TRIGGER_SLOW_ABORT')) {
          res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' });
          res.write('data: {"choices":[{"delta":{"content":"started"}}]}\n\n');
          const interval = setInterval(() => {
            if (!res.destroyed) res.write(': keepalive\n\n');
          }, 25);
          res.once('close', () => {
            clearInterval(interval);
            if (!res.writableEnded) slowStreamAborted();
          });
          return;
        }
        if (text.includes('TRIGGER_UPSTREAM_500')) {
          res.writeHead(500, { 'content-type': 'text/plain' });
          res.end('INTERNAL_STACK_10.42.10.11_SECRET_LEAK');
          return;
        }
        res.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          ...(req.headers['x-tensorfold-e2e-v4'] ? { 'x-tensorfold-e2e-v4': '1', 'x-tensorfold-response-salt': 'f'.repeat(32) } : {}),
        });
        res.write(`data: ${JSON.stringify({ id: 'chatcmpl-1', choices: [{ delta: { content: SECRET_REPLY } }] })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      },
    });

    const mlxEngine = await startMockEngine({
      backend: 'mlx_tf',
      model: 'qwen-32b',
      maxParallel: 2,
      unixSocket: true,
      witnessDigest: 'e'.repeat(64),
    });

    const serve = new TensorFoldServe({
      logger,
      swarmHandler: async (ctx) => {
        ctx.res.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          'x-tensorfold-stage-state': ctx.stageState,
          'x-tensorfold-backend': 'cuda',
        });
        ctx.res.write(`data: ${JSON.stringify({ model: ctx.model, swarm: true })}\n\n`);
        ctx.res.write('data: [DONE]\n\n');
        ctx.res.end();
      },
      config: {
        host: '127.0.0.1',
        port: 0,
        maxRequestBytes: 2048,
        maxResponseBytes: 1024 * 1024,
        requestTimeoutMs: 10_000,
        drainTimeoutMs: 2000,
        auth: {
          bearerKeys: [SECRET_BEARER],
          hashcash: { secret: 'pow-secret-key-at-least-16-bytes', difficultyBits: 8, ttlMs: 60_000 },
        },
        backends: [
          { id: 'cuda-01', kind: 'http', baseUrl: cudaEngine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'], backendHint: 'cuda' },
          { id: 'mlx-01', kind: 'unix', socketPath: mlxEngine.socketPath, models: ['qwen-32b'], backendHint: 'mlx_tf' },
          { id: 'swarm-01', kind: 'swarm', models: ['swarm-405b-sharded'], backendHint: 'cuda', swarmManifest: TEST_MANIFEST },
        ],
      },
    });

    try {
      const addr = await serve.start();
      assert.ok(addr.url);

      // 1. GET /healthz
      const healthRes = await fetch(`${addr.url}/healthz`);
      assert.equal(healthRes.status, 200);
      assert.deepEqual(await healthRes.json(), { status: 'ok', activeBackends: 3, stageState: 'STAGE_ACTIVE' });

      // 2. GET /v1/models (cuda + mlx_tf + swarm manifest)
      const modelsRes = await fetch(`${addr.url}/v1/models`);
      assert.equal(modelsRes.status, 200);
      const modelsBody = (await modelsRes.json()) as { object: string; data: Array<{ id: string; backends: string[]; swarm: boolean; manifest_hash?: string }> };
      assert.equal(modelsBody.object, 'list');
      assert.deepEqual(modelsBody.data.map((m) => m.id), ['llama-70b', 'qwen-32b', 'swarm-405b-sharded']);
      const swarmModel = modelsBody.data.find((m) => m.id === 'swarm-405b-sharded')!;
      assert.equal(swarmModel.swarm, true);
      assert.ok(swarmModel.manifest_hash && swarmModel.manifest_hash.length === 64);

      // 3. GET /v1/capabilities
      const capsRes = await fetch(`${addr.url}/v1/capabilities`);
      assert.equal(capsRes.status, 200);
      const capsBody = (await capsRes.json()) as Record<string, unknown>;
      assert.deepEqual(capsBody.backends, ['cuda', 'mlx_tf']);
      assert.equal(capsBody.max_parallel, 7); // 4 + 2 + 1 (swarm)
      assert.equal(capsBody.e2e_v4, true);
      assert.equal(capsBody.tf_act_v1, true);
      assert.equal(capsBody.stage_state, 'STAGE_ACTIVE');
      assert.equal(capsBody.zero_log, true);

      // 4. GET /v1/execution/witness?model=qwen-32b
      const witRes = await fetch(`${addr.url}/v1/execution/witness?model=qwen-32b`);
      assert.equal(witRes.status, 200);
      assert.equal(witRes.headers.get('x-tensorfold-backend'), 'mlx_tf');
      assert.equal(witRes.headers.get('x-tensorfold-witness-digest'), 'e'.repeat(64));
      const witDoc = await witRes.json();
      assert.equal(verifyWitnessDocument(witDoc).ok, true);

      // 5. GET /v1/e2e/key?model=llama-70b (proxied & P-256 verified)
      const keyRes = await fetch(`${addr.url}/v1/e2e/key?model=llama-70b`);
      assert.equal(keyRes.status, 200);
      assert.equal(keyRes.headers.get('x-tensorfold-backend'), 'cuda');
      const keyDoc = await keyRes.json();
      const verifiedKey = verifyEngineE2eKeyAnnouncement(keyDoc, {
        expectedWitness: 'd'.repeat(64),
        expectedSigningPubkey: cudaEngine.signingPubkeyHex,
      });
      assert.equal(verifiedKey.ok, true);

      // 6. Unauthenticated POST fails closed (401)
      const unauth = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b', messages: [] }),
      });
      assert.equal(unauth.status, 401);

      // 7. Streaming SSE /v1/chat/completions with Bearer auth + E2EE v4 opaque pass-through
      const buyerEpk = '1'.repeat(64);
      const respSalt = '2'.repeat(32);
      const chatRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          authorization: `Bearer ${SECRET_BEARER}`,
          'x-forwarded-for': FAKE_CLIENT_IP,
          cookie: 'session=secret-cookie-value',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyerEpk,
          'x-tensorfold-response-salt': respSalt,
        },
        body: JSON.stringify({ model: 'llama-70b', messages: [{ role: 'user', content: SECRET_PROMPT }], stream: true }),
      });
      assert.equal(chatRes.status, 200);
      assert.equal(chatRes.headers.get('x-tensorfold-stage-state'), 'STAGE_ACTIVE');
      assert.equal(chatRes.headers.get('x-tensorfold-backend'), 'cuda');
      assert.equal(chatRes.headers.get('x-tensorfold-witness-digest'), 'd'.repeat(64));
      assert.equal(chatRes.headers.get('x-tensorfold-e2e-v4'), '1');
      assert.equal(chatRes.headers.get('x-tensorfold-response-salt'), 'f'.repeat(32));
      assert.equal(chatRes.headers.get('cache-control'), 'no-store');
      const sseText = await chatRes.text();
      assert.match(sseText, new RegExp(SECRET_REPLY));
      assert.match(sseText, /\[DONE\]/);

      // Verify E2EE headers reached engine opaquely & identifying headers were stripped
      const lastUpstreamHeaders = cudaEngine.receivedHeaders[cudaEngine.receivedHeaders.length - 1]!;
      assert.equal(lastUpstreamHeaders['x-tensorfold-e2e-v4'], '1');
      assert.equal(lastUpstreamHeaders['x-tensorfold-buyer-epk'], buyerEpk);
      assert.equal(lastUpstreamHeaders['x-tensorfold-response-salt'], respSalt);
      assert.equal(lastUpstreamHeaders['x-forwarded-for'], undefined);
      assert.equal(lastUpstreamHeaders.authorization, undefined);
      assert.equal(lastUpstreamHeaders.cookie, undefined);

      // 8. GET /v1/pow/challenge -> solve -> POST /v1/responses authenticated with Hashcash PoW
      const powChallengeRes = await fetch(`${addr.url}/v1/pow/challenge`);
      assert.equal(powChallengeRes.status, 200);
      const challenge = (await powChallengeRes.json()) as HashcashChallenge;
      const solved = solveChallenge(challenge, 200_000);
      const powRes = await fetch(`${addr.url}/v1/responses`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': encodePowHeader(challenge, solved.counter) },
        body: JSON.stringify({ model: 'qwen-32b', input: SECRET_PROMPT }),
      });
      assert.equal(powRes.status, 200);
      assert.equal(powRes.headers.get('x-tensorfold-backend'), 'mlx_tf');
      assert.match(await powRes.text(), /mlx_tf/);

      // 9. Swarm pipeline route via pluggable swarmHandler
      const swarmRes = await fetch(`${addr.url}/v1/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${SECRET_BEARER}` },
        body: JSON.stringify({ model: 'swarm-405b-sharded', prompt: SECRET_PROMPT }),
      });
      assert.equal(swarmRes.status, 200);
      assert.match(await swarmRes.text(), /"swarm":true/);

      // 10. 413 oversized body rejection (exceeds maxRequestBytes = 2048)
      const bigBody = JSON.stringify({ model: 'llama-70b', prompt: 'x'.repeat(3000) });
      const tooBig = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${SECRET_BEARER}` },
        body: bigBody,
      });
      assert.equal(tooBig.status, 413);

      // 11. Upstream 500 error body MUST NOT leak to client
      const errRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${SECRET_BEARER}` },
        body: JSON.stringify({ model: 'llama-70b', messages: [{ role: 'user', content: 'TRIGGER_UPSTREAM_500' }] }),
      });
      assert.equal(errRes.status, 502);
      const errText = await errRes.text();
      assert.ok(!errText.includes('INTERNAL_STACK'));
      assert.ok(!errText.includes('10.42.10.11'));

      // 12. Client-abort immediately cancels upstream request
      const abortCtrl = new AbortController();
      const abortFetch = fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${SECRET_BEARER}` },
        body: JSON.stringify({ model: 'llama-70b', messages: [{ role: 'user', content: 'TRIGGER_SLOW_ABORT' }] }),
        signal: abortCtrl.signal,
      });
      const slowRes = await abortFetch;
      const reader = slowRes.body!.getReader();
      const first = await reader.read();
      assert.equal(first.done, false);
      abortCtrl.abort();
      await reader.cancel().catch(() => {});
      await Promise.race([
        slowAbortSignal,
        new Promise<never>((_res, rej) => setTimeout(() => rej(new Error('Upstream was not aborted promptly')), 2000)),
      ]);
      assert.ok(cudaEngine.abortedCount() >= 1);

      // 13. Zero-Log Audit: assert ZERO prompts, replies, bearer tokens, or IPs in captured logs
      assert.ok(logLines.length > 0);
      const combinedLogs = logLines.join('\n');
      assert.ok(!combinedLogs.includes(SECRET_PROMPT), 'Prompt leaked into logs!');
      assert.ok(!combinedLogs.includes(SECRET_REPLY), 'Reply leaked into logs!');
      assert.ok(!combinedLogs.includes(SECRET_BEARER), 'Bearer token leaked into logs!');
      assert.ok(!combinedLogs.includes(FAKE_CLIENT_IP), 'Client IP leaked into logs!');
      assert.ok(!combinedLogs.includes('127.0.0.1'), 'Internal IP leaked into logs!');
      assert.ok(!combinedLogs.includes('secret-cookie-value'), 'Cookie leaked into logs!');
    } finally {
      await serve.stop();
      await Promise.all([cudaEngine.close(), mlxEngine.close()]);
    }
  });

  it('forwards opaque binary E2EE v4 ciphertext, enforces chunked 413, and verifies live blind voucher double-spend', async () => {
    const issuer = generateVoucherIssuerKeys(2048);
    const engine = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: '9'.repeat(64),
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(body);
      },
    });
    const logger = new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} });
    const serve = new TensorFoldServe({
      logger,
      config: {
        host: '127.0.0.1',
        port: 0,
        maxRequestBytes: 1024,
        auth: { blindVouchers: { issuerPublicKey: issuer.publicKey, acceptedTiers: ['std'], acceptedEpochs: [1] } },
        backends: [{ id: 'c1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      },
    });
    try {
      const addr = await serve.start();
      const keyRes = await fetch(`${addr.url}/v1/e2e/key?model=llama-70b`);
      const verifiedKey = verifyEngineE2eKeyAnnouncement(await keyRes.json());
      if (!verifiedKey.ok) assert.fail('Expected verified E2E key');

      const buyer = generateE2eKeyPair();
      const sealed = sealRequest(
        buyer.privateKey,
        buyer.publicKey,
        verifiedKey.e2ePublicKey,
        '/v1/chat/completions',
        'llama-70b',
        '9'.repeat(64),
        Buffer.from('{"messages":[{"role":"user","content":"top-secret-e2e"}]}'),
      );
      buyer.zeroize();
      sealed.keys.zeroize();

      const req = createBlindedVoucherRequest(issuer.publicKey, 'std', 1);
      const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
      req.state.zeroize();
      const voucherHdr = encodeVoucherHeader(voucher);

      const e2eRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyer.publicKeyHex,
          'x-tensorfold-response-salt': 'a'.repeat(32),
          'x-tensorfold-model': 'llama-70b',
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(e2eRes.status, 200);
      const echoed = new Uint8Array(await e2eRes.arrayBuffer());
      assert.deepEqual(echoed, sealed.sealed);
      // Verify x-tensorfold-model reached upstream backend verbatim on opaque E2EE v4 request
      assert.equal(engine.receivedHeaders[engine.receivedHeaders.length - 1]!['x-tensorfold-model'], 'llama-70b');

      // Path-traversal / dot-segment in x-tensorfold-model MUST be rejected fail-closed (400) before forwarding
      const badModelReq = createBlindedVoucherRequest(issuer.publicKey, 'std', 1);
      const badModelVoucher = unblindVoucherSignature(
        badModelReq.state,
        signBlindedVoucher(issuer.privateKey, badModelReq.blinded),
      );
      badModelReq.state.zeroize();
      const hitsBeforeBad = engine.receivedHeaders.length;
      const badModelRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': encodeVoucherHeader(badModelVoucher),
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyer.publicKeyHex,
          'x-tensorfold-response-salt': 'a'.repeat(32),
          'x-tensorfold-model': '../evil',
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(badModelRes.status, 400);
      assert.equal(engine.receivedHeaders.length, hitsBeforeBad);

      const dotSegReq = createBlindedVoucherRequest(issuer.publicKey, 'std', 1);
      const dotSegVoucher = unblindVoucherSignature(
        dotSegReq.state,
        signBlindedVoucher(issuer.privateKey, dotSegReq.blinded),
      );
      dotSegReq.state.zeroize();
      const dotSegRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': encodeVoucherHeader(dotSegVoucher),
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyer.publicKeyHex,
          'x-tensorfold-response-salt': 'a'.repeat(32),
          'x-tensorfold-model': 'org/./evil',
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(dotSegRes.status, 400);
      assert.equal(engine.receivedHeaders.length, hitsBeforeBad);

      // Same blind voucher rejected on replay (401)
      const replay = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(replay.status, 401);

      // Fresh voucher + chunked body > 1024 bytes without Content-Length -> 413
      const req2 = createBlindedVoucherRequest(issuer.publicKey, 'std', 1);
      const voucher2 = unblindVoucherSignature(req2.state, signBlindedVoucher(issuer.privateKey, req2.blinded));
      req2.state.zeroize();
      const status413 = await new Promise<number>((resolve, reject) => {
        const clientReq = http.request(
          {
            hostname: '127.0.0.1',
            port: addr.port,
            path: '/v1/chat/completions',
            method: 'POST',
            headers: {
              'content-type': 'application/json',
              'transfer-encoding': 'chunked',
              'x-tensorfold-voucher': encodeVoucherHeader(voucher2),
            },
          },
          (res) => {
            res.resume();
            resolve(res.statusCode ?? 0);
          },
        );
        clientReq.on('error', () => { /* expected if server closes early after 413 */ });
        clientReq.write(JSON.stringify({ model: 'llama-70b', pad: 'z'.repeat(1500) }));
        clientReq.end();
        setTimeout(() => reject(new Error('Chunked 413 timed out')), 3000).unref();
      });
      assert.equal(status413, 413);
    } finally {
      await serve.stop();
      await engine.close();
    }
  });

  it('gracefully drains active streams on stop(), enforces 0600 on unixSocketPath, and parses CLI config', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => { release = r; });
    let started!: () => void;
    const streamStarted = new Promise<void>((r) => { started = r; });

    const engine = await startMockEngine({
      backend: 'vulkan_tf',
      model: 'mixtral-8x7b',
      onInference: async (_req, _body, res) => {
        res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' });
        res.write('data: {"ok":1}\n\n');
        started();
        await gate;
        res.write('data: [DONE]\n\n');
        res.end();
      },
    });
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-listen-'));
    const listenSock = join(tmpDir, 'serve.sock');
    const cfgPath = join(tmpDir, 'config.json');
    const logger = new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} });

    const serve = new TensorFoldServe({
      logger,
      config: {
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: listenSock,
        drainTimeoutMs: 5000,
        auth: {},
        backends: [{ id: 'vk-1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['mixtral-8x7b'], backendHint: 'vulkan_tf' }],
      },
    });

    try {
      const addr = await serve.start();
      assert.ok(addr.url);
      const sockStat = await lstat(listenSock);
      assert.equal(sockStat.mode & 0o777, 0o600);

      // Start stream, then trigger graceful stop() -> new request gets 503 draining while active finishes cleanly
      const activePromise = fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'mixtral-8x7b', stream: true }),
      });
      await streamStarted;

      const stopPromise = serve.stop();
      const rejected = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'mixtral-8x7b', stream: true }),
      });
      assert.equal(rejected.status, 503);
      assert.equal(rejected.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');

      release();
      const finished = await activePromise;
      assert.equal(finished.status, 200);
      assert.match(await finished.text(), /\[DONE\]/);
      await stopPromise;

      // CLI parsing & env API key hydration
      await writeFile(cfgPath, JSON.stringify({
        host: '0.0.0.0',
        port: 8080,
        backends: [{ id: 'b1', kind: 'http', baseUrl: 'http://127.0.0.1:9000', allowPrivateAddresses: true, models: ['m1'] }],
      }), 'utf8');
      const cliArgs = parseCliArgs(['--config', cfgPath, '--quiet'], {});
      assert.equal(cliArgs.configPath, cfgPath);
      assert.equal(cliArgs.quiet, true);
      const loaded = await loadServeConfigFile(cfgPath, { TENSORFOLD_API_KEY: 'env-injected-key-123' });
      assert.deepEqual(loaded.auth.bearerKeys, ['env-injected-key-123']);
    } finally {
      await serve.stop();
      await engine.close();
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('zeroizes rawBody buffer in finally, binds 0600 unix socket in 0700 dir, rejects 0755/symlink parent, and closes tcpServer on partial start failure', async () => {
    let capturedRawBody: Buffer | undefined;
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-hardening-'));
    const privateDir = join(tmpDir, 'private-dir');
    const privateSock = join(privateDir, 'serve.sock');
    const sharedDir = join(tmpDir, 'shared-dir');
    const sharedSock = join(sharedDir, 'serve.sock');
    const linkDir = join(tmpDir, 'link-dir');
    const { mkdir, symlink } = await import('node:fs/promises');
    await mkdir(privateDir, { mode: 0o700 });
    await chmod(privateDir, 0o700);
    await mkdir(sharedDir, { mode: 0o755 });
    await chmod(sharedDir, 0o755);
    await symlink(privateDir, linkDir);

    // 1. Verify rawBody zeroization + atomic 0600 unix socket inside 0700 parent directory
    const serveOk = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      swarmHandler: async (ctx) => {
        capturedRawBody = ctx.rawBody;
        assert.ok(ctx.rawBody.toString('utf8').includes('SENSITIVE_BUFFER_WIPE_TEST'));
        ctx.res.writeHead(200, { 'content-type': 'application/json' });
        ctx.res.end(JSON.stringify({ ok: true }));
      },
      config: {
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: privateSock,
        auth: {},
        backends: [{ id: 'sw-1', kind: 'swarm', models: ['swarm-405b-sharded'], swarmManifest: TEST_MANIFEST }],
      },
    });

    // 2. Verify non-0700 parent directory is rejected (P1-14)
    const serveSharedDir = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: sharedSock,
        auth: {},
        backends: [{ id: 'sw-shared', kind: 'swarm', models: ['swarm-405b-sharded'], swarmManifest: TEST_MANIFEST }],
      },
    });

    // 3. Verify symlink parent directory is rejected (P1-14)
    const serveLinkDir = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: join(linkDir, 'serve.sock'),
        auth: {},
        backends: [{ id: 'sw-link', kind: 'swarm', models: ['swarm-405b-sharded'], swarmManifest: TEST_MANIFEST }],
      },
    });

    // 4. Verify partial start failure closes TCP listener cleanly (no leaked listening socket!)
    const serveFail = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: join(tmpDir, 'does-not-exist-subdir', 'serve.sock'),
        auth: {},
        backends: [{ id: 'sw-2', kind: 'swarm', models: ['swarm-405b-sharded'], swarmManifest: TEST_MANIFEST }],
      },
    });

    try {
      const addr = await serveOk.start();
      const sockStat = await lstat(privateSock);
      assert.equal(sockStat.mode & 0o777, 0o600);

      const res = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'swarm-405b-sharded', messages: [{ role: 'user', content: 'SENSITIVE_BUFFER_WIPE_TEST' }] }),
      });
      assert.equal(res.status, 200);
      await res.text();
      assert.ok(capturedRawBody && capturedRawBody.byteLength > 0);
      assert.ok(capturedRawBody.every((b) => b === 0), 'rawBody must be zeroized in finally');

      await assert.rejects(() => serveSharedDir.start(), /0700/);
      await assert.rejects(() => serveLinkDir.start(), /symlink/i);
      await assert.rejects(() => serveFail.start());
      assert.equal(serveFail.address(), null);
      // Verify stop() is a clean no-op after failed partial start (no dangling server handles)
      await serveFail.stop();
    } finally {
      await serveOk.stop();
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});
