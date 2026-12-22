import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import * as net from 'node:net';
import { chmod, lstat, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  UnixSocketError,
  ZeroLogLogger,
  generateE2eKeyPair,
  sealRequest,
  verifyEngineE2eKeyAnnouncement,
} from '@tensorfold/core';
import {
  SqliteSpentVoucherStore,
  createBlindedVoucherRequest,
  generateVoucherIssuerKeys,
  signBlindedVoucher,
  solveChallenge,
  unblindVoucherSignature,
  type SpentVoucherStoreLike,
} from '@tensorfold/privacy';
import {
  ServeAuthenticator,
  ServeConfigError,
  ServeError,
  TensorFoldServe,
  encodePowHeader,
  encodeVoucherHeader,
  parseServeConfig,
} from '../src/index.js';
import { startMockEngine } from './helpers.js';

function rawHttpRequest(
  port: number,
  rawRequest: string,
): Promise<{ statusCode: number; body: string }> {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection({ host: '127.0.0.1', port });
    const chunks: Buffer[] = [];
    const timer = setTimeout(() => {
      socket.destroy();
      reject(new Error('rawHttpRequest timed out'));
    }, 3000);
    timer.unref();
    socket.once('connect', () => socket.write(rawRequest));
    socket.on('data', (c) => chunks.push(c));
    socket.once('error', (err) => { clearTimeout(timer); reject(err); });
    socket.once('end', () => {
      clearTimeout(timer);
      const text = Buffer.concat(chunks).toString('utf8');
      const [head = '', ...rest] = text.split('\r\n\r\n');
      const match = /^HTTP\/1\.[01]\s+(\d{3})/.exec(head);
      resolve({ statusCode: match ? Number(match[1]) : 0, body: rest.join('\r\n\r\n') });
    });
  });
}

describe('P1-9: credentials never burned during STAGE_DRAINING / STAGE_PAUSED / shutdown', () => {
  it('does not burn RSA blind vouchers or Hashcash PoW solutions during compute-window drain/pause or shutdown', async () => {
    const issuer = generateVoucherIssuerKeys(2048);
    let nowMs = Date.UTC(2026, 5, 10, 9, 59, 30); // inside 60s drain lead before 10:00
    let releaseStream!: () => void;
    const streamGate = new Promise<void>((r) => { releaseStream = r; });
    let streamStarted!: () => void;
    const startedPromise = new Promise<void>((r) => { streamStarted = r; });

    const engine = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      e2eExpiresAtSeconds: Math.floor(nowMs / 1000) + 7200,
      onInference: async (_req, body, res) => {
        if (body.toString('utf8').includes('HOLD_STREAM')) {
          res.writeHead(200, { 'content-type': 'text/event-stream' });
          res.write('data: {"ok":1}\n\n');
          streamStarted();
          await streamGate;
          res.write('data: [DONE]\n\n');
          res.end();
          return;
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      },
    });

    const serve = new TensorFoldServe({
      now: () => nowMs,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        drainTimeoutMs: 3000,
        computeWindows: [
          { days: [0, 1, 2, 3, 4, 5, 6], start: '09:00', end: '10:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 60 },
          { days: [0, 1, 2, 3, 4, 5, 6], start: '10:01', end: '17:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 60 },
        ],
        auth: {
          blindVouchers: { issuerPublicKey: issuer.publicKey, tierId: 'pro', epoch: 1 },
          hashcash: { secret: 'valid-hashcash-secret-key-32-bytes!', difficultyBits: 8, ttlMs: 300_000 },
        },
        backends: [{ id: 'c1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      },
    });

    try {
      const addr = await serve.start();
      const vReq = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucher = unblindVoucherSignature(vReq.state, signBlindedVoucher(issuer.privateKey, vReq.blinded));
      vReq.state.zeroize();
      const voucherHdr = encodeVoucherHeader(voucher);

      const challenge = serve.authenticator.issuePowChallenge()!;
      const solved = solveChallenge(challenge, 200_000);
      const powHdr = encodePowHeader(challenge, solved.counter);

      // During STAGE_DRAINING (09:59:30): 503 BEFORE auth -> voucher & PoW NOT burned!
      const drainVoucherRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(drainVoucherRes.status, 503);
      assert.equal(drainVoucherRes.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const drainPowRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': powHdr },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(drainPowRes.status, 503);

      // Advance forward to STAGE_PAUSED (10:00:30): still 503 BEFORE auth -> voucher & PoW still NOT burned!
      nowMs = Date.UTC(2026, 5, 10, 10, 0, 30);
      const pausedRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(pausedRes.status, 503);
      assert.equal(pausedRes.headers.get('x-tensorfold-stage-state'), 'STAGE_PAUSED');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // Advance forward to STAGE_ACTIVE (10:01:30, +120s < 300s PoW TTL) -> exact same voucher & PoW MUST succeed!
      nowMs = Date.UTC(2026, 5, 10, 10, 1, 30);
      const okVoucher = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(okVoucher.status, 200);
      assert.equal(serve.authenticator.spentVoucherCount, 1);

      // Use PoW to open a held stream, then trigger shutdown drain
      const activeStream = fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': powHdr },
        body: JSON.stringify({ model: 'llama-70b', messages: [{ role: 'user', content: 'HOLD_STREAM' }] }),
      });
      await Promise.race([
        startedPromise,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error('Stream did not start')), 3000).unref()),
      ]);

      // Prepare a second fresh voucher, call stop(), send request during shutdown drain
      const vReq2 = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucher2 = unblindVoucherSignature(vReq2.state, signBlindedVoucher(issuer.privateKey, vReq2.blinded));
      vReq2.state.zeroize();

      const stopP = serve.stop();
      // P1-11: getPoolSnapshot reflects shuttingDown immediately!
      const drainSnap = serve.getPoolSnapshot();
      assert.equal(drainSnap.stageState, 'draining');
      assert.equal(drainSnap.headerStageState, 'STAGE_DRAINING');
      assert.equal(drainSnap.activeBackends, 0);
      assert.equal(drainSnap.totalInflight, 1);
      assert.equal(drainSnap.backends[0]!.stageState, 'draining');

      // /v1/e2e/key returns 503 cleanly during drain
      const keyDuringDrain = await fetch(`${addr.url}/v1/e2e/key?model=llama-70b`);
      assert.equal(keyDuringDrain.status, 503);
      assert.equal(keyDuringDrain.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');

      const shutdownRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': encodeVoucherHeader(voucher2) },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(shutdownRes.status, 503);
      assert.equal(shutdownRes.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');
      assert.equal(serve.authenticator.spentVoucherCount, 1);

      releaseStream();
      const finished = await activeStream;
      assert.equal(finished.status, 200);
      await finished.text();
      await stopP;

      assert.equal(serve.getPoolSnapshot().stageState, 'paused');
      assert.equal(serve.getPoolSnapshot().headerStageState, 'STAGE_PAUSED');
    } finally {
      await serve.stop();
      await engine.close();
    }
  });
});

describe('P1-10: slow-loris stalled body aborted by requestTimeoutMs and hardAbortSignal on stop()', () => {
  it('aborts a stalled slow-loris POST body on requestTimeoutMs', async () => {
    const engine = await startMockEngine({ backend: 'cuda', model: 'llama-70b' });
    const serve = new TensorFoldServe({
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        requestTimeoutMs: 150,
        drainTimeoutMs: 500,
        auth: {},
        backends: [{ id: 'c1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      },
    });
    try {
      const addr = await serve.start();
      const t0 = performance.now();
      await new Promise<void>((resolve, reject) => {
        const sock = net.createConnection({ host: '127.0.0.1', port: addr.port! });
        const guard = setTimeout(() => { sock.destroy(); reject(new Error('Slow-loris was not aborted in time')); }, 2500);
        guard.unref();
        sock.once('connect', () => {
          sock.write(
            'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{"model":',
          );
        });
        sock.once('close', () => { clearTimeout(guard); resolve(); });
        sock.on('error', () => { /* expected ECONNRESET on server destroy */ });
      });
      const elapsed = performance.now() - t0;
      assert.ok(elapsed < 1500, `Expected prompt slow-loris abort, took ${elapsed}ms`);
    } finally {
      await serve.stop();
      await engine.close();
    }
  });

  it('serve.stop() force-aborts slow-loris stalled body within drainTimeoutMs and handles concurrent stop()', async () => {
    const engine = await startMockEngine({ backend: 'cuda', model: 'llama-70b' });
    const serve = new TensorFoldServe({
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        requestTimeoutMs: 30_000,
        drainTimeoutMs: 150,
        auth: {},
        backends: [{ id: 'c1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      },
    });
    try {
      const addr = await serve.start();
      const sock = net.createConnection({ host: '127.0.0.1', port: addr.port! });
      sock.on('error', () => {});
      await new Promise<void>((resolve) => sock.once('connect', resolve));
      sock.write(
        'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{"model":',
      );
      await new Promise((r) => setTimeout(r, 40));

      const t0 = performance.now();
      await Promise.all([serve.stop(), serve.stop()]);
      const elapsed = performance.now() - t0;
      sock.destroy();
      assert.ok(elapsed < 1500, `Expected stop() to finish promptly after drainTimeoutMs, took ${elapsed}ms`);
    } finally {
      await serve.stop();
      await engine.close();
    }
  });
});

describe('P1-12: multi-backend E2EE v4 affinity, JSON envelopes, missing Content-Type & key coalescing', () => {
  it('routes E2EE requests to exact pinned backend, fails closed on mismatch/unhealthy, and handles JSON envelopes + missing Content-Type', async () => {
    let nowMs = Math.floor(Date.now() / 1000) * 1000;
    const expSec = Math.floor(nowMs / 1000) + 60;
    const plain = await startMockEngine({
      backend: 'cpu',
      model: 'llama-70b',
      e2eV4: false,
      witnessDigest: '0'.repeat(64),
      e2eExpiresAtSeconds: expSec,
    });
    const e2eA = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: 'a'.repeat(64),
      e2eExpiresAtSeconds: expSec,
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(Buffer.concat([Buffer.from('A:'), body]));
      },
    });
    const e2eB = await startMockEngine({
      backend: 'mlx_tf',
      model: 'llama-70b',
      witnessDigest: 'b'.repeat(64),
      e2eExpiresAtSeconds: expSec,
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(Buffer.concat([Buffer.from('B:'), body]));
      },
    });

    const serve = new TensorFoldServe({
      now: () => nowMs,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [
          { id: '00-plain', kind: 'http', baseUrl: plain.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'], backendHint: 'cpu' },
          { id: 'e2e-a', kind: 'http', baseUrl: e2eA.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'], backendHint: 'cuda' },
          { id: 'e2e-b', kind: 'http', baseUrl: e2eB.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'], backendHint: 'mlx_tf' },
        ],
      },
    });

    try {
      const addr = await serve.start();
      // Give e2e-a lower latency than e2e-b so default routing prefers e2e-a
      serve.pool.recordRequestLatency('00-plain', 1);
      serve.pool.recordRequestLatency('e2e-a', 5);
      serve.pool.recordRequestLatency('e2e-b', 100);

      // 1. GET /v1/e2e/key skips non-E2E '00-plain' and returns X-TensorFold-Backend-Id + X-TensorFold-Witness
      const keyRes = await fetch(`${addr.url}/v1/e2e/key?model=llama-70b`);
      assert.equal(keyRes.status, 200);
      assert.equal(keyRes.headers.get('x-tensorfold-backend-id'), 'e2e-a');
      assert.equal(keyRes.headers.get('x-tensorfold-witness'), 'a'.repeat(64));
      const keyDoc = await keyRes.json();
      assert.equal(verifyEngineE2eKeyAnnouncement(keyDoc, { nowSeconds: Math.floor(nowMs / 1000) }).ok, true);

      // 2. Concurrent /v1/e2e/key refreshes coalesce into a single upstream request
      nowMs += 56_000;
      e2eA.rotateE2eKey(expSec + 300, 2);
      const hitsBefore = e2eA.e2eKeyHits();
      const burst = await Promise.all(Array.from({ length: 8 }, () => fetch(`${addr.url}/v1/e2e/key?model=llama-70b`)));
      for (const r of burst) {
        assert.equal(r.status, 200);
        await r.json();
      }
      assert.equal(e2eA.e2eKeyHits(), hitsBefore + 1);

      // 3. Pin explicitly to slower backend e2e-b via x-tensorfold-backend-id + x-tensorfold-witness
      const buyer = generateE2eKeyPair();
      const sealed = sealRequest(
        buyer.privateKey, buyer.publicKey, Buffer.from(e2eB.e2eAnnouncement.e2e_pubkey, 'hex'),
        '/v1/chat/completions', 'llama-70b', 'b'.repeat(64), Buffer.from('{"messages":[]}'),
      );
      buyer.zeroize();
      sealed.keys.zeroize();

      const pinnedRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyer.publicKeyHex,
          'x-tensorfold-response-salt': '1'.repeat(32),
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-backend-id': 'e2e-b',
          'x-tensorfold-witness': 'b'.repeat(64),
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(pinnedRes.status, 200);
      assert.equal(pinnedRes.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.ok(Buffer.from(await pinnedRes.arrayBuffer()).subarray(0, 2).toString('utf8') === 'B:');

      // 4. Mismatched witness for pinned backend fails closed (503)
      const mismatchRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-backend-id': 'e2e-b',
          'x-tensorfold-witness': 'a'.repeat(64),
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(mismatchRes.status, 503);

      // 5. Unknown pinned backend id fails closed (404)
      const unknownRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-backend-id': 'does-not-exist',
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(unknownRes.status, 404);

      // 6. JSON E2EE v4 envelope (application/json with ciphertext & x-tensorfold-model fallback) + nested e2e_v4.model
      const jsonEnv1 = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-backend-id': 'e2e-b',
        },
        body: JSON.stringify({ e2e_v4: true, ciphertext: 'deadbeef' }),
      });
      assert.equal(jsonEnv1.status, 200);
      assert.equal(jsonEnv1.headers.get('x-tensorfold-backend-id'), 'e2e-b');

      // 7. Missing Content-Type with binary ciphertext starting with 0x7b ('{') AND missing Content-Type with JSON E2EE envelope
      const missingCtBinary = await new Promise<number>((resolve, reject) => {
        const req = http.request({
          hostname: '127.0.0.1', port: addr.port, path: '/v1/chat/completions', method: 'POST',
          headers: {
            'x-tensorfold-e2e-v4': '1',
            'x-tensorfold-model': 'llama-70b',
            'x-tensorfold-backend-id': 'e2e-b',
          },
        }, (res) => { res.resume(); resolve(res.statusCode ?? 0); });
        req.on('error', reject);
        req.end(Buffer.from([0x7b, 0xff, 0x00, 0xaa, 0xbb]));
      });
      assert.equal(missingCtBinary, 200);

      const missingCtJsonEnv = await new Promise<number>((resolve, reject) => {
        const req = http.request({
          hostname: '127.0.0.1', port: addr.port, path: '/v1/chat/completions', method: 'POST',
          headers: { 'x-tensorfold-backend-id': 'e2e-b' },
        }, (res) => { res.resume(); resolve(res.statusCode ?? 0); });
        req.on('error', reject);
        req.end(JSON.stringify({ e2e_v4: { model: 'llama-70b' }, ciphertext: 'abcd1234' }));
      });
      assert.equal(missingCtJsonEnv, 200);

      // 8. Pinned backend becomes unhealthy -> MUST fail closed (503), NOT reroute to e2e-a!
      e2eB.setFilesChanged(true);
      await serve.pool.probeBackend('e2e-b');
      const aHitsBefore = e2eA.receivedBodies.length;
      const goneRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-backend-id': 'e2e-b',
          'x-tensorfold-witness': 'b'.repeat(64),
        },
        body: Buffer.from(sealed.sealed),
      });
      assert.equal(goneRes.status, 503);
      assert.equal(e2eA.receivedBodies.length, aHitsBefore);
    } finally {
      await serve.stop();
      await Promise.all([plain.close(), e2eA.close(), e2eB.close()]);
    }
  });
});

describe('P1-13, P1-14, P1-1 & P2: Host DNS-rebinding guard, live socket preservation, IPv6 upstream & auth hardening', () => {
  it('enforces loopback Host header validation and supports allowedHosts + IPv6 [::1] upstream', async () => {
    const engine = await startMockEngine({ backend: 'cuda', model: 'llama-70b', ipv6: true });
    const serve = new TensorFoldServe({
      allowedHosts: ['my-local.dev'],
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [{ id: 'v6-1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      },
    });
    try {
      const addr = await serve.start();
      const port = addr.port!;

      const evil = await rawHttpRequest(port, `GET /healthz HTTP/1.1\r\nHost: evil.example:${port}\r\nConnection: close\r\n\r\n`);
      assert.equal(evil.statusCode, 421);
      assert.match(evil.body, /invalid_host/);

      const lo = await rawHttpRequest(port, `GET /healthz HTTP/1.1\r\nHost: localhost:${port}\r\nConnection: close\r\n\r\n`);
      assert.equal(lo.statusCode, 200);

      const v4 = await rawHttpRequest(port, `GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n`);
      assert.equal(v4.statusCode, 200);

      const v6 = await rawHttpRequest(port, `GET /healthz HTTP/1.1\r\nHost: [::1]:${port}\r\nConnection: close\r\n\r\n`);
      assert.equal(v6.statusCode, 200);

      const custom = await rawHttpRequest(port, `GET /healthz HTTP/1.1\r\nHost: MY-LOCAL.DEV:${port}\r\nConnection: close\r\n\r\n`);
      assert.equal(custom.statusCode, 200);

      // End-to-end proxy to IPv6 [::1] upstream backend
      const infRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b', messages: [] }),
      });
      assert.equal(infRes.status, 200);
      assert.match(await infRes.text(), /cuda/);
    } finally {
      await serve.stop();
      await engine.close();
    }
  });

  it('failed start() on existing live unix socket or EADDRINUSE TCP port NEVER unlinks the live socket', async () => {
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-live-sock-'));
    const sockPath = join(tmpDir, 'live.sock');
    const regularFile = join(tmpDir, 'not-a-socket.txt');
    await writeFile(regularFile, 'keep-me', 'utf8');

    const serve1 = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: sockPath,
        auth: {},
        backends: [{ id: 's1', kind: 'swarm', models: ['m1'] }],
      },
    });
    try {
      const addr1 = await serve1.start();

      // Scenario A: unix-only second instance colliding with live socket
      const serve2 = new TensorFoldServe({
        skipInitialProbe: true,
        logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
        config: {
          unixSocketPath: sockPath,
          auth: {},
          backends: [{ id: 's2', kind: 'swarm', models: ['m1'] }],
        },
      });
      await assert.rejects(() => serve2.start(), UnixSocketError);

      // Scenario B: TCP EADDRINUSE + same unixSocketPath must NOT delete serve1's live socket
      const serve3 = new TensorFoldServe({
        skipInitialProbe: true,
        logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
        config: {
          host: '127.0.0.1',
          port: addr1.port,
          unixSocketPath: sockPath,
          auth: {},
          backends: [{ id: 's3', kind: 'swarm', models: ['m1'] }],
        },
      });
      await assert.rejects(() => serve3.start());

      // Scenario C: non-socket regular file is never overwritten or unlinked
      const serve4 = new TensorFoldServe({
        skipInitialProbe: true,
        logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
        config: {
          unixSocketPath: regularFile,
          auth: {},
          backends: [{ id: 's4', kind: 'swarm', models: ['m1'] }],
        },
      });
      await assert.rejects(() => serve4.start(), UnixSocketError);
      assert.equal((await lstat(regularFile)).isFile(), true);

      // Verify serve1's live socket STILL exists and STILL serves requests!
      assert.equal((await lstat(sockPath)).isSocket(), true);
      const unixStatus = await new Promise<number>((resolve, reject) => {
        const req = http.request({ socketPath: sockPath, path: '/healthz', method: 'GET' }, (res) => {
          res.resume();
          resolve(res.statusCode ?? 0);
        });
        req.on('error', reject);
        req.end();
      });
      assert.equal(unixStatus, 200);
    } finally {
      await serve1.stop();
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('blocks start() after stop(), fails closed on zeroized ServeAuthenticator, and rejects placeholder/whitespace secrets', async () => {
    // Reject placeholder & whitespace bearer keys and hashcash secrets in both parseServeConfig and ServeAuthenticator
    const badBearerCases = ['   ', 'change-me-in-production', 'CHANGE-ME-12345', 'placeholder-api-key'];
    for (const k of badBearerCases) {
      assert.throws(
        () => parseServeConfig({
          host: '127.0.0.1', port: 8080, auth: { bearerKeys: [k] },
          backends: [{ id: 'b1', kind: 'swarm', models: ['m1'] }],
        }),
        (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
      );
      assert.throws(
        () => new ServeAuthenticator({ bearerKeys: [k] }),
        (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
      );
    }
    const badHashcashSecrets: Array<string | Uint8Array> = [
      '                ',
      'change-me-hashcash-secret-1234',
      new Uint8Array(32), // all-zero bytes
      new Uint8Array(Buffer.from('change-me-bytes-secret-value', 'utf8')),
    ];
    for (const secret of badHashcashSecrets) {
      assert.throws(
        () => new ServeAuthenticator({ hashcash: { secret, difficultyBits: 8 } }),
        (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
      );
    }

    // Authenticator fails closed after zeroize()
    const auth = new ServeAuthenticator({
      bearerKeys: ['valid-prod-token-xyz'],
      hashcash: { secret: 'valid-prod-hashcash-secret-32b!!', difficultyBits: 8 },
    });
    assert.equal(auth.authenticate({ authorization: 'Bearer valid-prod-token-xyz' }).ok, true);
    assert.ok(auth.issuePowChallenge() !== null);
    auth.zeroize();
    assert.equal(auth.isZeroized, true);
    assert.equal(auth.hashcashEnabled, false);
    assert.equal(auth.issuePowChallenge(), null);
    const afterZero = auth.authenticate({ authorization: 'Bearer valid-prod-token-xyz' });
    assert.equal(afterZero.ok, false);
    if (!afterZero.ok) assert.equal(afterZero.code, 'authenticator_stopped');

    // TensorFoldServe cannot restart after stop()
    const serve = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: { hashcash: { secret: 'valid-prod-hashcash-secret-32b!!', difficultyBits: 8 } },
        backends: [{ id: 's1', kind: 'swarm', models: ['m1'] }],
      },
    });
    await serve.start();
    await serve.stop();
    await assert.rejects(
      () => serve.start(),
      (err: unknown) => err instanceof ServeError && err.code === 'AlreadyStopped',
    );
  });
});

describe('Audit 2 hardening: multi-epoch vouchers, duplicate Host, E2EE affinity, deferred spend & start/stop race', () => {
  it('Audit 2 P1-1: prevents multi-epoch blind voucher double-spend under maxSpentEntries capacity pressure', () => {
    const issuerE1 = generateVoucherIssuerKeys(2048);
    const issuerE2 = generateVoucherIssuerKeys(2048);
    const makeVoucher = (issuer: typeof issuerE1, epoch: number): string => {
      const req = createBlindedVoucherRequest(issuer.publicKey, 'pro', epoch);
      const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
      req.state.zeroize();
      return encodeVoucherHeader(voucher);
    };

    const config = {
      blindVouchers: {
        scopedKeys: [
          { tierId: 'pro', epoch: 1, publicKey: issuerE1.publicKey },
          { tierId: 'pro', epoch: 2, publicKey: issuerE2.publicKey },
        ],
        maxSpentEntries: 2,
      },
    };

    // 1. Direct commit path
    const auth = new ServeAuthenticator(config);
    const v1a = makeVoucher(issuerE1, 1);
    const v1b = makeVoucher(issuerE1, 1);
    const v2a = makeVoucher(issuerE2, 2);

    assert.equal(auth.authenticate({ 'x-tensorfold-voucher': v1a }).ok, true);
    assert.equal(auth.authenticate({ 'x-tensorfold-voucher': v1b }).ok, true);
    assert.equal(auth.spentVoucherCount, 2);

    // Higher-epoch voucher hits maxSpentEntries=2 and MUST NOT prune active epoch-1 nullifiers!
    const overCap = auth.authenticate({ 'x-tensorfold-voucher': v2a });
    assert.equal(overCap.ok, false);
    assert.equal(auth.spentVoucherCount, 2);

    // Replaying epoch-1 vouchers MUST still be blocked!
    const replay1a = auth.authenticate({ 'x-tensorfold-voucher': v1a });
    assert.equal(replay1a.ok, false);
    if (!replay1a.ok) assert.equal(replay1a.code, 'voucher_already_spent');
    const replay1b = auth.authenticate({ 'x-tensorfold-voucher': v1b });
    assert.equal(replay1b.ok, false);
    if (!replay1b.ok) assert.equal(replay1b.code, 'voucher_already_spent');

    // 2. Deferred commit path ({ commit: false } + commitSpend())
    const authDef = new ServeAuthenticator(config);
    const d1a = makeVoucher(issuerE1, 1);
    const d1b = makeVoucher(issuerE1, 1);
    const d2a = makeVoucher(issuerE2, 2);
    const r1a = authDef.authenticate({ 'x-tensorfold-voucher': d1a }, { commit: false });
    const r1b = authDef.authenticate({ 'x-tensorfold-voucher': d1b }, { commit: false });
    assert.equal(r1a.ok && r1a.commitSpend?.(), true);
    assert.equal(r1b.ok && r1b.commitSpend?.(), true);
    const r2a = authDef.authenticate({ 'x-tensorfold-voucher': d2a }, { commit: false });
    assert.equal(r2a.ok, true);
    if (r2a.ok) assert.equal(r2a.commitSpend?.(), false);
    const replayDef = authDef.authenticate({ 'x-tensorfold-voucher': d1a }, { commit: false });
    assert.equal(replayDef.ok, false);
    if (!replayDef.ok) assert.equal(replayDef.code, 'voucher_already_spent');
  });

  it('Audit 2 P1-2: rejects duplicate Host headers with 421 invalid_host over raw TCP', async () => {
    const serve = new TensorFoldServe({
      skipInitialProbe: true,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [{ id: 's1', kind: 'swarm', models: ['m1'] }],
      },
    });
    try {
      const addr = await serve.start();
      const port = addr.port!;
      const dupEvil = await rawHttpRequest(
        port,
        `GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nHost: evil.com\r\nConnection: close\r\n\r\n`,
      );
      assert.equal(dupEvil.statusCode, 421);
      assert.match(dupEvil.body, /invalid_host/);

      const dupSame = await rawHttpRequest(
        port,
        `GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n`,
      );
      assert.equal(dupSame.statusCode, 421);
      assert.match(dupSame.body, /invalid_host/);

      const singleOk = await rawHttpRequest(
        port,
        `GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n`,
      );
      assert.equal(singleOk.statusCode, 200);
    } finally {
      await serve.stop();
    }
  });

  it('Audit 2 P1-3: enforces E2EE affinity in mixed e2e+swarm pool, rejects malformed/conflicting witness pins, and ignores expired E2E keys', async () => {
    let nowMs = Math.floor(Date.now() / 1000) * 1000;
    const expSec = Math.floor(nowMs / 1000) + 60;
    let swarmHits = 0;

    const e2eA = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: 'a'.repeat(64),
      e2eExpiresAtSeconds: expSec + 3600,
    });
    const e2eB = await startMockEngine({
      backend: 'mlx_tf',
      model: 'llama-70b',
      witnessDigest: 'b'.repeat(64),
      e2eExpiresAtSeconds: expSec + 3600,
    });
    const e2eExp = await startMockEngine({
      backend: 'cuda',
      model: 'exp-model',
      executionWitness: false,
      witnessDigest: 'e'.repeat(64),
      e2eExpiresAtSeconds: expSec,
    });

    const serve = new TensorFoldServe({
      now: () => nowMs,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      swarmHandler: async (ctx) => {
        swarmHits += 1;
        ctx.res.writeHead(200, { 'content-type': 'application/json' });
        ctx.res.end(JSON.stringify({ swarm: true, model: ctx.model }));
      },
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [
          { id: 'swarm-0', kind: 'swarm', models: ['llama-70b', 'swarm-only', 'single-e2e-mixed'] },
          { id: 'e2e-a', kind: 'http', baseUrl: e2eA.baseUrl, allowPrivateAddresses: true, models: ['llama-70b', 'single-e2e-mixed'] },
          { id: 'e2e-b', kind: 'http', baseUrl: e2eB.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] },
          {
            id: 'e2e-exp',
            kind: 'http',
            baseUrl: e2eExp.baseUrl,
            allowPrivateAddresses: true,
            requireWitness: false,
            models: ['exp-model'],
          },
        ],
      },
    });

    try {
      const addr = await serve.start();

      // 1. Mixed e2e-a + e2e-b + swarm-0: unpinned E2EE fails closed (400 e2e_affinity_required), NEVER hijacked by swarm-0!
      const unpinnedHdr = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
        },
        body: Buffer.from('opaque-ciphertext'),
      });
      assert.equal(unpinnedHdr.status, 400);
      assert.match(await unpinnedHdr.text(), /e2e_affinity_required/);
      assert.equal(swarmHits, 0);

      const unpinnedEnv = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b', e2e_v4: true, ciphertext: 'deadbeef' }),
      });
      assert.equal(unpinnedEnv.status, 400);
      assert.match(await unpinnedEnv.text(), /e2e_affinity_required/);
      assert.equal(swarmHits, 0);

      // 2. Body witness pin with E2E headers routes cleanly to exact backend (not swarm-0)
      const bodyWitnessOk = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-e2e-v4': '1' },
        body: JSON.stringify({ model: 'llama-70b', witness: 'b'.repeat(64) }),
      });
      assert.equal(bodyWitnessOk.status, 200);
      assert.equal(bodyWitnessOk.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      await bodyWitnessOk.text();
      assert.equal(swarmHits, 0);

      // 3. Malformed bodyObj.witness rejected with 400 invalid_witness_affinity (never silently dropped)
      const badBodyWitness = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-e2e-v4': '1' },
        body: JSON.stringify({ model: 'llama-70b', witness: 'NOT-64-HEX' }),
      });
      assert.equal(badBodyWitness.status, 400);
      assert.match(await badBodyWitness.text(), /invalid_witness_affinity/);

      const badEnvWitness = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b', e2e_v4: true, ciphertext: 'dead', witness: 'A'.repeat(64) }),
      });
      assert.equal(badEnvWitness.status, 400);
      assert.match(await badEnvWitness.text(), /invalid_witness_affinity/);

      // 4. Conflicting x-tensorfold-witness vs x-tensorfold-witness-digest headers -> 400 invalid_witness_affinity
      const conflictHdrs = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': 'a'.repeat(64),
          'x-tensorfold-witness-digest': 'b'.repeat(64),
        },
        body: Buffer.from('opaque'),
      });
      assert.equal(conflictHdrs.status, 400);
      assert.match(await conflictHdrs.text(), /invalid_witness_affinity/);

      // 5. Conflicting header witness vs bodyObj.witness -> 400 invalid_witness_affinity
      const conflictHdrBody = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-witness': 'a'.repeat(64),
        },
        body: JSON.stringify({ model: 'llama-70b', witness: 'b'.repeat(64) }),
      });
      assert.equal(conflictHdrBody.status, 400);
      assert.match(await conflictHdrBody.text(), /invalid_witness_affinity/);

      // 6. Pure-swarm model E2EE pass-through still works when swarm is the only target & no witnessDigest pin
      const pureSwarm = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'swarm-only',
        },
        body: Buffer.from('opaque-swarm'),
      });
      assert.equal(pureSwarm.status, 200);
      await pureSwarm.text();
      assert.equal(swarmHits, 1);

      // 7. Single configured E2E backend + swarm-0 routes unpinned E2EE to e2e-a (never hijacked by swarm-0),
      // while 2-replica llama-70b STILL fails closed (400 e2e_affinity_required) when e2e-b goes unhealthy!
      const singleE2e = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'single-e2e-mixed',
        },
        body: Buffer.from('opaque-single'),
      });
      assert.equal(singleE2e.status, 200);
      assert.equal(singleE2e.headers.get('x-tensorfold-backend-id'), 'e2e-a');
      await singleE2e.text();
      assert.equal(swarmHits, 1);

      e2eB.setFilesChanged(true);
      await serve.pool.probeBackend('e2e-b');
      const unpinnedAfterUnhealthy = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
        },
        body: Buffer.from('opaque-unpinned-after-b-down'),
      });
      assert.equal(unpinnedAfterUnhealthy.status, 400);
      assert.match(await unpinnedAfterUnhealthy.text(), /e2e_affinity_required/);
      assert.equal(swarmHits, 1);

      const pinnedAAfterBDown = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': 'a'.repeat(64),
        },
        body: Buffer.from('opaque-pinned-a'),
      });
      assert.equal(pinnedAAfterBDown.status, 200);
      assert.equal(pinnedAAfterBDown.headers.get('x-tensorfold-backend-id'), 'e2e-a');
      await pinnedAAfterBDown.text();
      assert.equal(swarmHits, 1);

      // 8. Expired cached E2E key witness MUST NOT match options.witnessDigest
      const freshExpRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'exp-model',
          'x-tensorfold-witness': 'e'.repeat(64),
        },
        body: Buffer.from('opaque-exp-fresh'),
      });
      assert.equal(freshExpRes.status, 200);
      await freshExpRes.text();

      nowMs += 65_000; // past expSec -> cached e2eKey is expired!
      const staleExpRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'exp-model',
          'x-tensorfold-witness': 'e'.repeat(64),
        },
        body: Buffer.from('opaque-exp-stale'),
      });
      assert.equal(staleExpRes.status, 503);
      assert.match(await staleExpRes.text(), /e2e_unavailable/);
    } finally {
      await serve.stop();
      await Promise.all([e2eA.close(), e2eB.close(), e2eExp.close()]);
    }
  });

  it('Audit 2 P2-2: per-backend STAGE_DRAINING / STAGE_PAUSED returns 503 WITHOUT burning blind voucher or PoW', async () => {
    const issuer = generateVoucherIssuerKeys(2048);
    let nowMs = Date.UTC(2026, 5, 10, 9, 59, 30); // windowed backend in STAGE_DRAINING while active backend is STAGE_ACTIVE

    const activeEngine = await startMockEngine({
      backend: 'cuda',
      model: 'model-active',
      e2eExpiresAtSeconds: Math.floor(nowMs / 1000) + 7200,
    });
    const windowedEngine = await startMockEngine({
      backend: 'mlx_tf',
      model: 'model-windowed',
      e2eExpiresAtSeconds: Math.floor(nowMs / 1000) + 7200,
    });

    const serve = new TensorFoldServe({
      now: () => nowMs,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {
          blindVouchers: { issuerPublicKey: issuer.publicKey, tierId: 'pro', epoch: 1 },
          hashcash: { secret: 'valid-hashcash-secret-key-32-bytes!', difficultyBits: 8, ttlMs: 300_000 },
        },
        backends: [
          { id: 'always-on', kind: 'http', baseUrl: activeEngine.baseUrl, allowPrivateAddresses: true, models: ['model-active'] },
          {
            id: 'windowed',
            kind: 'http',
            baseUrl: windowedEngine.baseUrl,
            allowPrivateAddresses: true,
            models: ['model-windowed'],
            computeWindows: [
              { days: [0, 1, 2, 3, 4, 5, 6], start: '09:00', end: '10:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 60 },
            ],
          },
        ],
      },
    });

    try {
      const addr = await serve.start();
      // Overall pool stage is STAGE_ACTIVE because 'always-on' is active!
      assert.equal(serve.getPoolSnapshot().headerStageState, 'STAGE_ACTIVE');

      const vReq = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucher = unblindVoucherSignature(vReq.state, signBlindedVoucher(issuer.privateKey, vReq.blinded));
      vReq.state.zeroize();
      const voucherHdr = encodeVoucherHeader(voucher);

      const challenge = serve.authenticator.issuePowChallenge()!;
      const solved = solveChallenge(challenge, 200_000);
      const powHdr = encodePowHeader(challenge, solved.counter);

      // Invalid credential still rejected immediately with 401 before routing
      const forgedRes = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': 'not-valid' },
        body: JSON.stringify({ model: 'model-windowed' }),
      });
      assert.equal(forgedRes.status, 401);

      // Per-backend STAGE_DRAINING -> 503 WITHOUT burning voucher or PoW!
      const drainV = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'model-windowed' }),
      });
      assert.equal(drainV.status, 503);
      assert.equal(drainV.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const drainP = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': powHdr },
        body: JSON.stringify({ model: 'model-windowed' }),
      });
      assert.equal(drainP.status, 503);
      assert.equal(drainP.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');

      // Advance into per-backend STAGE_PAUSED (10:00:30) while overall pool remains STAGE_ACTIVE
      nowMs = Date.UTC(2026, 5, 10, 10, 0, 30);
      assert.equal(serve.getPoolSnapshot().headerStageState, 'STAGE_ACTIVE');

      const pausedV = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'model-windowed' }),
      });
      assert.equal(pausedV.status, 503);
      assert.equal(pausedV.headers.get('x-tensorfold-stage-state'), 'STAGE_PAUSED');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const pausedP = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': powHdr },
        body: JSON.stringify({ model: 'model-windowed' }),
      });
      assert.equal(pausedP.status, 503);
      assert.equal(pausedP.headers.get('x-tensorfold-stage-state'), 'STAGE_PAUSED');

      // Exact same voucher & PoW MUST succeed on active model, then reject replay!
      const okV = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'model-active' }),
      });
      assert.equal(okV.status, 200);
      await okV.text();
      assert.equal(serve.authenticator.spentVoucherCount, 1);

      const replayV = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': voucherHdr },
        body: JSON.stringify({ model: 'model-active' }),
      });
      assert.equal(replayV.status, 401);

      const okP = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': powHdr },
        body: JSON.stringify({ model: 'model-active' }),
      });
      assert.equal(okP.status, 200);
      await okP.text();

      const replayP = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-pow': powHdr },
        body: JSON.stringify({ model: 'model-active' }),
      });
      assert.equal(replayP.status, 401);

      // Concurrent duplicate blind voucher race: exactly 1 succeeds (200), 1 rejected (401), lease cleanly released
      const vReqRace = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucherRace = unblindVoucherSignature(vReqRace.state, signBlindedVoucher(issuer.privateKey, vReqRace.blinded));
      vReqRace.state.zeroize();
      const raceHdr = encodeVoucherHeader(voucherRace);
      const [raceA, raceB] = await Promise.all([
        fetch(`${addr.url}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': raceHdr },
          body: JSON.stringify({ model: 'model-active' }),
        }),
        fetch(`${addr.url}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': raceHdr },
          body: JSON.stringify({ model: 'model-active' }),
        }),
      ]);
      await Promise.all([raceA.text(), raceB.text()]);
      assert.deepEqual([raceA.status, raceB.status].sort((a, b) => a - b), [200, 401]);
      assert.equal(serve.authenticator.spentVoucherCount, 2);
      assert.equal(serve.getPoolSnapshot().totalInflight, 0);
    } finally {
      await serve.stop();
      await Promise.all([activeEngine.close(), windowedEngine.close()]);
    }
  });

  it('Audit 2 P2-3: concurrent start() + stop() and duplicate start() never leak TCP or Unix listeners', async () => {
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-race-'));
    await chmod(tmpDir, 0o700);
    const sockRace = join(tmpDir, 'race.sock');
    const sockCoalesce = join(tmpDir, 'coalesce.sock');

    try {
      // 1. Concurrent start() + stop() with both TCP and Unix socket listeners
      const serve1 = new TensorFoldServe({
        skipInitialProbe: true,
        logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
        config: {
          host: '127.0.0.1',
          port: 0,
          unixSocketPath: sockRace,
          auth: {},
          backends: [{ id: 's1', kind: 'swarm', models: ['m1'] }],
        },
      });
      const [startRes, stopRes] = await Promise.allSettled([serve1.start(), serve1.stop()]);
      assert.equal(stopRes.status, 'fulfilled');
      assert.equal(startRes.status, 'rejected');
      assert.ok(startRes.reason instanceof ServeError && startRes.reason.code === 'AlreadyStopped');
      assert.equal(serve1.address(), null);
      assert.equal(serve1.authenticator.isZeroized, true);
      await assert.rejects(() => lstat(sockRace), (err: NodeJS.ErrnoException) => err.code === 'ENOENT');

      // 2. Verify sockRace can be freshly bound immediately (zero leaked listener / socket!)
      const serve2 = new TensorFoldServe({
        skipInitialProbe: true,
        logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
        config: {
          host: '127.0.0.1',
          port: 0,
          unixSocketPath: sockRace,
          auth: {},
          backends: [{ id: 's2', kind: 'swarm', models: ['m1'] }],
        },
      });
      const addr2 = await serve2.start();
      assert.equal((await lstat(sockRace)).isSocket(), true);
      assert.equal((await fetch(`${addr2.url}/healthz`)).status, 200);
      await serve2.stop();
      await assert.rejects(() => lstat(sockRace), (err: NodeJS.ErrnoException) => err.code === 'ENOENT');

      // 3. Concurrent start() + start() shares a single startup promise without binding twice
      const serve3 = new TensorFoldServe({
        skipInitialProbe: true,
        logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
        config: {
          host: '127.0.0.1',
          port: 0,
          unixSocketPath: sockCoalesce,
          auth: {},
          backends: [{ id: 's3', kind: 'swarm', models: ['m1'] }],
        },
      });
      const [a1, a2] = await Promise.all([serve3.start(), serve3.start()]);
      assert.deepEqual(a1, a2);
      assert.equal((await fetch(`${a1.url}/healthz`)).status, 200);
      await serve3.stop();
      await assert.rejects(() => lstat(sockCoalesce), (err: NodeJS.ErrnoException) => err.code === 'ENOENT');
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('Opus 2 P2-1: same-witness E2EE replicas fail closed without backendId/instance, preserve blind vouchers, and route cleanly via instance/backendId', async () => {
    const issuer = generateVoucherIssuerKeys(2048);
    let nowMs = Math.floor(Date.now() / 1000) * 1000;
    const expSec = Math.floor(nowMs / 1000) + 60;
    const sharedWitness = '7'.repeat(64);
    const instA = '1'.repeat(32);
    const instB = '2'.repeat(32);
    const instExp = '3'.repeat(32);

    const makeVoucherHdr = (): string => {
      const req = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
      req.state.zeroize();
      return encodeVoucherHeader(voucher);
    };

    const e2eA = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: sharedWitness,
      instanceHex: instA,
      e2eExpiresAtSeconds: expSec + 3600,
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(Buffer.concat([Buffer.from('A:'), body]));
      },
    });
    const e2eB = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: sharedWitness,
      instanceHex: instB,
      e2eExpiresAtSeconds: expSec + 3600,
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(Buffer.concat([Buffer.from('B:'), body]));
      },
    });
    const e2eExp = await startMockEngine({
      backend: 'cuda',
      model: 'exp-inst-model',
      executionWitness: false,
      witnessDigest: '8'.repeat(64),
      instanceHex: instExp,
      e2eExpiresAtSeconds: expSec,
    });

    const serve = new TensorFoldServe({
      now: () => nowMs,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: { blindVouchers: { issuerPublicKey: issuer.publicKey, tierId: 'pro', epoch: 1 } },
        backends: [
          { id: 'e2e-a', kind: 'http', baseUrl: e2eA.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] },
          { id: 'e2e-b', kind: 'http', baseUrl: e2eB.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] },
          {
            id: 'e2e-exp',
            kind: 'http',
            baseUrl: e2eExp.baseUrl,
            allowPrivateAddresses: true,
            requireWitness: false,
            models: ['exp-inst-model'],
          },
        ],
      },
    });

    try {
      const addr = await serve.start();
      serve.pool.recordRequestLatency('e2e-a', 5);
      serve.pool.recordRequestLatency('e2e-b', 100);
      assert.notEqual(e2eA.e2eAnnouncement.e2e_pubkey, e2eB.e2eAnnouncement.e2e_pubkey);

      // 1. GET /v1/e2e/key emits X-TensorFold-Instance matching each replica
      const keyResA = await fetch(`${addr.url}/v1/e2e/key?model=llama-70b`);
      assert.equal(keyResA.status, 200);
      assert.equal(keyResA.headers.get('x-tensorfold-backend-id'), 'e2e-a');
      assert.equal(keyResA.headers.get('x-tensorfold-witness'), sharedWitness);
      assert.equal(keyResA.headers.get('x-tensorfold-instance'), instA);
      await keyResA.json();

      const keyResB = await fetch(`${addr.url}/v1/e2e/key?model=llama-70b&backend_id=e2e-b`);
      assert.equal(keyResB.status, 200);
      assert.equal(keyResB.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.equal(keyResB.headers.get('x-tensorfold-witness'), sharedWitness);
      assert.equal(keyResB.headers.get('x-tensorfold-instance'), instB);
      await keyResB.json();

      // 2. Witness-only E2EE request (without backendId/instance) fails closed with 400 e2e_affinity_required AND does NOT burn voucher!
      const reusableVoucher = makeVoucherHdr();
      const ambigHdr = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': reusableVoucher,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
        },
        body: Buffer.from('sealed-for-b'),
      });
      assert.equal(ambigHdr.status, 400);
      assert.match(await ambigHdr.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);
      assert.equal(e2eA.receivedBodies.length, 0);
      assert.equal(e2eB.receivedBodies.length, 0);

      const ambigBody = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': reusableVoucher },
        body: JSON.stringify({ model: 'llama-70b', e2e_v4: { witness: sharedWitness }, ciphertext: 'deadbeef' }),
      });
      assert.equal(ambigBody.status, 400);
      assert.match(await ambigBody.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // 3. Malformed / conflicting instance affinity fails closed with 400 invalid_witness_affinity WITHOUT burning voucher
      const badInstHdr = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': reusableVoucher,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-instance': 'A'.repeat(32),
        },
        body: Buffer.from('opaque'),
      });
      assert.equal(badInstHdr.status, 400);
      assert.match(await badInstHdr.text(), /invalid_witness_affinity/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const badInstBody = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': reusableVoucher },
        body: JSON.stringify({ model: 'llama-70b', e2e_v4: { instance: 'short-bad' }, ciphertext: 'deadbeef' }),
      });
      assert.equal(badInstBody.status, 400);
      assert.match(await badInstBody.text(), /invalid_witness_affinity/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const conflictInst = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-voucher': reusableVoucher,
          'x-tensorfold-instance': instA,
        },
        body: JSON.stringify({ model: 'llama-70b', e2e_v4: { instance: instB }, ciphertext: 'deadbeef' }),
      });
      assert.equal(conflictInst.status, 400);
      assert.match(await conflictInst.text(), /invalid_witness_affinity/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const conflictBodyInst = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': reusableVoucher },
        body: JSON.stringify({ model: 'llama-70b', instance: instA, e2e_v4: { instance: instB }, ciphertext: 'deadbeef' }),
      });
      assert.equal(conflictBodyInst.status, 400);
      assert.match(await conflictBodyInst.text(), /invalid_witness_affinity/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // Mismatched backendId + instance fails closed (503 e2e_unavailable) WITHOUT burning voucher
      const mismatchPair = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': reusableVoucher,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-backend-id': 'e2e-a',
          'x-tensorfold-instance': instB,
        },
        body: Buffer.from('opaque'),
      });
      assert.equal(mismatchPair.status, 503);
      assert.match(await mismatchPair.text(), /e2e_unavailable/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // 4. Exact same unburned voucher succeeds when pinning x-tensorfold-instance -> routes cleanly to e2e-b!
      const pinnedByInstHdr = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': reusableVoucher,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
          'x-tensorfold-instance': instB,
        },
        body: Buffer.from('hello-b'),
      });
      assert.equal(pinnedByInstHdr.status, 200);
      assert.equal(pinnedByInstHdr.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.equal(Buffer.from(await pinnedByInstHdr.arrayBuffer()).toString('utf8'), 'B:hello-b');
      assert.equal(serve.authenticator.spentVoucherCount, 1);

      // 5. Pinning via e2e_v4.instance JSON field routes cleanly to e2e-b!
      const pinnedByInstBody = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-tensorfold-voucher': makeVoucherHdr() },
        body: JSON.stringify({
          model: 'llama-70b',
          e2e_v4: { witness: sharedWitness, instance: instB },
          ciphertext: 'cafebabe',
        }),
      });
      assert.equal(pinnedByInstBody.status, 200);
      assert.equal(pinnedByInstBody.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.ok(Buffer.from(await pinnedByInstBody.arrayBuffer()).toString('utf8').startsWith('B:'));
      assert.equal(serve.authenticator.spentVoucherCount, 2);

      // 6. Pinning via x-tensorfold-backend-id routes cleanly to e2e-a and e2e-b despite shared witness!
      const pinnedByIdA = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': makeVoucherHdr(),
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
          'x-tensorfold-backend-id': 'e2e-a',
        },
        body: Buffer.from('hello-a'),
      });
      assert.equal(pinnedByIdA.status, 200);
      assert.equal(pinnedByIdA.headers.get('x-tensorfold-backend-id'), 'e2e-a');
      assert.equal(Buffer.from(await pinnedByIdA.arrayBuffer()).toString('utf8'), 'A:hello-a');

      const pinnedByIdB = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': makeVoucherHdr(),
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
          'x-tensorfold-backend-id': 'e2e-b',
        },
        body: Buffer.from('hello-b2'),
      });
      assert.equal(pinnedByIdB.status, 200);
      assert.equal(pinnedByIdB.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.equal(Buffer.from(await pinnedByIdB.arrayBuffer()).toString('utf8'), 'B:hello-b2');

      // 7. Expired cached E2E key on witness-less backend fails closed on instance pin
      const freshExp = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': makeVoucherHdr(),
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'exp-inst-model',
          'x-tensorfold-instance': instExp,
        },
        body: Buffer.from('exp-fresh'),
      });
      assert.equal(freshExp.status, 200);
      await freshExp.text();

      nowMs += 65_000;
      const staleExp = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': makeVoucherHdr(),
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'exp-inst-model',
          'x-tensorfold-instance': instExp,
        },
        body: Buffer.from('exp-stale'),
      });
      assert.equal(staleExp.status, 503);
      assert.match(await staleExp.text(), /e2e_unavailable/);
    } finally {
      await serve.stop();
      await Promise.all([e2eA.close(), e2eB.close(), e2eExp.close()]);
    }
  });

  it('Opus 2 P3-3: ServeAuthenticator blocks replay with false-returning SpentVoucherStore (SqliteSpentVoucherStore contract) in both immediate and deferred commitSpend modes', async () => {
    const issuer = generateVoucherIssuerKeys(2048);
    const makeVoucherHdr = (): string => {
      const req = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
      req.state.zeroize();
      return encodeVoucherHeader(voucher);
    };

    // 1. Custom false-returning store (explicitly returns false on duplicate instead of throwing)
    const createFalseReturningStore = (): SpentVoucherStoreLike => {
      const entries = new Map<string, number>();
      return {
        maxEntries: 1000,
        get size() { return entries.size; },
        has(n: string) { return entries.has(n); },
        record(n: string, epoch: number) {
          if (entries.has(n)) return false;
          entries.set(n, epoch);
          return true;
        },
        pruneBeforeEpoch(minEpoch: number) {
          let removed = 0;
          for (const [k, ep] of entries) {
            if (ep < minEpoch) { entries.delete(k); removed++; }
          }
          return removed;
        },
        pruneEpochsBefore(minEpoch: number) { return this.pruneBeforeEpoch(minEpoch); },
        clear() { entries.clear(); },
      };
    };

    const mockStore = createFalseReturningStore();
    const authMock = new ServeAuthenticator(
      { blindVouchers: { issuerPublicKey: issuer.publicKey, tierId: 'pro', epoch: 1 } },
      { spentVoucherStore: mockStore },
    );

    // Immediate commit mode
    const vImm = makeVoucherHdr();
    assert.equal(authMock.authenticate({ 'x-tensorfold-voucher': vImm }).ok, true);
    const immReplay = authMock.authenticate({ 'x-tensorfold-voucher': vImm });
    assert.equal(immReplay.ok, false);
    if (!immReplay.ok) assert.equal(immReplay.code, 'voucher_already_spent');

    // Deferred commitSpend mode (including concurrent race where both authenticate before either commits!)
    const vDef = makeVoucherHdr();
    const defA = authMock.authenticate({ 'x-tensorfold-voucher': vDef }, { commit: false });
    const defB = authMock.authenticate({ 'x-tensorfold-voucher': vDef }, { commit: false });
    assert.equal(defA.ok, true);
    assert.equal(defB.ok, true);
    assert.equal(defA.ok && defA.commitSpend?.(), true);
    // Second concurrent commitSpend MUST return false when record() returns false (no double-spend!)
    assert.equal(defB.ok && defB.commitSpend?.(), false);
    // Re-invoking the first commitSpend also fails closed
    assert.equal(defA.ok && defA.commitSpend?.(), false);
    assert.equal(authMock.spentVoucherCount, 2);

    // 2. Real SqliteSpentVoucherStore end-to-end verification in both immediate and deferred modes
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-sqlite-voucher-'));
    await chmod(tmpDir, 0o700);
    const dbPath = join(tmpDir, 'spent.sqlite');
    const sqliteStore = new SqliteSpentVoucherStore({ path: dbPath, maxEntries: 100 });
    try {
      const authSql = new ServeAuthenticator(
        { blindVouchers: { issuerPublicKey: issuer.publicKey, tierId: 'pro', epoch: 1 } },
        { spentVoucherStore: sqliteStore },
      );

      // Immediate mode with SQLite store
      const vSqlImm = makeVoucherHdr();
      assert.equal(authSql.authenticate({ 'x-tensorfold-voucher': vSqlImm }).ok, true);
      const sqlImmReplay = authSql.authenticate({ 'x-tensorfold-voucher': vSqlImm });
      assert.equal(sqlImmReplay.ok, false);
      if (!sqlImmReplay.ok) assert.equal(sqlImmReplay.code, 'voucher_already_spent');

      // Deferred concurrent race with SQLite store
      const vSqlDef = makeVoucherHdr();
      const s1 = authSql.authenticate({ 'x-tensorfold-voucher': vSqlDef }, { commit: false });
      const s2 = authSql.authenticate({ 'x-tensorfold-voucher': vSqlDef }, { commit: false });
      assert.equal(s1.ok, true);
      assert.equal(s2.ok, true);
      assert.equal(s1.ok && s1.commitSpend?.(), true);
      assert.equal(s2.ok && s2.commitSpend?.(), false);
      assert.equal(authSql.spentVoucherCount, 2);

      // Subsequent deferred authenticate immediately rejects spent voucher
      const s3 = authSql.authenticate({ 'x-tensorfold-voucher': vSqlDef }, { commit: false });
      assert.equal(s3.ok, false);
      if (!s3.ok) assert.equal(s3.code, 'voucher_already_spent');
    } finally {
      sqliteStore.close();
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('Opus Confirmation 2 P2: same-witness E2EE replicas fail closed (400 e2e_affinity_required) when one replica is draining, paused, or unhealthy without burning vouchers/PoW', async () => {
    const issuer = generateVoucherIssuerKeys(2048);
    let nowMs = Date.UTC(2026, 5, 10, 9, 59, 30); // inside e2e-a 60s drain lead before 10:00
    const expSec = Math.floor(nowMs / 1000) + 7200;
    const sharedWitness = '5'.repeat(64);
    const instA = 'a'.repeat(32);
    const instB = 'b'.repeat(32);

    const makeVoucherHdr = (): string => {
      const req = createBlindedVoucherRequest(issuer.publicKey, 'pro', 1);
      const voucher = unblindVoucherSignature(req.state, signBlindedVoucher(issuer.privateKey, req.blinded));
      req.state.zeroize();
      return encodeVoucherHeader(voucher);
    };

    const e2eA = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: sharedWitness,
      instanceHex: instA,
      e2eExpiresAtSeconds: expSec,
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(Buffer.concat([Buffer.from('A:'), body]));
      },
    });
    const e2eB = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      witnessDigest: sharedWitness,
      instanceHex: instB,
      e2eExpiresAtSeconds: expSec,
      onInference: async (_req, body, res) => {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'x-tensorfold-e2e-v4': '1' });
        res.end(Buffer.concat([Buffer.from('B:'), body]));
      },
    });

    const serve = new TensorFoldServe({
      now: () => nowMs,
      logger: new ZeroLogLogger({ service: 'test', onForbiddenKey: 'throw', sink: () => {} }),
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {
          blindVouchers: { issuerPublicKey: issuer.publicKey, tierId: 'pro', epoch: 1 },
          hashcash: { secret: 'valid-hashcash-secret-key-32-bytes!', difficultyBits: 8, ttlMs: 300_000 },
        },
        backends: [
          {
            id: 'e2e-a',
            kind: 'http',
            baseUrl: e2eA.baseUrl,
            allowPrivateAddresses: true,
            models: ['llama-70b'],
            computeWindows: [
              { days: [0, 1, 2, 3, 4, 5, 6], start: '09:00', end: '10:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 60 },
              { days: [0, 1, 2, 3, 4, 5, 6], start: '10:01', end: '17:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 60 },
            ],
          },
          {
            id: 'e2e-b',
            kind: 'http',
            baseUrl: e2eB.baseUrl,
            allowPrivateAddresses: true,
            models: ['llama-70b'],
          },
        ],
      },
    });

    try {
      const addr = await serve.start();
      const voucherHdr = makeVoucherHdr();
      const challenge = serve.authenticator.issuePowChallenge()!;
      const solved = solveChallenge(challenge, 200_000);
      const powHdr = encodePowHeader(challenge, solved.counter);

      // 1a. A is draining (09:59:30) and B is active -> witness-only AND no-affinity E2EE MUST return 400 e2e_affinity_required without burning voucher or PoW!
      const drainSnap = serve.getPoolSnapshot();
      assert.equal(drainSnap.backends.find((b) => b.id === 'e2e-a')!.stageState, 'draining');
      assert.equal(drainSnap.backends.find((b) => b.id === 'e2e-b')!.stageState, 'active');

      const drainWitOnly = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
        },
        body: Buffer.from('sealed-for-a-drain'),
      });
      assert.equal(drainWitOnly.status, 400);
      assert.match(await drainWitOnly.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);
      assert.equal(e2eA.receivedBodies.length, 0);
      assert.equal(e2eB.receivedBodies.length, 0);

      const drainNoAff = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-pow': powHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
        },
        body: Buffer.from('sealed-no-aff-drain'),
      });
      assert.equal(drainNoAff.status, 400);
      assert.match(await drainNoAff.text(), /e2e_affinity_required/);
      assert.equal(e2eB.receivedBodies.length, 0);

      // Pinning explicitly to draining replica A fails closed with 503 draining without burning voucher
      const drainPinA = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
          'x-tensorfold-instance': instA,
        },
        body: Buffer.from('sealed-for-a'),
      });
      assert.equal(drainPinA.status, 503);
      assert.equal(drainPinA.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // 1b. Advance to A paused (10:00:30) and B active -> witness-only AND no-affinity still return 400 e2e_affinity_required without burning voucher!
      nowMs = Date.UTC(2026, 5, 10, 10, 0, 30);
      assert.equal(serve.getPoolSnapshot().backends.find((b) => b.id === 'e2e-a')!.stageState, 'paused');

      const pausedWitOnly = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
        },
        body: Buffer.from('sealed-for-a-paused'),
      });
      assert.equal(pausedWitOnly.status, 400);
      assert.match(await pausedWitOnly.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const pausedNoAff = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
        },
        body: Buffer.from('sealed-no-aff-paused'),
      });
      assert.equal(pausedNoAff.status, 400);
      assert.match(await pausedNoAff.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      const pausedPinA = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-instance': instA,
        },
        body: Buffer.from('sealed-for-a-paused-pin'),
      });
      assert.equal(pausedPinA.status, 503);
      assert.equal(pausedPinA.headers.get('x-tensorfold-stage-state'), 'STAGE_PAUSED');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // 2. Advance into A's active compute window (10:01:30) and make A unhealthy (probe failed) while B is healthy+active
      nowMs = Date.UTC(2026, 5, 10, 10, 1, 30);
      e2eA.setFilesChanged(true);
      const unhealthySnap = await serve.pool.probeBackend('e2e-a');
      assert.equal(unhealthySnap.stageState, 'active');
      assert.equal(unhealthySnap.healthy, false);
      assert.equal(unhealthySnap.witnessDigest, null);

      const unhealthyWitOnly = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
        },
        body: Buffer.from('sealed-for-unhealthy-a'),
      });
      assert.equal(unhealthyWitOnly.status, 400);
      assert.match(await unhealthyWitOnly.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);
      assert.equal(e2eB.receivedBodies.length, 0);

      const unhealthyNoAff = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
        },
        body: Buffer.from('sealed-no-aff-unhealthy'),
      });
      assert.equal(unhealthyNoAff.status, 400);
      assert.match(await unhealthyNoAff.text(), /e2e_affinity_required/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);
      assert.equal(e2eB.receivedBodies.length, 0);

      // Pinning explicitly to unhealthy A fails closed with 503 e2e_unavailable without burning voucher
      const unhealthyPinA = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-instance': instA,
        },
        body: Buffer.from('sealed-for-a-unhealthy-pin'),
      });
      assert.equal(unhealthyPinA.status, 503);
      assert.match(await unhealthyPinA.text(), /e2e_unavailable/);
      assert.equal(serve.authenticator.spentVoucherCount, 0);
      assert.equal(e2eB.receivedBodies.length, 0);

      // Pinning x-tensorfold-instance for healthy+active B succeeds cleanly with the EXACT SAME unburned voucher & PoW!
      const pinnedB = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-voucher': voucherHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-witness': sharedWitness,
          'x-tensorfold-instance': instB,
        },
        body: Buffer.from('sealed-for-b-voucher'),
      });
      assert.equal(pinnedB.status, 200);
      assert.equal(pinnedB.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.equal(Buffer.from(await pinnedB.arrayBuffer()).toString('utf8'), 'B:sealed-for-b-voucher');
      assert.equal(serve.authenticator.spentVoucherCount, 1);

      const pinnedBPow = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-pow': powHdr,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-model': 'llama-70b',
          'x-tensorfold-instance': instB,
        },
        body: Buffer.from('sealed-for-b-pow'),
      });
      assert.equal(pinnedBPow.status, 200);
      assert.equal(pinnedBPow.headers.get('x-tensorfold-backend-id'), 'e2e-b');
      assert.equal(Buffer.from(await pinnedBPow.arrayBuffer()).toString('utf8'), 'B:sealed-for-b-pow');
    } finally {
      await serve.stop();
      await Promise.all([e2eA.close(), e2eB.close()]);
    }
  });
});
