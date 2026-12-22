import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import type * as http from 'node:http';
import { BlockedAddressError } from '@tensorfold/core';
import {
  BackendPool,
  TensorFoldServe,
  forwardInferenceStream,
  parseServeConfig,
} from '../src/index.js';
import { startMockEngine } from './helpers.js';

describe('BackendPool heterogeneous routing, Unix 0600 IPC, witness fail-closed & compute windows', () => {
  it('probes cuda (HTTP), mlx_tf (0600 Unix socket), and vulkan_tf (HTTP) and routes least-loaded + lowest-latency', async () => {
    const cudaEngine = await startMockEngine({ backend: 'cuda', model: 'llama-70b', maxParallel: 2, witnessDigest: '1'.repeat(64) });
    const mlxEngine = await startMockEngine({ backend: 'mlx_tf', model: 'llama-70b', maxParallel: 2, unixSocket: true, witnessDigest: '2'.repeat(64) });
    const vulkanEngine = await startMockEngine({ backend: 'vulkan_tf', model: 'qwen-32b', maxParallel: 1, witnessDigest: '3'.repeat(64) });

    try {
      const cfg = parseServeConfig({
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [
          {
            id: 'cuda-5090',
            kind: 'http',
            baseUrl: cudaEngine.baseUrl,
            allowPrivateAddresses: true,
            models: ['llama-70b'],
            backendHint: 'cuda',
            maxInflight: 4,
          },
          {
            id: 'mac-studio-mlx',
            kind: 'unix',
            socketPath: mlxEngine.socketPath,
            models: ['llama-70b'],
            backendHint: 'mlx_tf',
            maxInflight: 2,
          },
          {
            id: 'amd-vulkan',
            kind: 'http',
            baseUrl: vulkanEngine.baseUrl,
            allowPrivateAddresses: true,
            models: ['qwen-32b'],
            backendHint: 'vulkan_tf',
          },
        ],
      });

      const pool = new BackendPool(cfg);
      const snap = await pool.probeAll({ force: true });
      assert.equal(snap.activeBackends, 3);
      assert.equal(snap.headerStageState, 'STAGE_ACTIVE');
      const cudaSnap = snap.backends.find((b) => b.id === 'cuda-5090')!;
      assert.equal(cudaSnap.maxInflight, 2);
      assert.equal(cudaSnap.witnessDigest, '1'.repeat(64));
      assert.equal(snap.backends.find((b) => b.id === 'mac-studio-mlx')!.backend, 'mlx_tf');
      assert.equal(snap.backends.find((b) => b.id === 'amd-vulkan')!.backend, 'vulkan_tf');

      pool.recordRequestLatency('cuda-5090', 5);
      pool.recordRequestLatency('cuda-5090', 5);
      pool.recordRequestLatency('cuda-5090', 5);
      pool.recordRequestLatency('mac-studio-mlx', 50);
      pool.recordRequestLatency('mac-studio-mlx', 50);
      pool.recordRequestLatency('mac-studio-mlx', 50);

      const l1 = pool.acquireBackend('llama-70b');
      if (!l1.ok) assert.fail('Expected l1 lease');
      assert.equal(l1.lease.id, 'cuda-5090');

      const l2 = pool.acquireBackend('llama-70b');
      if (!l2.ok) assert.fail('Expected l2 lease');
      assert.equal(l2.lease.id, 'mac-studio-mlx');

      const l3 = pool.acquireBackend('llama-70b');
      const l4 = pool.acquireBackend('llama-70b');
      if (!l3.ok || !l4.ok) assert.fail('Expected l3 and l4 leases');

      const l5 = pool.acquireBackend('llama-70b');
      assert.ok(!l5.ok);
      assert.equal(l5.reason, 'overloaded');

      l1.lease.release();
      l2.lease.release();
      l3.lease.release();
      l4.lease.release();
      assert.equal(pool.getSnapshot().totalInflight, 0);

      const vk = pool.acquireBackend('qwen-32b');
      if (!vk.ok) assert.fail('Expected vulkan lease');
      assert.equal(vk.lease.backend, 'vulkan_tf');
      vk.lease.release();
    } finally {
      await Promise.all([cudaEngine.close(), mlxEngine.close(), vulkanEngine.close()]);
    }
  });

  it('rejects insecure 0644 Unix socket and blocks private HTTP backend when allowPrivateAddresses is false', async () => {
    const insecureUnix = await startMockEngine({
      backend: 'mlx_tf',
      model: 'llama-8b',
      unixSocket: true,
      unixSocketMode: 0o644,
    });
    const privateHttp = await startMockEngine({ backend: 'cuda', model: 'llama-8b' });
    try {
      const cfg = parseServeConfig({
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [
          { id: 'bad-unix', kind: 'unix', socketPath: insecureUnix.socketPath, models: ['llama-8b'] },
          { id: 'ssrf-http', kind: 'http', baseUrl: privateHttp.baseUrl, allowPrivateAddresses: false, models: ['llama-8b'] },
        ],
      });
      const pool = new BackendPool(cfg);
      const snap = await pool.probeAll({ force: true });
      assert.equal(snap.activeBackends, 0);
      assert.equal(snap.backends[0]!.healthy, false);
      assert.match(snap.backends[0]!.lastError ?? '', /0600|InsecureSocketPermissions/);
      assert.equal(snap.backends[1]!.healthy, false);
      assert.match(snap.backends[1]!.lastError ?? '', /Blocked|forbidden/i);
    } finally {
      await Promise.all([insecureUnix.close(), privateHttp.close()]);
    }
  });

  it('fails closed immediately when backend witness flips to files_changed: true', async () => {
    const engine = await startMockEngine({ backend: 'cuda', model: 'llama-70b', witnessDigest: '4'.repeat(64) });
    try {
      const cfg = parseServeConfig({
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [{ id: 'cuda-w', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      });
      const pool = new BackendPool(cfg);
      await pool.probeAll({ force: true });
      assert.equal(pool.getWitnessForModel('llama-70b')?.witness.witness, '4'.repeat(64));

      engine.setFilesChanged(true);
      const after = await pool.probeBackend('cuda-w');
      assert.equal(after.healthy, false);
      assert.equal(after.witnessDigest, null);
      assert.equal(after.lastError, 'files_changed');
      assert.equal(pool.getWitnessForModel('llama-70b'), null);
      const acq = pool.acquireBackend('llama-70b');
      assert.ok(!acq.ok);
      assert.equal(acq.reason, 'unhealthy');
    } finally {
      await engine.close();
    }
  });

  it('rejects new requests during STAGE_DRAINING while letting an active in-flight SSE stream finish cleanly', async () => {
    let releaseStream!: () => void;
    const streamGate = new Promise<void>((r) => { releaseStream = r; });
    let firstChunkSent!: () => void;
    const firstChunkReady = new Promise<void>((r) => { firstChunkSent = r; });

    let nowMs = Date.UTC(2026, 5, 10, 16, 55, 0);
    const engine = await startMockEngine({
      backend: 'mlx_tf',
      model: 'llama-70b',
      unixSocket: true,
      e2eExpiresAtSeconds: Math.floor(nowMs / 1000) + 3600,
      onInference: async (_req, _body, res) => {
        res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' });
        res.write('data: {"choices":[{"delta":{"content":"part1"}}]}\n\n');
        firstChunkSent();
        await streamGate;
        res.write('data: {"choices":[{"delta":{"content":"part2"}}]}\n\n');
        res.write('data: [DONE]\n\n');
        res.end();
      },
    });
    const serve = new TensorFoldServe({
      now: () => nowMs,
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: {},
        computeWindows: [
          { days: [0, 1, 2, 3, 4, 5, 6], start: '09:00', end: '17:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 120 },
        ],
        backends: [
          { id: 'mac-drain', kind: 'unix', socketPath: engine.socketPath, models: ['llama-70b'], backendHint: 'mlx_tf' },
        ],
      },
    });

    try {
      const addr = await serve.start();
      assert.ok(addr.url);

      const stream1Promise = fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b', messages: [{ role: 'user', content: 'hi' }], stream: true }),
      });

      await firstChunkReady;
      assert.equal(serve.getPoolSnapshot().totalInflight, 1);

      nowMs = Date.UTC(2026, 5, 10, 16, 58, 30);
      assert.equal(serve.getPoolSnapshot().headerStageState, 'STAGE_DRAINING');

      const res2 = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b', messages: [{ role: 'user', content: 'new' }], stream: true }),
      });
      assert.equal(res2.status, 503);
      assert.equal(res2.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');

      releaseStream();
      const res1 = await stream1Promise;
      assert.equal(res1.status, 200);
      assert.equal(res1.headers.get('x-tensorfold-stage-state'), 'STAGE_ACTIVE');
      assert.equal(res1.headers.get('x-tensorfold-backend'), 'mlx_tf');
      const body1 = await res1.text();
      assert.match(body1, /part1/);
      assert.match(body1, /part2/);
      assert.match(body1, /\[DONE\]/);
      assert.equal(serve.getPoolSnapshot().totalInflight, 0);

      nowMs = Date.UTC(2026, 5, 10, 17, 1, 0);
      const healthPaused = await fetch(`${addr.url}/healthz`);
      assert.equal(healthPaused.status, 503);
      assert.deepEqual(await healthPaused.json(), { status: 'paused', activeBackends: 0, stageState: 'STAGE_PAUSED' });
    } finally {
      await serve.stop();
      await engine.close();
    }
  });

  it('caches non-expired E2E key on GET /v1/e2e/key and only refreshes upstream within 5s of expiry', async () => {
    let nowMs = 1_800_000_000_000;
    const initialExpSec = Math.floor(nowMs / 1000) + 60; // expires at T+60s
    const engine = await startMockEngine({
      backend: 'cuda',
      model: 'llama-70b',
      e2eExpiresAtSeconds: initialExpSec,
    });
    try {
      const cfg = parseServeConfig({
        host: '127.0.0.1',
        port: 0,
        auth: {},
        backends: [{ id: 'cuda-cache', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      });
      const pool = new BackendPool(cfg, { now: () => nowMs });
      await pool.probeAll({ force: true });
      assert.equal(engine.e2eKeyHits(), 1);

      // Repeated lookups while expiresAtMs > now + 5_000 MUST serve from cache (zero upstream hits!)
      const k1 = await pool.getE2eKeyForModel('llama-70b');
      const k2 = await pool.getE2eKeyForModel('llama-70b');
      assert.equal(k1?.announcement.epoch, 1);
      assert.equal(k2?.announcement.epoch, 1);
      assert.equal(engine.e2eKeyHits(), 1);

      // Advance to T+54s (6s remaining > 5s) -> still cached
      nowMs += 54_000;
      const k3 = await pool.getE2eKeyForModel('llama-70b');
      assert.equal(k3?.announcement.epoch, 1);
      assert.equal(engine.e2eKeyHits(), 1);

      // Advance to T+55s (5s remaining <= 5s) and rotate upstream key -> refreshes upstream once!
      nowMs += 1_000;
      engine.rotateE2eKey(initialExpSec + 120, 2);
      const k4 = await pool.getE2eKeyForModel('llama-70b');
      assert.equal(k4?.announcement.epoch, 2);
      assert.equal(engine.e2eKeyHits(), 2);

      // Subsequent lookup with new key is cached again
      const k5 = await pool.getE2eKeyForModel('llama-70b');
      assert.equal(k5?.announcement.epoch, 2);
      assert.equal(engine.e2eKeyHits(), 2);
    } finally {
      await engine.close();
    }
  });

  it('forwardInferenceStream performs a single connect-time guarded DNS lookup and blocks private resolutions', async () => {
    let lookupCalls = 0;
    const ac = new AbortController();
    await assert.rejects(
      () =>
        forwardInferenceStream({
          target: {
            id: 'dns-test',
            kind: 'http',
            baseUrl: 'http://rebind.serve.example:9000',
            allowPrivateAddresses: false,
            models: ['llama-70b'],
          },
          endpoint: '/v1/chat/completions',
          rawBody: Buffer.from('{}'),
          contentType: 'application/json',
          e2eHeaders: {},
          backend: 'cuda',
          witnessDigest: null,
          stageState: 'STAGE_ACTIVE',
          timeoutMs: 1000,
          maxResponseBytes: 1024,
          clientRes: { headersSent: false, writableEnded: false, destroyed: false } as unknown as http.ServerResponse,
          signal: ac.signal,
          lookup: async () => {
            lookupCalls += 1;
            return [{ address: '127.0.0.1', family: 4 }];
          },
        }),
      BlockedAddressError,
    );
    assert.equal(lookupCalls, 1);
  });
});
