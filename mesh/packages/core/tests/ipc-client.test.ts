import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import { PassThrough } from 'node:stream';
import { chmod, mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { BlockedAddressError } from '../src/address-guard.js';
import {
  generateE2eKeyPair,
  signEngineE2eKeyAnnouncement,
  verifyEngineE2eKeyAnnouncement,
} from '../src/e2e-v4.js';
import { EngineIpcError, TensorFoldEngineClient, verifyOwnerOnlySocket } from '../src/ipc-client.js';
import { consumeSseStream } from '../src/ipc-sse.js';
import { generateWitnessKeyPair, verifyWitnessDocument } from '../src/witness.js';

function createMockEngineServer() {
  const signing = generateWitnessKeyPair();
  const e2e = generateE2eKeyPair();
  const witnessHex = 'a'.repeat(64);
  const instanceHex = 'b'.repeat(32);

  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/v1/capabilities') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        backend: 'mlx_tf',
        max_parallel: 4,
        context_tokens: 32768,
        thinking_supported: true,
        session_kv_cache: true,
        confidential: true,
        execution_witness: true,
        e2e_v4: true,
        e2e_v4_key_exchange: true,
        tf_act_v1: true,
        tf_act_v1_codec: true,
        free_mem_mib: 49152,
        device: 'Apple M4 Max',
        version: '0.9.0',
      }));
      return;
    }
    if (req.method === 'GET' && req.url === '/v1/execution/witness') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        schema: 1,
        state: 'known',
        confidential: true,
        files_changed: false,
        witness: witnessHex,
        content: 'd'.repeat(64),
        instance: instanceHex,
        epoch: 1,
        path: 'qwen3-8b/mlx_tf/tp1/bf16/text',
        signing_pubkey: signing.publicKeyHex,
      }));
      return;
    }
    if (req.method === 'GET' && req.url === '/v1/e2e/key') {
      const ann = signEngineE2eKeyAnnouncement(signing, {
        e2e_pubkey: e2e.publicKeyHex,
        witness: witnessHex,
        instance: instanceHex,
        epoch: 1,
        expires_at: Math.floor(Date.now() / 1000) + 3600,
      });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(ann));
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(': keepalive\n\n');
      res.write('data: {"id":"1","choices":[{"delta":{"content":"Hel');
      setTimeout(() => {
        res.write('lo"}}]}\n\n');
        res.write('data: {"id":"1","choices":[{"delta":{"content":" world"}}]}\n\n');
        res.write('data: [DONE]\n\n');
        res.end();
      }, 10);
      return;
    }
    if (req.url === '/redirect') {
      res.writeHead(302, { location: 'http://169.254.169.254/latest/meta-data/' });
      res.end();
      return;
    }
    res.writeHead(404);
    res.end();
  });

  return { server, signing, e2e, witnessHex };
}

describe('TensorFoldEngineClient IPC transport', () => {
  it('enforces owner-only 0600 Unix domain sockets and serves all endpoints', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-ipc-'));
    const sockPath = join(dir, 'engine.sock');
    const regularFile = join(dir, 'not-a-sock');
    await writeFile(regularFile, 'hi', { mode: 0o600 });

    const { server, signing, witnessHex } = createMockEngineServer();
    try {
      await new Promise<void>((resolve) => server.listen(sockPath, resolve));
      await chmod(sockPath, 0o600);

      const client = new TensorFoldEngineClient({ socketPath: sockPath });

      const caps = await client.getCapabilities();
      assert.equal(caps.backend, 'mlx_tf');
      assert.equal(caps.max_parallel, 4);
      assert.equal(caps.confidential, true);
      assert.equal(caps.free_mem_mib, 49152);

      const rawWitness = await client.getExecutionWitness();
      const verifiedWitness = verifyWitnessDocument(rawWitness);
      assert.equal(verifiedWitness.ok, true);

      const keyAnn = await client.getE2eKey();
      const verifiedKey = verifyEngineE2eKeyAnnouncement(keyAnn, {
        expectedWitness: witnessHex,
        expectedSigningPubkey: signing.publicKeyHex,
      });
      assert.equal(verifiedKey.ok, true);

      const deltas: string[] = [];
      const streamRes = await client.streamChatCompletion(
        { model: 'qwen3-8b', messages: [{ role: 'user', content: 'hi' }] },
        (chunk) => {
          const choices = chunk.choices as Array<{ delta?: { content?: string } }>;
          if (choices[0]?.delta?.content) deltas.push(choices[0].delta.content);
        },
      );
      assert.equal(streamRes.chunks, 2);
      assert.equal(streamRes.done, true);
      assert.equal(deltas.join(''), 'Hello world');

      // AbortSignal cancels an in-flight stream deterministically
      const ac = new AbortController();
      ac.abort();
      await assert.rejects(
        () => client.streamChatCompletion({ model: 'qwen3-8b' }, () => {}, ac.signal),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'Aborted',
      );

      // Relaxing permissions to 0644 MUST fail closed!
      await chmod(sockPath, 0o644);
      await assert.rejects(
        () => client.getCapabilities(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'InsecureSocketPermissions',
      );

      // Regular file MUST fail closed!
      const badFileClient = new TensorFoldEngineClient({ socketPath: regularFile });
      await assert.rejects(
        () => badFileClient.getCapabilities(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'NotASocket',
      );
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('guards HTTP baseUrl against private addresses, redirects, and oversized bodies', async () => {
    const server = http.createServer((req, res) => {
      if (req.url === '/v1/capabilities') {
        res.writeHead(302, { location: 'http://169.254.169.254/' });
        res.end();
        return;
      }
      if (req.url === '/v1/execution/witness') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"pad":"' + 'x'.repeat(2048) + '"}');
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{}');
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    if (!addr || typeof addr !== 'object') throw new Error('Expected TCP address');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    try {
      // Without allowPrivateAddresses -> BlockedAddressError
      const guardedClient = new TensorFoldEngineClient({ baseUrl });
      await assert.rejects(() => guardedClient.getCapabilities(), BlockedAddressError);

      // Hostname resolution performs a single guarded DNS lookup (no redundant pre-check lookup)
      let lookupCalls = 0;
      const dnsBlockedClient = new TensorFoldEngineClient({
        baseUrl: `http://rebind.example.com:${addr.port}`,
        lookup: async () => {
          lookupCalls += 1;
          return [{ address: '127.0.0.1', family: 4 }];
        },
      });
      await assert.rejects(() => dnsBlockedClient.getCapabilities(), BlockedAddressError);
      assert.equal(lookupCalls, 1);

      // With allowPrivateAddresses: true -> redirect is STILL rejected (redirect: error)
      const lanClient = new TensorFoldEngineClient({
        baseUrl,
        allowPrivateAddresses: true,
        maxResponseBytes: 512,
      });
      await assert.rejects(
        () => lanClient.getCapabilities(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'RedirectNotAllowed',
      );

      // Bounded response bytes enforced
      await assert.rejects(
        () => lanClient.getExecutionWitness(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'ResponseTooLarge',
      );
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it('disables http.globalAgent pooling, supports IPv6 [::1], enforces wall-clock timeout, sanitizes ECONNRESET, caps error bodies, and handles coalesced SSE + parent socket checks', async () => {
    let tcpConnections = 0;
    const slowIntervals = new Set<ReturnType<typeof setInterval>>();
    const server = http.createServer((req, res) => {
      if (req.url === '/v1/capabilities') {
        res.writeHead(200, { 'content-type': 'application/json', connection: 'keep-alive' });
        res.end(JSON.stringify({
          backend: 'cpu', max_parallel: 1, context_tokens: 4096, thinking_supported: false,
          session_kv_cache: false, confidential: true, execution_witness: true,
          e2e_v4: true, e2e_v4_key_exchange: true, tf_act_v1: true, tf_act_v1_codec: true,
          free_mem_mib: 1024, device: 'test', version: '0.9.0',
        }));
        return;
      }
      if (req.url === '/v1/execution/witness') {
        // Slow-drip 1 byte every 15ms to defeat idle-only timeouts
        res.writeHead(200, { 'content-type': 'application/json' });
        res.write('{');
        const iv = setInterval(() => {
          if (!res.destroyed) res.write(' ');
        }, 15);
        slowIntervals.add(iv);
        res.on('close', () => { clearInterval(iv); slowIntervals.delete(iv); });
        return;
      }
      if (req.url === '/v1/e2e/key') {
        // Mid-body TCP reset (ECONNRESET / premature close)
        res.writeHead(200, { 'content-type': 'application/json', 'content-length': '256' });
        res.write('{"partial":');
        setTimeout(() => { res.socket?.destroy(); }, 5);
        return;
      }
      if (req.url === '/v1/chat/completions') {
        // Single coalesced write > 1.1 MiB of short valid SSE lines
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        const line = 'data: {"choices":[{"delta":{"content":"x"}}]}\n\n';
        const count = Math.ceil((1_150_000) / line.length);
        res.end(line.repeat(count) + 'data: [DONE]\n\n');
        return;
      }
      if (req.url === '/oversized-sse/v1/chat/completions') {
        // Single SSE line > 1 MiB without newline -> must fail closed
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.end('data: {"pad":"' + 'a'.repeat(1_100_000) + '"}\n\n');
        return;
      }
      res.writeHead(500, { 'content-type': 'text/plain', 'content-length': '65536' });
      res.end('E'.repeat(65536));
    });
    server.on('connection', () => { tcpConnections += 1; });

    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    if (!addr || typeof addr !== 'object') throw new Error('Expected TCP address');

    const v6Server = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        backend: 'cpu', max_parallel: 1, context_tokens: 4096, thinking_supported: false,
        session_kv_cache: false, confidential: true, execution_witness: true,
        e2e_v4: true, e2e_v4_key_exchange: true, tf_act_v1: true, tf_act_v1_codec: true,
        free_mem_mib: 1024, device: 'v6', version: '0.9.0',
      }));
    });
    await new Promise<void>((resolve) => v6Server.listen(0, '::1', resolve));
    const v6Addr = v6Server.address();
    if (!v6Addr || typeof v6Addr !== 'object') throw new Error('Expected IPv6 address');

    const tmpBase = await mkdtemp(join(tmpdir(), 'tf-ipc-parent-'));
    try {
      // 1. agent: false prevents http.globalAgent keep-alive reuse (each request uses a fresh socket)
      const client = new TensorFoldEngineClient({
        baseUrl: `http://127.0.0.1:${addr.port}`,
        allowPrivateAddresses: true,
        timeoutMs: 120,
        maxResponseBytes: 512,
      });
      await client.getCapabilities();
      await client.getCapabilities();
      assert.equal(tcpConnections, 2);

      // 2. IPv6 literal http://[::1]:port works when allowPrivateAddresses: true
      const v6Client = new TensorFoldEngineClient({
        baseUrl: `http://[::1]:${v6Addr.port}`,
        allowPrivateAddresses: true,
      });
      const v6Caps = await v6Client.getCapabilities();
      assert.equal(v6Caps.device, 'v6');

      // 3. Slow-drip response triggers wall-clock deadline timeout
      const t0 = Date.now();
      await assert.rejects(
        () => client.getExecutionWitness(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'RequestFailed' && /timed out/i.test(e.message),
      );
      assert.ok(Date.now() - t0 < 2000);

      // 4. Abrupt mid-body disconnect is sanitized into EngineIpcError('RequestFailed')
      await assert.rejects(
        () => client.getE2eKey(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'RequestFailed',
      );

      // 5. Non-2xx with huge Content-Length (> maxResponseBytes) returns HttpError 500 before 4 MiB buffering
      const errClient = new TensorFoldEngineClient({
        baseUrl: `http://127.0.0.1:${addr.port}/missing-prefix`,
        allowPrivateAddresses: true,
        maxResponseBytes: 512,
      });
      await assert.rejects(
        () => errClient.getCapabilities(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'HttpError' && e.statusCode === 500,
      );

      // 6. Coalesced > 1 MiB SSE payload of short valid lines succeeds; single > 1 MiB line still rejected
      const sseClient = new TensorFoldEngineClient({
        baseUrl: `http://127.0.0.1:${addr.port}`,
        allowPrivateAddresses: true,
        maxStreamBytes: 4 * 1024 * 1024,
      });
      const sseRes = await sseClient.streamChatCompletion({ model: 'm' }, () => {});
      assert.equal(sseRes.done, true);
      assert.ok(sseRes.chunks > 20_000);

      const oversizedLineClient = new TensorFoldEngineClient({
        baseUrl: `http://127.0.0.1:${addr.port}/oversized-sse`,
        allowPrivateAddresses: true,
        maxStreamBytes: 4 * 1024 * 1024,
      });
      await assert.rejects(
        () => oversizedLineClient.streamChatCompletion({ model: 'm' }, () => {}),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'ResponseTooLarge',
      );

      // 7. verifyOwnerOnlySocket rejects symlink parent, world-writable parent, and 0770/0775 group-writable parents
      const realDir = join(tmpBase, 'real');
      const linkDir = join(tmpBase, 'link');
      const worldDir = join(tmpBase, 'world');
      const group770Dir = join(tmpBase, 'group770');
      const group775Dir = join(tmpBase, 'group775');
      await mkdir(realDir, { mode: 0o700 });
      await symlink(realDir, linkDir);
      await mkdir(worldDir, { mode: 0o777 });
      await chmod(worldDir, 0o777);
      await mkdir(group770Dir, { mode: 0o770 });
      await chmod(group770Dir, 0o770);
      await mkdir(group775Dir, { mode: 0o775 });
      await chmod(group775Dir, 0o775);

      const linkClient = new TensorFoldEngineClient({ socketPath: join(linkDir, 'e.sock') });
      await assert.rejects(
        () => linkClient.getCapabilities(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'NotASocket',
      );
      const worldClient = new TensorFoldEngineClient({ socketPath: join(worldDir, 'e.sock') });
      await assert.rejects(
        () => worldClient.getCapabilities(),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'InsecureSocketPermissions',
      );
      await assert.rejects(
        () => verifyOwnerOnlySocket(join(group770Dir, 'e.sock')),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'InsecureSocketPermissions',
      );
      await assert.rejects(
        () => verifyOwnerOnlySocket(join(group775Dir, 'e.sock')),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'InsecureSocketPermissions',
      );
    } finally {
      for (const iv of slowIntervals) clearInterval(iv);
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await new Promise<void>((resolve) => v6Server.close(() => resolve()));
      await rm(tmpBase, { recursive: true, force: true });
    }
  });

  it('consumeSseStream fails immediately on a pre-aborted AbortSignal without hanging', async () => {
    const silentStream = new PassThrough();
    const ac = new AbortController();
    ac.abort();
    let onChunkCalled = false;
    let hangTimer: ReturnType<typeof setTimeout> | undefined;
    try {
      await assert.rejects(
        () => Promise.race([
          consumeSseStream(
            silentStream as unknown as http.IncomingMessage,
            1024,
            () => { onChunkCalled = true; },
            ac.signal,
          ),
          new Promise<never>((_resolve, reject) => {
            hangTimer = setTimeout(() => {
              silentStream.destroy();
              reject(new Error('consumeSseStream hung on pre-aborted signal'));
            }, 150);
          }),
        ]),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'Aborted',
      );
      assert.equal(silentStream.destroyed, true);
      assert.equal(onChunkCalled, false);
    } finally {
      if (hangTimer) clearTimeout(hangTimer);
      silentStream.destroy();
    }
  });
});
