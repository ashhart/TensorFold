import * as http from 'node:http';
import { chmod, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  generateE2eKeyPair,
  generateWitnessKeyPair,
  signEngineE2eKeyAnnouncement,
  type EngineE2eKeyAnnouncement,
  type TensorFoldBackend,
  type TensorFoldCapabilities,
} from '@tensorfold/core';

export interface MockEngineOptions {
  readonly backend: TensorFoldBackend;
  readonly model: string;
  readonly maxParallel?: number;
  readonly confidential?: boolean;
  readonly executionWitness?: boolean;
  readonly e2eV4?: boolean;
  readonly e2eV4KeyExchange?: boolean;
  readonly ipv6?: boolean;
  readonly unixSocket?: boolean;
  readonly unixSocketMode?: number;
  readonly witnessDigest?: string;
  readonly instanceHex?: string;
  readonly e2eExpiresAtSeconds?: number;
  readonly responseDelayMs?: number;
  readonly onInference?: (req: http.IncomingMessage, body: Buffer, res: http.ServerResponse) => void | Promise<void>;
}

export interface MockEngineHandle {
  readonly baseUrl?: string;
  readonly socketPath?: string;
  readonly witnessDigest: string;
  readonly instanceHex: string;
  readonly signingPubkeyHex: string;
  readonly e2eAnnouncement: EngineE2eKeyAnnouncement;
  readonly receivedHeaders: http.IncomingHttpHeaders[];
  readonly receivedBodies: Buffer[];
  readonly abortedCount: () => number;
  readonly e2eKeyHits: () => number;
  rotateE2eKey(expiresAtSeconds: number, epoch?: number): EngineE2eKeyAnnouncement;
  setFilesChanged(changed: boolean): void;
  close(): Promise<void>;
}

export async function startMockEngine(opts: MockEngineOptions): Promise<MockEngineHandle> {
  const witnessKey = generateWitnessKeyPair();
  const e2eKey = generateE2eKeyPair();
  const witnessDigest = opts.witnessDigest ?? 'a'.repeat(64);
  const instanceHex = opts.instanceHex ?? 'b'.repeat(32);
  const contentDigest = 'c'.repeat(64);
  let filesChanged = false;
  let aborted = 0;
  let e2eKeyHitCount = 0;
  const receivedHeaders: http.IncomingHttpHeaders[] = [];
  const receivedBodies: Buffer[] = [];

  let e2eAnnouncement = signEngineE2eKeyAnnouncement(witnessKey, {
    e2e_pubkey: e2eKey.publicKeyHex,
    witness: witnessDigest,
    instance: instanceHex,
    epoch: 1,
    expires_at: opts.e2eExpiresAtSeconds ?? Math.floor(Date.now() / 1000) + 3600,
  });

  const capabilities: TensorFoldCapabilities = {
    backend: opts.backend,
    max_parallel: opts.maxParallel ?? 4,
    context_tokens: 32768,
    thinking_supported: true,
    session_kv_cache: true,
    confidential: opts.confidential ?? true,
    execution_witness: opts.executionWitness ?? true,
    e2e_v4: opts.e2eV4 ?? true,
    e2e_v4_key_exchange: opts.e2eV4KeyExchange ?? (opts.e2eV4 ?? true),
    tf_act_v1: false,
    tf_act_v1_codec: false,
    free_mem_mib: 24576,
    device: `mock-${opts.backend}-device`,
    version: '0.1.0-test',
  };

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://mock.local');
    if (req.method === 'GET' && url.pathname === '/v1/capabilities') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(capabilities));
      return;
    }
    if (req.method === 'GET' && url.pathname === '/v1/execution/witness') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        schema: 1,
        state: filesChanged ? 'invalid' : 'known',
        confidential: opts.confidential ?? true,
        witness: witnessDigest,
        content: contentDigest,
        instance: instanceHex,
        epoch: 1,
        path: `${opts.model}/${opts.backend}/tp1/q4/text`,
        signing_pubkey: witnessKey.publicKeyHex,
        files_changed: filesChanged,
      }));
      return;
    }
    if (req.method === 'GET' && url.pathname === '/v1/e2e/key') {
      e2eKeyHitCount += 1;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(e2eAnnouncement));
      return;
    }
    if (req.method === 'POST') {
      req.on('aborted', () => { aborted += 1; });
      res.on('close', () => { if (!res.writableEnded) aborted += 1; });
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = Buffer.concat(chunks);
      receivedHeaders.push(req.headers);
      receivedBodies.push(body);
      if (opts.responseDelayMs) await new Promise((r) => setTimeout(r, opts.responseDelayMs));
      if (opts.onInference) {
        await opts.onInference(req, body, res);
        return;
      }
      res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' });
      res.write(`data: ${JSON.stringify({ id: 'cmpl-1', choices: [{ delta: { content: 'hello ' } }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ id: 'cmpl-1', choices: [{ delta: { content: opts.backend } }] })}\n\n`);
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }
    res.writeHead(404);
    res.end();
  });

  let tmpDir: string | undefined;
  let socketPath: string | undefined;
  let baseUrl: string | undefined;
  if (opts.unixSocket) {
    tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-sock-'));
    socketPath = join(tmpDir, 'engine.sock');
    await new Promise<void>((resolve) => server.listen(socketPath!, resolve));
    await chmod(socketPath, opts.unixSocketMode ?? 0o600);
  } else {
    const bindHost = opts.ipv6 ? '::1' : '127.0.0.1';
    await new Promise<void>((resolve) => server.listen(0, bindHost, resolve));
    const addr = server.address();
    if (!addr || typeof addr === 'string') throw new Error('Expected TCP address');
    baseUrl = opts.ipv6 ? `http://[::1]:${addr.port}` : `http://127.0.0.1:${addr.port}`;
  }

  return {
    baseUrl,
    socketPath,
    witnessDigest,
    instanceHex,
    signingPubkeyHex: witnessKey.publicKeyHex,
    e2eAnnouncement,
    receivedHeaders,
    receivedBodies,
    abortedCount: () => aborted,
    e2eKeyHits: () => e2eKeyHitCount,
    rotateE2eKey(expiresAtSeconds: number, epoch = 2) {
      e2eAnnouncement = signEngineE2eKeyAnnouncement(witnessKey, {
        e2e_pubkey: e2eKey.publicKeyHex,
        witness: witnessDigest,
        instance: instanceHex,
        epoch,
        expires_at: expiresAtSeconds,
      });
      return e2eAnnouncement;
    },
    setFilesChanged(changed: boolean) { filesChanged = changed; },
    async close() {
      e2eKey.zeroize();
      await new Promise<void>((resolve) => server.close(() => resolve()));
      if (tmpDir) await rm(tmpDir, { recursive: true, force: true });
    },
  };
}
