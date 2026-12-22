import * as assert from 'node:assert/strict';
import { createHash, generateKeyPairSync } from 'node:crypto';
import { readdir, readFile } from 'node:fs/promises';
import * as http from 'node:http';
import { dirname, join } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { ZERO_TOPK_HEX, ZeroLogLogger, generateWitnessKeyPair, type TensorFoldCapabilities } from '@tensorfold/core';
import { TensorFoldServe, type PoolSnapshot } from '@tensorfold/serve';
import {
  AdapterValidationError,
  AkashAdapter,
  AkashSdlValidationError,
  AntseedAdapter,
  AntseedForgeAdapter,
  ChutesAdapter,
  GonkaAdapter,
  OpenAiCompatAdapter,
  createGonkaWitnessReceiptJson,
  generateAkashSdl,
  isHostAllowedForRequest,
  isSafeModelId,
  normalizeDeterministicRequest,
  summarizePoolSnapshot,
  verifyGonkaWitnessHeaders,
  type AdapterHttpHandler,
  type AkashSdlSpec,
  type ForgeCoordinatorLike,
} from '../src/index.js';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const PACKAGE_ROOT = join(THIS_DIR, '..', '..');

function makeBackend(overrides: Partial<PoolSnapshot['backends'][number]> = {}): PoolSnapshot['backends'][number] {
  return {
    id: 'worker-0',
    kind: 'unix',
    backend: 'cuda',
    models: ['tensorfold/qwen-32b'],
    healthy: true,
    stageState: 'active',
    mode: 'full',
    inflight: 0,
    maxInflight: 8,
    latencyMs: 10,
    witnessDigest: 'a'.repeat(64),
    confidential: true,
    executionWitness: true,
    e2eV4: true,
    e2eV4KeyExchange: true,
    tfActV1: true,
    ...overrides,
  };
}

function makeSnapshot(overrides: Partial<PoolSnapshot> = {}): PoolSnapshot {
  const backends = overrides.backends ?? [makeBackend()];
  return {
    stageState: 'active',
    headerStageState: 'STAGE_ACTIVE',
    activeBackends: backends.filter((b) => b.healthy && b.stageState === 'active').length,
    totalBackends: backends.length,
    totalInflight: 0,
    backends,
    ...overrides,
  };
}

function makeFakeServe(getSnapshot: () => PoolSnapshot, zeroLog = true): TensorFoldServe {
  return {
    config: { zeroLog },
    getPoolSnapshot: getSnapshot,
    pool: { getWitnessForModel: () => null },
  } as unknown as TensorFoldServe;
}

async function callHandler(
  handler: AdapterHttpHandler,
  opts: {
    readonly path: string;
    readonly host?: string | string[];
    readonly rawHeaders?: string[];
    readonly localAddress?: string;
    readonly method?: string;
  },
): Promise<{ readonly handled: boolean; readonly status: number; readonly headers: Record<string, string>; readonly text: string }> {
  let status = 0;
  let headers: Record<string, string> = {};
  let text = '';
  const req = {
    method: opts.method ?? 'GET',
    url: opts.path,
    headers: opts.host !== undefined ? { host: opts.host } : {},
    rawHeaders: opts.rawHeaders ?? (typeof opts.host === 'string' ? ['Host', opts.host] : []),
    socket: { localAddress: opts.localAddress ?? '127.0.0.1' },
  } as unknown as http.IncomingMessage;
  const res = {
    headersSent: false,
    writableEnded: false,
    destroyed: false,
    writeHead(code: number, hdrs?: Record<string, string>) {
      status = code;
      if (hdrs) headers = { ...hdrs };
      res.headersSent = true;
      return res;
    },
    end(chunk?: Buffer | string) {
      if (chunk !== undefined) text += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : chunk;
      res.writableEnded = true;
      return res;
    },
  };
  const handled = await handler(req, res as unknown as http.ServerResponse);
  return { handled, status, headers, text };
}

function makeValidAkashSpec(overrides: Partial<AkashSdlSpec> = {}): AkashSdlSpec {
  return {
    backend: 'cuda',
    image: `ghcr.io/tensorfold/tensorfold-cuda@sha256:${'a'.repeat(64)}`,
    modelRepo: 'tensorfold-org/qwen-32b-tfq4',
    modelCommitSha: '0123456789abcdef0123456789abcdef01234567',
    binarySha256: 'b'.repeat(64),
    gpuUnits: 1,
    cpuUnits: 8,
    memoryGi: 48,
    storageGi: 16,
    port: 8000,
    ...overrides,
  };
}

describe('Loopback Host Guard & Error Isolation across all 6 adapters', () => {
  it('rejects DNS-rebinding Host (evil.example) with 421 invalid_host and isolates errors with sanitized 500 across all 6 adapters', async () => {
    const okServe = makeFakeServe(() => makeSnapshot());
    const throwingServe = makeFakeServe(() => {
      throw new Error('upstream 10.99.88.77 secret sk_live_1234567890abcdef failed');
    });
    const okCoord: ForgeCoordinatorLike = {
      listManifests: () => [],
      getJobProgress: () => { throw new Error('unused'); },
    };
    const throwingCoord: ForgeCoordinatorLike = {
      listManifests: () => { throw new Error('coord 10.99.88.77 secret sk_live_1234567890abcdef failed'); },
      getJobProgress: () => { throw new Error('unused'); },
    };

    const routes: Array<{ name: string; path: string; okHandler: AdapterHttpHandler; errHandler: AdapterHttpHandler }> = [
      {
        name: 'chutes',
        path: '/v1/adapter/chutes/descriptor',
        okHandler: new ChutesAdapter().createHttpHandler(okServe),
        errHandler: new ChutesAdapter().createHttpHandler(throwingServe),
      },
      {
        name: 'akash',
        path: '/v1/adapter/akash/descriptor',
        okHandler: new AkashAdapter().createHttpHandler(okServe),
        errHandler: new AkashAdapter().createHttpHandler(throwingServe),
      },
      {
        name: 'gonka',
        path: '/v1/adapter/gonka/descriptor',
        okHandler: new GonkaAdapter().createHttpHandler(okServe),
        errHandler: new GonkaAdapter().createHttpHandler(throwingServe),
      },
      {
        name: 'antseed',
        path: '/v1/adapter/antseed/descriptor',
        okHandler: new AntseedAdapter().createHttpHandler(okServe),
        errHandler: new AntseedAdapter().createHttpHandler(throwingServe),
      },
      {
        name: 'openai-compat',
        path: '/v1/adapter/openai/descriptor',
        okHandler: new OpenAiCompatAdapter().createHttpHandler(okServe),
        errHandler: new OpenAiCompatAdapter().createHttpHandler(throwingServe),
      },
      {
        name: 'antseed-forge',
        path: '/v1/adapter/antseed/forge/descriptor',
        okHandler: new AntseedForgeAdapter({ escrowContract: '0x1111111111111111111111111111111111111111' }).createForgeHttpHandler(okCoord),
        errHandler: new AntseedForgeAdapter({ escrowContract: '0x1111111111111111111111111111111111111111' }).createForgeHttpHandler(throwingCoord),
      },
    ];

    for (const r of routes) {
      // Loopback Host accepted (127.0.0.1, 127.0.0.2, localhost, [::1])
      for (const goodHost of ['127.0.0.1:8080', '127.0.0.2:8080', 'localhost:8080', '[::1]:8080']) {
        const res = await callHandler(r.okHandler, { path: r.path, host: goodHost, localAddress: '127.0.0.2' });
        assert.equal(res.handled, true, `${r.name} should handle ${goodHost}`);
        assert.equal(res.status, 200, `${r.name} should accept loopback host ${goodHost}`);
      }

      // Evil DNS-rebinding Host rejected with 421 invalid_host
      for (const badHost of ['evil.example', 'evil.example:8080', '127.0.0.1.evil.example']) {
        const res = await callHandler(r.okHandler, { path: r.path, host: badHost, localAddress: '127.0.0.1' });
        assert.equal(res.handled, true);
        assert.equal(res.status, 421, `${r.name} must reject ${badHost} with 421`);
        assert.equal((JSON.parse(res.text) as { error: string }).error, 'invalid_host');
      }

      // Missing and duplicate Host rejected with 421
      const missingRes = await callHandler(r.okHandler, { path: r.path, localAddress: '127.0.0.1' });
      assert.equal(missingRes.status, 421, `${r.name} must reject missing Host`);
      const dupRes = await callHandler(r.okHandler, {
        path: r.path,
        host: '127.0.0.1:8080',
        rawHeaders: ['Host', '127.0.0.1:8080', 'Host', 'evil.example'],
        localAddress: '127.0.0.1',
      });
      assert.equal(dupRes.status, 421, `${r.name} must reject duplicate Host`);

      // Error isolation returns sanitized 500 with zero IP/secret/stack leakage
      const errRes = await callHandler(r.errHandler, { path: r.path, host: '127.0.0.1:8080' });
      assert.equal(errRes.handled, true);
      assert.equal(errRes.status, 500, `${r.name} must isolate errors as 500`);
      const errJson = JSON.parse(errRes.text) as { error: string; message: string };
      assert.equal(errJson.error, 'internal_error');
      assert.equal(errRes.text.includes('10.99.88.77'), false, `${r.name} must redact IPs`);
      assert.equal(errRes.text.includes('sk_live_1234567890abcdef'), false, `${r.name} must redact keys`);
      assert.equal(errRes.text.includes('at '), false, `${r.name} must not leak stack traces`);
    }

    // Explicit allowedHosts allowlist respected on non-loopback sockets
    const customChutes = new ChutesAdapter({ allowedHosts: ['mesh.example'] }).createHttpHandler(okServe);
    const allowedRes = await callHandler(customChutes, { path: '/health', host: 'mesh.example:443', localAddress: '203.0.113.10' });
    assert.equal(allowedRes.status, 200);
    const blockedRes = await callHandler(customChutes, { path: '/health', host: 'evil.example', localAddress: '203.0.113.10' });
    assert.equal(blockedRes.status, 421);
  });

  it('uses null-prototype header maps across all adapters and excludes draining/paused backends from active summary', () => {
    for (const headers of [
      new ChutesAdapter().buildResponseHeaders({ backend: 'cuda' }),
      new AkashAdapter().buildResponseHeaders({ backend: 'cuda' }),
      new GonkaAdapter().buildResponseHeaders({ backend: 'cuda' }),
      new AntseedAdapter().buildResponseHeaders({ backend: 'cuda' }),
      new OpenAiCompatAdapter().buildResponseHeaders({ backend: 'cuda' }),
      new AntseedForgeAdapter().buildForgeHeaders('STAGE_ACTIVE'),
    ]) {
      assert.equal(Object.getPrototypeOf(headers), null);
    }

    const snap = makeSnapshot({
      backends: [
        makeBackend({ id: 'draining-0', backend: 'cuda', models: ['model-draining'], healthy: true, stageState: 'draining', e2eV4: true, executionWitness: true }),
        makeBackend({ id: 'paused-0', backend: 'mlx_tf', models: ['model-paused'], healthy: true, stageState: 'paused', e2eV4: true, executionWitness: true }),
        makeBackend({ id: 'active-0', backend: 'vulkan_tf', models: ['model-active'], healthy: true, stageState: 'active', e2eV4: false, executionWitness: false, confidential: false }),
      ],
    });
    const summary = summarizePoolSnapshot(snap);
    assert.equal(summary.healthyBackends, 1);
    assert.deepEqual(summary.backends, ['vulkan_tf']);
    assert.deepEqual(summary.models, ['model-active']);
    assert.equal(summary.e2eSupported, false);
    assert.equal(summary.witnessSupported, false);
    assert.equal(summary.confidential, false);
  });
});

describe('Akash SDL v2.0 P1-16 hardening', () => {
  it('emits TENSORFOLD_IPC_MODE=tcp, TENSORFOLD_BIND_HOST=0.0.0.0, and placeholder-free TENSORFOLD_API_KEY=', () => {
    const sdl = generateAkashSdl(makeValidAkashSpec({ ramScratchGi: 48 }));
    assert.match(sdl, /^\s+- TENSORFOLD_IPC_MODE=tcp$/m);
    assert.match(sdl, /^\s+- TENSORFOLD_BIND_HOST=0\.0\.0\.0$/m);
    assert.match(sdl, /^\s+- TENSORFOLD_API_KEY=$/m);
    assert.doesNotMatch(sdl, /change-me|placeholder|replace-me/i);
  });

  it('rejects all-zero SHA-256/SHA-1 digests, traversal modelRepo segments, ramScratchGi > memoryGi, and non-finite resources', () => {
    const badCases: Array<[string, Partial<AkashSdlSpec>]> = [
      ['all-zero binarySha256', { binarySha256: '0'.repeat(64) }],
      ['all-zero image sha256', { image: `ghcr.io/tensorfold/cuda@sha256:${'0'.repeat(64)}` }],
      ['all-zero modelCommitSha', { modelCommitSha: '0'.repeat(40) }],
      ['dot slash dot modelRepo', { modelRepo: './.' }],
      ['leading dot segment modelRepo', { modelRepo: './repo' }],
      ['trailing dot segment modelRepo', { modelRepo: 'org/.' }],
      ['parent traversal prefix', { modelRepo: '../foo' }],
      ['parent traversal suffix', { modelRepo: 'org/..' }],
      ['hidden segment modelRepo', { modelRepo: '.hidden/repo' }],
      ['ramScratchGi > memoryGi', { memoryGi: 16, ramScratchGi: 32 }],
      ['zero ramScratchGi', { ramScratchGi: 0 }],
      ['NaN ramScratchGi', { ramScratchGi: Number.NaN }],
      ['Infinity cpuUnits', { cpuUnits: Number.POSITIVE_INFINITY }],
      ['NaN cpuUnits', { cpuUnits: Number.NaN }],
      ['negative memoryGi', { memoryGi: -4 }],
      ['Infinity storageGi', { storageGi: Number.POSITIVE_INFINITY }],
    ];
    for (const [label, patch] of badCases) {
      assert.throws(
        () => generateAkashSdl(makeValidAkashSpec(patch)),
        (err: unknown) => err instanceof AkashSdlValidationError,
        `Expected AkashSdlValidationError for ${label}`,
      );
    }
  });
});

describe('Gonka receipt & determinism P2 hardening', () => {
  it('enforces pinned key/witness, requires X-Gonka-Witness-Digest, and rejects duplicate headers and conflicting aliases', () => {
    const adapter = new GonkaAdapter();
    const signer = generateWitnessKeyPair();
    const other = generateWitnessKeyPair();
    const signerPem = signer.publicKey.export({ format: 'pem', type: 'spki' }).toString();
    const otherPem = other.publicKey.export({ format: 'pem', type: 'spki' }).toString();
    const rsaPem = generateKeyPairSync('rsa', { modulusLength: 2048 }).publicKey
      .export({ format: 'pem', type: 'spki' })
      .toString();

    const bodySha256 = createHash('sha256').update('{"ok":true}').digest('hex');
    const witnessHex = 'd'.repeat(64);
    const receiptJson = createGonkaWitnessReceiptJson(signer, {
      witnessHex,
      bindingHex: bodySha256,
      promptTokens: 8,
      completionTokens: 16,
      topkLogitSha256: ZERO_TOPK_HEX,
      instanceHex: 'e'.repeat(32),
      epoch: 3,
    });
    const headers = adapter.buildResponseHeaders({
      witnessDigestHex: witnessHex,
      witnessPubkeyHex: signer.publicKeyHex,
      witnessReceiptJson: receiptJson,
    });

    // Pinned PEM + pinned witness digest succeeds
    const okPinned = verifyGonkaWitnessHeaders(headers, bodySha256, {
      expectedPublicKeyPem: signerPem,
      expectedWitnessDigestHex: witnessHex,
      requirePinnedKey: true,
    });
    assert.equal(okPinned.ok, true);

    // Mismatched pinned PEM, invalid PEM, non-P256 PEM, wrong witness digest, missing pin all fail closed
    assert.equal(verifyGonkaWitnessHeaders(headers, { expectedPublicKeyPem: otherPem }).ok, false);
    assert.equal(verifyGonkaWitnessHeaders(headers, { expectedPublicKeyPem: 'not-a-pem' }).ok, false);
    assert.equal(verifyGonkaWitnessHeaders(headers, { expectedPublicKeyPem: rsaPem }).ok, false);
    assert.equal(verifyGonkaWitnessHeaders(headers, { expectedWitnessDigestHex: 'f'.repeat(64) }).ok, false);
    assert.equal(verifyGonkaWitnessHeaders(headers, { requirePinnedKey: true }).ok, false);

    // GonkaAdapter with configured pin enforces it by default
    const pinnedAdapter = new GonkaAdapter({ expectedPublicKeyPem: signerPem, expectedWitnessDigestHex: witnessHex });
    assert.equal(pinnedAdapter.verifyWitnessHeaders(headers, bodySha256).ok, true);
    const wrongPinnedAdapter = new GonkaAdapter({ expectedPublicKeyPem: otherPem });
    assert.equal(wrongPinnedAdapter.verifyWitnessHeaders(headers, bodySha256).ok, false);

    // Missing X-Gonka-Witness-Digest fails closed strictly
    const noDigest = { ...headers };
    delete noDigest['X-Gonka-Witness-Digest'];
    assert.equal(verifyGonkaWitnessHeaders(noDigest, bodySha256).ok, false);

    // Duplicate headers (array, comma-joined, case-variant keys) fail closed
    assert.equal(verifyGonkaWitnessHeaders({ ...headers, 'X-Gonka-Witness-Digest': [witnessHex, witnessHex] }).ok, false);
    assert.equal(verifyGonkaWitnessHeaders({ ...headers, 'X-Gonka-Witness-Digest': `${witnessHex}, ${witnessHex}` }).ok, false);
    assert.equal(
      verifyGonkaWitnessHeaders({ ...headers, 'x-gonka-witness-digest': witnessHex }).ok,
      false,
    );

    // Conflicting alias keys inside receipt JSON fail closed
    const receiptObj = JSON.parse(receiptJson) as Record<string, unknown>;
    const aliasedJson = JSON.stringify({ ...receiptObj, witness_hex: '1'.repeat(64) });
    assert.equal(
      verifyGonkaWitnessHeaders({
        ...headers,
        'X-Gonka-Witness-Receipt': Buffer.from(aliasedJson, 'utf8').toString('base64url'),
      }).ok,
      false,
    );
    const aliasedSigJson = JSON.stringify({ ...receiptObj, sig: '2'.repeat(128) });
    assert.equal(
      verifyGonkaWitnessHeaders({
        ...headers,
        'X-Gonka-Witness-Receipt': Buffer.from(aliasedSigJson, 'utf8').toString('base64url'),
      }).ok,
      false,
    );
  });

  it('enforces temperature=0 and top_p=1 even when e2e_v4: true is combined with plaintext messages/prompt and validates model IDs strictly', async () => {
    const bypassAttempt = normalizeDeterministicRequest({
      e2e_v4: true,
      model: 'tensorfold/qwen-32b',
      messages: [{ role: 'user', content: 'plaintext prompt' }],
      temperature: 0.95,
      top_p: 0.4,
    });
    assert.equal(bypassAttempt.temperature, 0);
    assert.equal(bypassAttempt.top_p, 1);
    assert.equal(bypassAttempt.seed, 0);

    const promptBypass = normalizeDeterministicRequest({
      e2e_v4: true,
      prompt: 'raw plaintext prompt',
      temperature: 1.2,
      top_p: 0.2,
    });
    assert.equal(promptBypass.temperature, 0);
    assert.equal(promptBypass.top_p, 1);

    const encryptedBypass = normalizeDeterministicRequest({
      encrypted: true,
      input: 'responses input',
      temperature: 0.7,
    });
    assert.equal(encryptedBypass.temperature, 0);
    assert.equal(encryptedBypass.top_p, 1);

    // Strict isSafeModelId validation in normalizeDeterministicRequest and /witness endpoint
    assert.equal(isSafeModelId('tensorfold/qwen-32b'), true);
    for (const badModel of ['', 'org/./bad', 'org//bad', 'org/..', '../etc/passwd', 'org/bad/']) {
      assert.equal(isSafeModelId(badModel), false);
      assert.throws(
        () => normalizeDeterministicRequest({ model: badModel, messages: [] }),
        (err: unknown) => err instanceof AdapterValidationError && err.code === 'InvalidModelId',
      );
    }

    const gonkaHandler = new GonkaAdapter().createHttpHandler(makeFakeServe(() => makeSnapshot()));
    for (const badQuery of ['?model=org/./bad', '?model=org//bad', '?model=', '?model=a&model=b']) {
      const res = await callHandler(gonkaHandler, { path: `/v1/adapter/gonka/witness${badQuery}`, host: '127.0.0.1:8080' });
      assert.equal(res.status, 400, `Expected 400 for ${badQuery}`);
    }
  });

  it('returns 503 with X-TensorFold-Stage-State when TensorFoldServe is draining (serve.stop() with in-flight stream) or paused without querying pool witness', async () => {
    // Unit check: getWitnessForModel must not be called when snapshot is draining or paused
    for (const stage of [
      { stageState: 'draining' as const, headerStageState: 'STAGE_DRAINING' as const },
      { stageState: 'paused' as const, headerStageState: 'STAGE_PAUSED' as const },
    ]) {
      let poolCalls = 0;
      const fakeServe = {
        config: { zeroLog: true },
        getPoolSnapshot: () => makeSnapshot({ stageState: stage.stageState, headerStageState: stage.headerStageState }),
        pool: {
          getWitnessForModel: () => {
            poolCalls += 1;
            return {
              id: 'worker-0',
              backend: 'cuda',
              stageState: 'active',
              witness: { witness: 'a'.repeat(64), signing_pubkey: generateWitnessKeyPair().publicKeyHex },
            };
          },
        },
      } as unknown as TensorFoldServe;
      const handler = new GonkaAdapter().createHttpHandler(fakeServe);
      const res = await callHandler(handler, { path: '/v1/adapter/gonka/witness', host: '127.0.0.1:8080' });
      assert.equal(poolCalls, 0, `getWitnessForModel must not be called during ${stage.headerStageState}`);
      assert.equal(res.status, 503);
      assert.equal(res.headers['x-tensorfold-stage-state'], stage.headerStageState);
      const body = JSON.parse(res.text) as { error: { code: string; message: string; stageState: string } };
      assert.equal(body.error.code, 'witness_unavailable');
      assert.equal(typeof body.error.message, 'string');
      assert.ok(body.error.message.length > 0);
      assert.equal(body.error.stageState, stage.headerStageState);
    }

    // Live integration: serve.stop() with an active in-flight stream puts serve into STAGE_DRAINING
    // while the underlying pool still considers the backend active.
    const witnessKey = generateWitnessKeyPair();
    const witnessDigest = 'a'.repeat(64);
    const modelId = 'tensorfold/qwen-32b';
    const caps: TensorFoldCapabilities = {
      backend: 'cuda',
      max_parallel: 4,
      context_tokens: 32768,
      thinking_supported: true,
      session_kv_cache: true,
      confidential: true,
      execution_witness: true,
      e2e_v4: false,
      e2e_v4_key_exchange: false,
      tf_act_v1: false,
      tf_act_v1_codec: false,
      free_mem_mib: 16384,
      device: 'mock-cuda-0',
      version: '0.1.0',
    };

    let markStreamStarted!: () => void;
    const streamStarted = new Promise<void>((resolve) => { markStreamStarted = resolve; });
    let releaseStream!: () => void;
    const streamRelease = new Promise<void>((resolve) => { releaseStream = resolve; });

    const mockWorker = http.createServer((req, res) => {
      const url = new URL(req.url ?? '/', 'http://mock.local');
      if (req.method === 'GET' && url.pathname === '/v1/capabilities') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(caps));
        return;
      }
      if (req.method === 'GET' && url.pathname === '/v1/execution/witness') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          schema: 1,
          state: 'known',
          confidential: true,
          witness: witnessDigest,
          content: 'c'.repeat(64),
          instance: 'b'.repeat(32),
          epoch: 1,
          path: 'qwen-32b/cuda/tp1/q4/text',
          signing_pubkey: witnessKey.publicKeyHex,
          files_changed: false,
        }));
        return;
      }
      if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
        req.resume();
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.write('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n');
        markStreamStarted();
        void streamRelease.then(() => {
          if (!res.writableEnded && !res.destroyed) {
            res.end('data: [DONE]\n\n');
          }
        });
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => mockWorker.listen(0, '127.0.0.1', resolve));
    const workerAddr = mockWorker.address();
    assert.ok(workerAddr && typeof workerAddr !== 'string');
    const workerUrl = `http://127.0.0.1:${workerAddr.port}`;

    let gonkaHandler!: AdapterHttpHandler;
    const serve = new TensorFoldServe({
      logger: new ZeroLogLogger({ service: 'tensorfold-adapters-hardening-test', sink: () => {} }),
      adapterHandlers: [
        {
          name: 'gonka',
          handleRequest: (req, res) => gonkaHandler(req, res),
        },
      ],
      config: {
        host: '127.0.0.1',
        port: 0,
        allowUnauthenticated: true,
        drainTimeoutMs: 5000,
        backends: [
          {
            id: 'cuda-worker-drain-test',
            kind: 'http',
            baseUrl: workerUrl,
            allowPrivateAddresses: true,
            models: [modelId],
          },
        ],
      },
    });
    gonkaHandler = new GonkaAdapter().createHttpHandler(serve);

    let stopPromise: Promise<void> | null = null;
    try {
      const addr = await serve.start();
      assert.ok(addr.url);

      // Active state serves witness normally
      const activeRes = await fetch(`${addr.url}/v1/adapter/gonka/witness`);
      assert.equal(activeRes.status, 200);
      assert.equal(activeRes.headers.get('x-tensorfold-stage-state'), 'STAGE_ACTIVE');

      // Start an active in-flight stream to hold serve.stop() in STAGE_DRAINING
      const streamResPromise = fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: modelId, messages: [{ role: 'user', content: 'ping' }], stream: true }),
      });
      await streamStarted;

      // Initiate graceful drain while the in-flight stream is still open
      stopPromise = serve.stop();

      const drainingRes = await fetch(`${addr.url}/v1/adapter/gonka/witness`);
      assert.equal(drainingRes.status, 503);
      assert.equal(drainingRes.headers.get('x-tensorfold-stage-state'), 'STAGE_DRAINING');
      const drainingBody = (await drainingRes.json()) as {
        error: { code: string; message: string; stageState: string };
      };
      assert.equal(drainingBody.error.code, 'witness_unavailable');
      assert.equal(drainingBody.error.stageState, 'STAGE_DRAINING');

      // Release stream and let drain finish cleanly
      releaseStream();
      const streamRes = await streamResPromise;
      assert.equal(streamRes.status, 200);
      await streamRes.text();
      await stopPromise;
      stopPromise = null;

      // Once stopped (STAGE_PAUSED), direct handler invocation also returns 503 + STAGE_PAUSED
      const pausedRes = await callHandler(gonkaHandler, { path: '/v1/adapter/gonka/witness', host: '127.0.0.1:8080' });
      assert.equal(pausedRes.status, 503);
      assert.equal(pausedRes.headers['x-tensorfold-stage-state'], 'STAGE_PAUSED');
      const pausedBody = JSON.parse(pausedRes.text) as { error: { code: string; stageState: string } };
      assert.equal(pausedBody.error.code, 'witness_unavailable');
      assert.equal(pausedBody.error.stageState, 'STAGE_PAUSED');
    } finally {
      releaseStream();
      if (stopPromise) {
        await stopPromise;
      } else {
        await serve.stop();
      }
      await new Promise<void>((resolve) => mockWorker.close(() => resolve()));
    }
  });
});

describe('AntseedAdapter and ChutesAdapter honest capabilities & stage states', () => {
  it('AntseedAdapter rejects invalid retryAfterSeconds, derives e2eV4/witnessP256 dynamically, and distinguishes paused/draining/unhealthy', async () => {
    for (const badRetry of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 1.5, 3601]) {
      assert.throws(
        () => new AntseedAdapter({ retryAfterSeconds: badRetry }),
        (err: unknown) => err instanceof AdapterValidationError && err.code === 'InvalidRetryAfter',
      );
    }

    const adapter = new AntseedAdapter({ retryAfterSeconds: 9 });
    const plainSnap = makeSnapshot({
      backends: [makeBackend({ e2eV4: false, executionWitness: false, witnessDigest: null })],
    });
    const desc = adapter.buildServiceDescriptor(plainSnap);
    assert.equal(desc.metadata.e2eV4, false);
    assert.equal(desc.metadata.witnessP256, false);
    const health = adapter.formatHealthPayload(plainSnap);
    assert.equal(health.extra?.e2e_v4, false);
    assert.equal(health.extra?.witness_p256, false);

    // Draining vs Paused vs Unhealthy status responses
    let currentSnap = makeSnapshot({
      stageState: 'draining',
      headerStageState: 'STAGE_DRAINING',
      backends: [makeBackend({ healthy: true, stageState: 'draining' })],
    });
    const handler = adapter.createHttpHandler(makeFakeServe(() => currentSnap));

    const drainingRes = await callHandler(handler, { path: '/v1/adapter/antseed/status', host: '127.0.0.1:8080' });
    assert.equal(drainingRes.status, 503);
    assert.equal(JSON.parse(drainingRes.text).error, 'STAGE_DRAINING');
    assert.equal(JSON.parse(drainingRes.text).status, 'draining');

    currentSnap = makeSnapshot({
      stageState: 'paused',
      headerStageState: 'STAGE_PAUSED',
      backends: [makeBackend({ healthy: true, stageState: 'paused' })],
    });
    const pausedRes = await callHandler(handler, { path: '/v1/adapter/antseed/status', host: '127.0.0.1:8080' });
    assert.equal(pausedRes.status, 503);
    assert.equal(JSON.parse(pausedRes.text).error, 'STAGE_PAUSED');
    assert.equal(JSON.parse(pausedRes.text).status, 'paused');

    currentSnap = makeSnapshot({
      stageState: 'paused',
      headerStageState: 'STAGE_PAUSED',
      backends: [makeBackend({ healthy: false, stageState: 'active' })],
    });
    const unhealthyRes = await callHandler(handler, { path: '/v1/adapter/antseed/status', host: '127.0.0.1:8080' });
    assert.equal(unhealthyRes.status, 503);
    assert.equal(JSON.parse(unhealthyRes.text).error, 'UNHEALTHY');
    assert.equal(JSON.parse(unhealthyRes.text).status, 'unhealthy');
  });

  it('ChutesAdapter derives ipcMode, zero_log, and files_changed honestly from live capabilities and options', async () => {
    const adapter = new ChutesAdapter();

    // HTTP backend with non-confidential + unverified witness
    const httpUnverified = makeSnapshot({
      backends: [makeBackend({ kind: 'http', confidential: false, executionWitness: false, witnessDigest: null })],
    });
    const descHttp = adapter.buildServiceDescriptor(httpUnverified);
    assert.equal(descHttp.metadata.ipcMode, 'http');
    assert.equal(descHttp.metadata.zeroLog, false);
    assert.equal(descHttp.metadata.noRequestLog, false);
    const healthHttp = adapter.formatHealthPayload(httpUnverified);
    assert.equal(healthHttp.extra?.zero_log, false);
    assert.equal(healthHttp.extra?.files_changed, null);
    assert.equal(healthHttp.extra?.ipc_mode, 'http');

    // Mixed unix + http active backends
    const mixedSnap = makeSnapshot({
      backends: [makeBackend({ id: 'u0', kind: 'unix' }), makeBackend({ id: 'h0', kind: 'http' })],
    });
    assert.equal(adapter.buildServiceDescriptor(mixedSnap).metadata.ipcMode, 'mixed');

    // Backend failing witness with files_changed -> files_changed: true
    const filesChangedSnap = makeSnapshot({
      backends: [makeBackend({ healthy: false, executionWitness: false, witnessDigest: null, lastError: 'files_changed' })],
    });
    assert.equal(adapter.formatHealthPayload(filesChangedSnap).extra?.files_changed, true);
    assert.equal(adapter.buildServiceDescriptor(filesChangedSnap).metadata.ipcMode, 'none');

    // serve.config.zeroLog: false overrides descriptor and health zero_log to false
    const handler = adapter.createHttpHandler(makeFakeServe(() => makeSnapshot(), false));
    const healthRes = await callHandler(handler, { path: '/health', host: '127.0.0.1:8080' });
    assert.equal(healthRes.status, 200);
    assert.equal(JSON.parse(healthRes.text).extra.zero_log, false);
    assert.equal(JSON.parse(healthRes.text).extra.files_changed, false);
  });

  it('rejects duplicate Host headers unconditionally even on non-loopback sockets without allowedHosts', () => {
    const dupNonLoopback = {
      socket: { localAddress: '10.0.0.5' },
      headers: { host: 'a.example' },
      rawHeaders: ['Host', 'a.example', 'Host', 'b.example'],
    } as unknown as http.IncomingMessage;
    assert.equal(isHostAllowedForRequest(dupNonLoopback), false);

    const singleNonLoopback = {
      socket: { localAddress: '10.0.0.5' },
      headers: { host: 'a.example' },
      rawHeaders: ['Host', 'a.example'],
    } as unknown as http.IncomingMessage;
    assert.equal(isHostAllowedForRequest(singleNonLoopback), true);
  });
});

describe('Package modularity and hygiene invariants', () => {
  it('keeps every src/*.ts file <= 250 LOC with zero console.* calls', async () => {
    const srcDir = join(PACKAGE_ROOT, 'src');
    const files = (await readdir(srcDir)).filter((f) => f.endsWith('.ts'));
    for (const file of files) {
      const text = await readFile(join(srcDir, file), 'utf8');
      const lines = text.trimEnd().split('\n').length;
      assert.ok(lines <= 250, `${file} exceeds 250 LOC (${lines})`);
      if (file === 'forge-adapter-types.ts') {
        assert.ok(lines <= 220, `${file} exceeds 220 LOC (${lines})`);
      }
      if (file === 'http-guard.ts') {
        assert.ok(lines <= 150, `${file} exceeds 150 LOC (${lines})`);
      }
      assert.equal(/\bconsole\./.test(text), false, `${file} must not call console.*`);
    }
  });
});
