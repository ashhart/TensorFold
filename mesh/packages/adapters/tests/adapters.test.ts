import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdir, readFile } from 'node:fs/promises';
import * as http from 'node:http';
import { dirname, join } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  ZERO_TOPK_HEX,
  ZeroLogLogger,
  generateE2eKeyPair,
  generateWitnessKeyPair,
  signEngineE2eKeyAnnouncement,
  type TensorFoldCapabilities,
} from '@tensorfold/core';
import {
  PRIVACY_BOUNDARY_STATEMENT,
  TensorFoldServe,
  type PoolSnapshot,
} from '@tensorfold/serve';
import { formatSwarmMagnet, type SwarmManifest } from '@tensorfold/swarm';
import {
  AdapterRegistry,
  AdapterValidationError,
  AkashAdapter,
  AkashSdlValidationError,
  AntseedAdapter,
  ChutesAdapter,
  GonkaAdapter,
  MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN,
  OpenAiCompatAdapter,
  PROMETHEUS_CONTENT_TYPE,
  createDefaultAdapterRegistry,
  createGonkaWitnessReceiptJson,
  generateAkashSdl,
  normalizeDeterministicRequest,
  verifyGonkaWitnessHeaders,
  type AdapterHttpHandler,
  type AkashSdlSpec,
} from '../src/index.js';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const PACKAGE_ROOT = join(THIS_DIR, '..', '..');

function makePoolSnapshot(overrides: Partial<PoolSnapshot> = {}): PoolSnapshot {
  const defaultBackends = [
    {
      id: 'gpu-cuda-0',
      kind: 'unix' as const,
      backend: 'cuda' as const,
      models: ['tensorfold/qwen-32b', 'tensorfold/llama-70b'],
      healthy: true,
      stageState: 'active' as const,
      mode: 'full' as const,
      inflight: 3,
      maxInflight: 16,
      latencyMs: 14.5,
      witnessDigest: 'a'.repeat(64),
      confidential: true,
      executionWitness: true,
      e2eV4: true,
      e2eV4KeyExchange: true,
      tfActV1: true,
    },
    {
      id: 'gpu-vulkan-1',
      kind: 'unix' as const,
      backend: 'vulkan_tf' as const,
      models: ['tensorfold/qwen-32b'],
      healthy: false,
      stageState: 'active' as const,
      mode: 'full' as const,
      inflight: 0,
      maxInflight: 8,
      latencyMs: null,
      witnessDigest: null,
      confidential: false,
      executionWitness: false,
      e2eV4: false,
      e2eV4KeyExchange: false,
      tfActV1: false,
    },
  ];
  return {
    stageState: 'active',
    headerStageState: 'STAGE_ACTIVE',
    activeBackends: 1,
    totalBackends: defaultBackends.length,
    totalInflight: 3,
    backends: defaultBackends,
    ...overrides,
  };
}

function makeSwarmManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: 'tensorfold/qwen-32b',
    modelCommitSha: '1'.repeat(40),
    totalLayers: 64,
    dModel: 5120,
    createdAtMs: 1_700_000_000_000,
    stages: [
      {
        stageIndex: 0,
        startLayer: 0,
        endLayer: 31,
        minVramMib: 16384,
        preferredBackends: ['cuda', 'mlx_tf'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: '2'.repeat(64),
      },
      {
        stageIndex: 1,
        startLayer: 32,
        endLayer: 63,
        minVramMib: 16384,
        preferredBackends: ['vulkan_tf', 'cuda'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: '3'.repeat(64),
      },
    ],
  };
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

async function httpGet(url: string): Promise<{ status: number; headers: http.IncomingHttpHeaders; text: string }> {
  return new Promise((resolve, reject) => {
    const req = http.get(url, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (c) => chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c)));
      res.on('end', () => {
        resolve({
          status: res.statusCode ?? 0,
          headers: res.headers,
          text: Buffer.concat(chunks).toString('utf8'),
        });
      });
    });
    req.on('error', reject);
  });
}

describe('AdapterRegistry', () => {
  it('registers all five default marketplace adapters and supports lookup/list', () => {
    const registry = createDefaultAdapterRegistry();
    const names = registry.list().map((a) => a.name);
    assert.deepEqual(names, ['chutes', 'akash', 'gonka', 'antseed', 'openai-compat']);
    for (const name of names) {
      assert.equal(registry.has(name), true);
      assert.equal(registry.get(name)?.name, name);
    }
    assert.equal(registry.has('unknown'), false);
    assert.equal(registry.get('unknown'), undefined);
  });

  it('rejects duplicate adapter registration fail-closed', () => {
    const registry = new AdapterRegistry();
    registry.register(new ChutesAdapter());
    assert.throws(
      () => registry.register(new ChutesAdapter()),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'DuplicateAdapter',
    );
  });
});

describe('ChutesAdapter', () => {
  it('builds Chutes descriptor with backend families, models, and swarm magnet URIs', () => {
    const adapter = new ChutesAdapter({ chuteName: 'tf-chute-test', minVramGb: 48, concurrency: 32 });
    const manifest = makeSwarmManifest();
    const desc = adapter.buildServiceDescriptor(makePoolSnapshot(), [manifest]);
    assert.equal(desc.network, 'chutes');
    assert.equal(desc.engine, 'tensorfold');
    assert.deepEqual(desc.backends, ['cuda']);
    assert.deepEqual(desc.models, ['tensorfold/llama-70b', 'tensorfold/qwen-32b']);
    assert.equal(desc.healthyBackends, 1);
    assert.equal(desc.e2eSupported, true);
    assert.equal(desc.witnessSupported, true);
    assert.equal(desc.privacyBoundary, PRIVACY_BOUNDARY_STATEMENT);
    assert.deepEqual(desc.swarmManifestUris, [formatSwarmMagnet(manifest)]);
    assert.deepEqual(desc.metadata.backendFamilies, ['cuda', 'vulkan_tf', 'mlx_tf']);
    assert.equal(desc.metadata.zeroLog, true);
    assert.equal(desc.metadata.witnessVerification, true);
  });

  it('emits zero-PII Prometheus metrics without IPs, hostnames, or client identifiers', () => {
    const adapter = new ChutesAdapter();
    const metrics = adapter.formatPrometheusMetrics(makePoolSnapshot({ headerStageState: 'STAGE_DRAINING', stageState: 'draining' }));
    assert.match(metrics, /tensorfold_mesh_backends_total 2\n/);
    assert.match(metrics, /tensorfold_mesh_backends_healthy 1\n/);
    assert.match(metrics, /tensorfold_mesh_inflight_requests 3\n/);
    assert.match(metrics, /tensorfold_mesh_stage_draining 1\n/);
    assert.match(metrics, /tensorfold_mesh_models_served 2\n/);
    assert.doesNotMatch(metrics, /127\.0\.0\.1|localhost|\b(?:\d{1,3}\.){3}\d{1,3}\b|gpu-cuda-0|unix|socket/i);
  });

  it('attaches Chutes headers and rejects CRLF header injection fail-closed', () => {
    const adapter = new ChutesAdapter();
    const headers = adapter.buildResponseHeaders({
      backend: 'cuda',
      witnessDigestHex: 'f'.repeat(64),
      stageState: 'STAGE_ACTIVE',
    });
    assert.equal(headers['X-Chutes-Engine'], 'tensorfold');
    assert.equal(headers['X-TensorFold-Backend'], 'cuda');
    assert.equal(headers['X-TensorFold-Witness-Digest'], 'f'.repeat(64));
    assert.equal(headers['X-TensorFold-Stage-State'], 'STAGE_ACTIVE');

    assert.throws(
      () => adapter.buildResponseHeaders({ backend: 'cuda\r\nX-Injected: pwn' }),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'ControlCharInHeader',
    );
    assert.throws(
      () => adapter.buildResponseHeaders({ witnessDigestHex: `${'a'.repeat(63)}\n` }),
      (err: unknown) => err instanceof AdapterValidationError,
    );
  });
});

describe('AkashAdapter and generateAkashSdl', () => {
  it('generates deterministic SDL v2.0 for cuda and vulkan_tf with strict privacy env', () => {
    const adapter = new AkashAdapter();
    const cudaSpec = makeValidAkashSpec({ backend: 'cuda' });
    const cudaSdl1 = adapter.generateSdl(cudaSpec);
    const cudaSdl2 = generateAkashSdl(cudaSpec);
    assert.equal(cudaSdl1, cudaSdl2);
    assert.match(cudaSdl1, /version: "2\.0"/);
    assert.match(cudaSdl1, /TENSORFOLD_ZERO_LOG=1/);
    assert.match(cudaSdl1, /TENSORFOLD_PRIVACY_MODE=strict/);
    assert.match(cudaSdl1, new RegExp(`TENSORFOLD_MODEL_COMMIT=${cudaSpec.modelCommitSha}`));
    assert.match(cudaSdl1, new RegExp(`TENSORFOLD_BINARY_SHA256=${cudaSpec.binarySha256}`));
    assert.match(cudaSdl1, /vendor:\n\s+nvidia:/);
    assert.match(cudaSdl1, /CUDA_CACHE_DISABLE=1/);

    const vulkanSdl = generateAkashSdl(
      makeValidAkashSpec({
        backend: 'vulkan_tf',
        image: `ghcr.io/tensorfold/tensorfold-vulkan@sha256:${'c'.repeat(64)}`,
        gpuUnits: 2,
        port: 8443,
      }),
    );
    assert.match(vulkanSdl, /TENSORFOLD_BACKEND=vulkan_tf/);
    assert.match(vulkanSdl, /vendor:\n\s+amd:/);
    assert.match(vulkanSdl, /MESA_SHADER_CACHE_DISABLE=true/);
    assert.match(vulkanSdl, /units: 2/);
    assert.match(vulkanSdl, /port: 8443/);
  });

  it('rejects unpinned commits, mutable image tags, invalid hashes, YAML injection, and bad resources', () => {
    const badCases: Array<[string, Partial<AkashSdlSpec>]> = [
      ['mutable main commit', { modelCommitSha: 'main' }],
      ['mutable latest commit', { modelCommitSha: 'latest' }],
      ['uppercase commit sha', { modelCommitSha: 'A'.repeat(40) }],
      ['mutable :latest image', { image: 'ghcr.io/tensorfold/tensorfold-cuda:latest' }],
      ['tag plus digest image', { image: `ghcr.io/tensorfold/tensorfold-cuda:latest@sha256:${'a'.repeat(64)}` }],
      ['short binary sha256', { binarySha256: 'a'.repeat(32) }],
      ['uppercase binary sha256', { binarySha256: 'A'.repeat(64) }],
      ['YAML newline injection in modelRepo', { modelRepo: 'org/repo\n      - EVIL=1' }],
      ['shell metachar in modelRepo', { modelRepo: 'org/repo$(whoami)' }],
      ['path traversal in modelRepo', { modelRepo: 'org/../evil' }],
      ['invalid backend', { backend: 'mlx_tf' as AkashSdlSpec['backend'] }],
      ['zero gpuUnits', { gpuUnits: 0 }],
      ['excessive gpuUnits', { gpuUnits: 9 }],
      ['fractional gpuUnits', { gpuUnits: 1.5 }],
      ['zero cpuUnits', { cpuUnits: 0 }],
      ['invalid memoryGi', { memoryGi: 0 }],
      ['invalid storageGi', { storageGi: -10 }],
      ['invalid port', { port: 70000 }],
      ['YAML newline injection in gpuModels', { gpuModels: ['h100\n  evil: true'] }],
    ];
    for (const [label, patch] of badCases) {
      assert.throws(
        () => generateAkashSdl(makeValidAkashSpec(patch)),
        (err: unknown) => err instanceof AkashSdlValidationError,
        `Expected AkashSdlValidationError for case: ${label}`,
      );
    }
  });
});

describe('GonkaAdapter', () => {
  it('normalizes OpenAI requests deterministically, rejects prototype pollution, and preserves E2EE envelopes', () => {
    const adapter = new GonkaAdapter({ defaultSeed: 42 });
    const input: Record<string, unknown> = {
      model: 'tensorfold/qwen-32b',
      messages: [{ role: 'user', content: 'hi' }],
      temperature: 0.9,
      top_p: 0.85,
    };
    const normalized = adapter.normalizeDeterministicRequest(input);
    assert.equal(normalized.temperature, 0);
    assert.equal(normalized.top_p, 1);
    assert.equal(normalized.seed, 42);
    assert.equal(input.temperature, 0.9);

    const explicitSeed = normalizeDeterministicRequest({ model: 'm', seed: 1337, temperature: 0.5 });
    assert.equal(explicitSeed.seed, 1337);
    assert.equal(explicitSeed.temperature, 0);
    assert.equal(explicitSeed.top_p, 1);

    assert.throws(
      () => normalizeDeterministicRequest({ model: 'm', seed: -1 }),
      (err: unknown) => err instanceof AdapterValidationError,
    );
    assert.throws(
      () => normalizeDeterministicRequest({ model: 'm', seed: 3.14 }),
      (err: unknown) => err instanceof AdapterValidationError,
    );

    const polluted = JSON.parse('{"__proto__":{"admin":true},"model":"m"}') as Record<string, unknown>;
    assert.throws(
      () => normalizeDeterministicRequest(polluted),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'PrototypePollution',
    );
    assert.throws(
      () => normalizeDeterministicRequest({ model: 'm', nested: { constructor: {} } }),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'PrototypePollution',
    );
    assert.throws(
      () => normalizeDeterministicRequest({ model: 'm', prototype: {} }),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'PrototypePollution',
    );

    const e2eEnvelope: Record<string, unknown> = {
      e2e_v4: true,
      buyer_epk: '1'.repeat(64),
      ciphertext: 'AQIDBA==',
    };
    const preserved = adapter.normalizeDeterministicRequest(e2eEnvelope);
    assert.deepEqual(preserved, e2eEnvelope);
    assert.equal(Object.hasOwn(preserved, 'temperature'), false);
    assert.equal(Object.hasOwn(preserved, 'top_p'), false);
    assert.equal(Object.hasOwn(preserved, 'seed'), false);
  });

  it('attaches and verifies live P-256 witness receipt headers and rejects tampering', () => {
    const adapter = new GonkaAdapter();
    const signer = generateWitnessKeyPair();
    const responseBody = JSON.stringify({ id: 'cmpl-poc-1', choices: [{ text: 'deterministic' }] });
    const bodySha256 = createHash('sha256').update(responseBody).digest('hex');
    const witnessHex = 'd'.repeat(64);
    const receiptJson = createGonkaWitnessReceiptJson(signer, {
      witnessHex,
      bindingHex: bodySha256,
      promptTokens: 12,
      completionTokens: 24,
      topkLogitSha256: ZERO_TOPK_HEX,
      instanceHex: 'e'.repeat(32),
      epoch: 7,
    });
    const headers = adapter.buildResponseHeaders({
      backend: 'cuda',
      stageState: 'STAGE_ACTIVE',
      seed: 99,
      witnessDigestHex: witnessHex,
      witnessPubkeyHex: signer.publicKeyHex,
      witnessReceiptJson: receiptJson,
    });

    assert.equal(headers['X-Gonka-Engine'], 'tensorfold');
    assert.equal(headers['X-Gonka-Deterministic-Seed'], '99');
    assert.equal(headers['X-Gonka-Witness-Digest'], witnessHex);
    assert.equal(headers['X-Gonka-Witness-Pubkey'], signer.publicKeyHex);
    assert.ok(headers['X-Gonka-Witness-Receipt']);

    const verified = verifyGonkaWitnessHeaders(headers, bodySha256);
    assert.equal(verified.ok, true);
    if (verified.ok) {
      assert.equal(verified.witnessHex, witnessHex);
      assert.equal(verified.bindingHex, bodySha256);
      assert.equal(verified.pubkeyHex, signer.publicKeyHex);
    }

    const wrongBody = verifyGonkaWitnessHeaders(headers, '0'.repeat(64));
    assert.equal(wrongBody.ok, false);

    const parsed = JSON.parse(receiptJson) as Record<string, unknown>;
    parsed.completionTokens = 25;
    const tamperedReceipt = Buffer.from(JSON.stringify(parsed), 'utf8').toString('base64url');
    const tamperedResult = verifyGonkaWitnessHeaders({
      ...headers,
      'X-Gonka-Witness-Receipt': tamperedReceipt,
    });
    assert.equal(tamperedResult.ok, false);

    const otherKey = generateWitnessKeyPair();
    const wrongPubkey = verifyGonkaWitnessHeaders({
      ...headers,
      'X-Gonka-Witness-Pubkey': otherKey.publicKeyHex,
    });
    assert.equal(wrongPubkey.ok, false);

    assert.throws(
      () =>
        adapter.buildResponseHeaders({
          witnessReceiptJson: 'x'.repeat(MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN),
        }),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'ReceiptTooLarge',
    );
  });
});

describe('AntseedAdapter (clean-room HTTP/IPC)', () => {
  it('builds clean-room HTTP/IPC descriptor, maps stage states, and has zero @antseed dependencies', async () => {
    const adapter = new AntseedAdapter();
    const manifest = makeSwarmManifest();
    const desc = adapter.buildServiceDescriptor(makePoolSnapshot(), [manifest]);
    assert.equal(desc.network, 'antseed');
    assert.equal(desc.protocolVersion, 'http-ipc-bridge/v1');
    assert.equal(desc.metadata.protocol, 'http-ipc-bridge/v1');
    assert.equal(desc.metadata.e2eV4, true);
    assert.equal(desc.metadata.witnessP256, true);
    assert.deepEqual(desc.swarmManifestUris, [formatSwarmMagnet(manifest)]);

    assert.equal(adapter.mapStageStateToHttpStatus('STAGE_ACTIVE'), 200);
    assert.equal(adapter.mapStageStateToHttpStatus('STAGE_DRAINING'), 503);
    assert.equal(adapter.mapStageStateToHttpStatus('STAGE_PAUSED'), 503);

    const readyHdrs = adapter.buildResponseHeaders({
      backend: 'mlx_tf',
      stageState: 'STAGE_ACTIVE',
      witnessDigestHex: 'c'.repeat(64),
      e2eV4Active: true,
    });
    assert.equal(readyHdrs['X-TensorFold-Backend'], 'mlx_tf');
    assert.equal(readyHdrs['X-TensorFold-Stage-State'], 'ready');
    assert.equal(readyHdrs['X-TensorFold-Witness-Digest'], 'c'.repeat(64));
    assert.equal(readyHdrs['X-TensorFold-E2E-V4'], 'active');
    assert.equal(readyHdrs['X-TensorFold-Capabilities-Version'], '1');

    const drainingHdrs = adapter.buildResponseHeaders({ stageState: 'STAGE_DRAINING' });
    assert.equal(drainingHdrs['X-TensorFold-Stage-State'], 'draining');
    const pausedHdrs = adapter.buildResponseHeaders({ stageState: 'STAGE_PAUSED' });
    assert.equal(pausedHdrs['X-TensorFold-Stage-State'], 'paused');

    const pkgJson = await readFile(join(PACKAGE_ROOT, 'package.json'), 'utf8');
    assert.equal(pkgJson.includes('@antseed'), false, 'package.json must have zero @antseed dependencies');
    const srcFiles = (await readdir(join(PACKAGE_ROOT, 'src'))).filter((f) => f.endsWith('.ts'));
    for (const file of srcFiles) {
      const content = await readFile(join(PACKAGE_ROOT, 'src', file), 'utf8');
      assert.equal(content.includes('@antseed'), false, `${file} must have zero @antseed imports`);
    }
  });
});

describe('OpenAiCompatAdapter', () => {
  it('supports venice, hyperbolic, and private-mesh presets with strict zero-log headers and OpenAI models list', () => {
    const venice = new OpenAiCompatAdapter({ preset: 'venice' });
    const hyperbolic = new OpenAiCompatAdapter({ preset: 'hyperbolic' });
    const privateMesh = new OpenAiCompatAdapter({ preset: 'private-mesh' });
    const defaultAdapter = new OpenAiCompatAdapter();

    assert.equal(venice.name, 'venice');
    assert.equal(hyperbolic.name, 'hyperbolic');
    assert.equal(privateMesh.name, 'private-mesh');
    assert.equal(defaultAdapter.name, 'openai-compat');
    assert.equal(defaultAdapter.preset, 'private-mesh');

    assert.throws(
      () => new OpenAiCompatAdapter({ preset: 'unknown' as 'venice' }),
      (err: unknown) => err instanceof AdapterValidationError && err.code === 'InvalidPreset',
    );

    const headers = venice.buildResponseHeaders({
      backend: 'cuda',
      stageState: 'STAGE_ACTIVE',
      witnessDigestHex: '9'.repeat(64),
      e2eV4Active: true,
    });
    assert.equal(headers['Cache-Control'], 'no-store');
    assert.equal(headers.Pragma, 'no-cache');
    assert.equal(headers['X-TensorFold-Zero-Log'], '1');
    assert.equal(headers['X-Content-Type-Options'], 'nosniff');
    assert.equal(headers['X-TensorFold-E2E-V4'], 'active');
    assert.equal(headers['X-TensorFold-Witness-Digest'], '9'.repeat(64));

    const list = hyperbolic.formatModelsList(makePoolSnapshot());
    assert.equal(list.object, 'list');
    assert.deepEqual(list.data, [
      { id: 'tensorfold/llama-70b', object: 'model', created: 0, owned_by: 'tensorfold' },
      { id: 'tensorfold/qwen-32b', object: 'model', created: 0, owned_by: 'tensorfold' },
    ]);
  });
});

describe('Live HTTP integration with TensorFoldServe', () => {
  it('serves all adapter HTTP routes cleanly in active and draining compute-window states', async () => {
    const witnessKey = generateWitnessKeyPair();
    const e2eKey = generateE2eKeyPair();
    const witnessDigest = 'a'.repeat(64);
    const instanceHex = 'b'.repeat(32);
    const modelId = 'tensorfold/qwen-32b';

    const caps: TensorFoldCapabilities = {
      backend: 'cuda',
      max_parallel: 8,
      context_tokens: 32768,
      thinking_supported: true,
      session_kv_cache: true,
      confidential: true,
      execution_witness: true,
      e2e_v4: true,
      e2e_v4_key_exchange: true,
      tf_act_v1: true,
      tf_act_v1_codec: true,
      free_mem_mib: 24576,
      device: 'mock-cuda-0',
      version: '0.1.0',
    };
    const e2eAnn = signEngineE2eKeyAnnouncement(witnessKey, {
      e2e_pubkey: e2eKey.publicKeyHex,
      witness: witnessDigest,
      instance: instanceHex,
      epoch: 1,
      expires_at: Math.floor(Date.now() / 1000) + 86400,
    });

    const mockWorker = http.createServer((req, res) => {
      const url = new URL(req.url ?? '/', 'http://mock.local');
      if (req.method === 'GET' && url.pathname === '/v1/capabilities') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(caps));
        return;
      }
      if (req.method === 'GET' && url.pathname === '/v1/execution/witness') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({
            schema: 1,
            state: 'known',
            confidential: true,
            witness: witnessDigest,
            content: 'c'.repeat(64),
            instance: instanceHex,
            epoch: 1,
            path: 'qwen-32b/cuda/tp1/q4/text',
            signing_pubkey: witnessKey.publicKeyHex,
            files_changed: false,
          }),
        );
        return;
      }
      if (req.method === 'GET' && url.pathname === '/v1/e2e/key') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(e2eAnn));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => mockWorker.listen(0, '127.0.0.1', resolve));
    const workerAddr = mockWorker.address();
    if (!workerAddr || typeof workerAddr === 'string') {
      throw new Error('Expected TCP worker address');
    }
    const workerUrl = `http://127.0.0.1:${workerAddr.port}`;

    const logLines: string[] = [];
    let currentNowMs = Date.UTC(2026, 5, 1, 12, 0, 0);
    const serve = new TensorFoldServe({
      now: () => currentNowMs,
      logger: new ZeroLogLogger({ service: 'tensorfold-adapters-test', sink: (line) => logLines.push(line) }),
      config: {
        host: '127.0.0.1',
        port: 0,
        allowUnauthenticated: true,
        computeWindows: [
          {
            days: [0, 1, 2, 3, 4, 5, 6],
            start: '00:00',
            end: '23:00',
            mode: 'full',
            timezone: 'utc',
            drainLeadSeconds: 120,
          },
        ],
        backends: [
          {
            id: 'cuda-worker-1',
            kind: 'http',
            baseUrl: workerUrl,
            allowPrivateAddresses: true,
            models: [modelId],
          },
        ],
      },
    });

    await serve.start();

    const registry = createDefaultAdapterRegistry();
    const handlers: AdapterHttpHandler[] = registry
      .list()
      .map((a) => a.createHttpHandler?.(serve))
      .filter((h): h is AdapterHttpHandler => h !== undefined);

    const adapterServer = http.createServer((req, res) => {
      void (async () => {
        for (const handler of handlers) {
          if (await handler(req, res)) return;
        }
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'not_found' }));
      })();
    });

    await new Promise<void>((resolve) => adapterServer.listen(0, '127.0.0.1', resolve));
    const adapterAddr = adapterServer.address();
    if (!adapterAddr || typeof adapterAddr === 'string') {
      throw new Error('Expected TCP adapter address');
    }
    const base = `http://127.0.0.1:${adapterAddr.port}`;

    try {
      const metricsRes = await httpGet(`${base}/metrics`);
      assert.equal(metricsRes.status, 200);
      assert.equal(metricsRes.headers['content-type'], PROMETHEUS_CONTENT_TYPE);
      assert.match(metricsRes.text, /tensorfold_mesh_backends_healthy 1\n/);
      assert.match(metricsRes.text, /tensorfold_mesh_stage_draining 0\n/);
      assert.doesNotMatch(metricsRes.text, /127\.0\.0\.1|cuda-worker-1/);

      const chutesHealth = await httpGet(`${base}/health`);
      assert.equal(chutesHealth.status, 200);
      assert.equal(chutesHealth.headers['x-chutes-engine'], 'tensorfold');
      assert.equal(JSON.parse(chutesHealth.text).status, 'ok');

      const chutesDesc = await httpGet(`${base}/v1/adapter/chutes/descriptor`);
      assert.equal(chutesDesc.status, 200);
      assert.equal(JSON.parse(chutesDesc.text).network, 'chutes');

      const akashDesc = await httpGet(`${base}/v1/adapter/akash/descriptor`);
      assert.equal(akashDesc.status, 200);
      assert.equal(JSON.parse(akashDesc.text).network, 'akash');

      const akashReady = await httpGet(`${base}/healthz/akash`);
      assert.equal(akashReady.status, 200);
      assert.equal(akashReady.headers['x-akash-engine'], 'tensorfold');
      assert.equal(JSON.parse(akashReady.text).status, 'ok');

      const antseedDesc = await httpGet(`${base}/v1/adapter/antseed/descriptor`);
      assert.equal(antseedDesc.status, 200);
      assert.equal(JSON.parse(antseedDesc.text).protocolVersion, 'http-ipc-bridge/v1');

      const antseedReady = await httpGet(`${base}/v1/adapter/antseed/status`);
      assert.equal(antseedReady.status, 200);
      assert.equal(antseedReady.headers['x-tensorfold-stage-state'], 'ready');
      assert.equal(antseedReady.headers['x-tensorfold-capabilities-version'], '1');
      assert.equal(JSON.parse(antseedReady.text).status, 'ready');

      const gonkaDesc = await httpGet(`${base}/v1/adapter/gonka/descriptor`);
      assert.equal(gonkaDesc.status, 200);
      assert.equal(JSON.parse(gonkaDesc.text).network, 'gonka');

      const gonkaWitness = await httpGet(`${base}/v1/adapter/gonka/witness`);
      assert.equal(gonkaWitness.status, 200);
      assert.equal(gonkaWitness.headers['x-gonka-engine'], 'tensorfold');
      assert.equal(gonkaWitness.headers['x-gonka-witness-digest'], witnessDigest);
      assert.equal(gonkaWitness.headers['x-gonka-witness-pubkey'], witnessKey.publicKeyHex);
      const witnessBody = JSON.parse(gonkaWitness.text) as Record<string, unknown>;
      assert.equal(witnessBody.witness, witnessDigest);
      assert.equal(witnessBody.files_changed, false);

      const gonkaBadModel = await httpGet(`${base}/v1/adapter/gonka/witness?model=../../etc/passwd`);
      assert.equal(gonkaBadModel.status, 400);

      const openaiDesc = await httpGet(`${base}/v1/adapter/openai/descriptor`);
      assert.equal(openaiDesc.status, 200);
      assert.equal(JSON.parse(openaiDesc.text).network, 'openai-compat');

      const openaiModels = await httpGet(`${base}/v1/adapter/openai/models`);
      assert.equal(openaiModels.status, 200);
      assert.equal(openaiModels.headers['cache-control'], 'no-store');
      assert.equal(openaiModels.headers.pragma, 'no-cache');
      assert.equal(openaiModels.headers['x-tensorfold-zero-log'], '1');
      assert.deepEqual(JSON.parse(openaiModels.text), {
        object: 'list',
        data: [{ id: modelId, object: 'model', created: 0, owned_by: 'tensorfold' }],
      });

      const unknownRes = await httpGet(`${base}/v1/adapter/nonexistent`);
      assert.equal(unknownRes.status, 404);

      currentNowMs = Date.UTC(2026, 5, 1, 22, 59, 0);

      const chutesHealthDraining = await httpGet(`${base}/health`);
      assert.equal(chutesHealthDraining.status, 503);
      assert.equal(JSON.parse(chutesHealthDraining.text).status, 'draining');

      const akashDraining = await httpGet(`${base}/healthz/akash`);
      assert.equal(akashDraining.status, 503);
      assert.equal(JSON.parse(akashDraining.text).status, 'draining');

      const antseedDraining = await httpGet(`${base}/v1/adapter/antseed/status`);
      assert.equal(antseedDraining.status, 503);
      assert.equal(antseedDraining.headers['retry-after'], '5');
      assert.equal(antseedDraining.headers['x-tensorfold-stage-state'], 'draining');
      assert.equal(JSON.parse(antseedDraining.text).error, 'STAGE_DRAINING');

      const gonkaWitnessDraining = await httpGet(`${base}/v1/adapter/gonka/witness`);
      assert.equal(gonkaWitnessDraining.status, 503);

      const metricsDraining = await httpGet(`${base}/metrics`);
      assert.equal(metricsDraining.status, 200);
      assert.match(metricsDraining.text, /tensorfold_mesh_stage_draining 1\n/);

      assert.ok(logLines.length > 0);
      for (const line of logLines) {
        assert.doesNotMatch(line, /127\.0\.0\.1/);
      }
    } finally {
      e2eKey.zeroize();
      await new Promise<void>((resolve) => adapterServer.close(() => resolve()));
      await serve.stop();
      await new Promise<void>((resolve) => mockWorker.close(() => resolve()));
    }
  });
});
