import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { mkdtemp, rm, stat } from 'node:fs/promises';
import * as http from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  BlockedAddressError,
  TF_ACT_DTYPE,
  TensorFoldEngineClient,
  ZERO_TOPK_HEX,
  ZeroLogLogger,
  decodeActivationFrame,
  dequantizeFramePayload,
  deriveResponseSessionKey,
  encodeActivationFrame,
  encodeBf16,
  generateE2eKeyPair,
  generateWitnessKeyPair,
  hashEmittedTokens,
  hashTopkLogits,
  openRequest,
  openResponse,
  quantizeInt8Blk64,
  sealRequest,
  sealResponse,
  signEngineE2eKeyAnnouncement,
  signWitnessReceipt,
  verifyEngineE2eKeyAnnouncement,
} from '../../packages/core/dist/src/index.js';

import {
  BoundedNonceCache,
  ObliviousRelayError,
  PiiVaultError,
  PiiVaultSession,
  createBlindedVoucherRequest,
  generateRelayKeyPair,
  generateVoucherIssuerKeys,
  openHop1Envelope,
  openHop2Envelope,
  openRelayReply,
  sealRelayReply,
  signBlindedVoucher,
  solveChallenge,
  unblindVoucherSignature,
  wrapTwoHopEnvelope,
} from '../../packages/privacy/dist/src/index.js';

import {
  DEFAULT_ECO_MEM_MULTIPLIER,
  HttpStageTransport,
  SwarmPeerDirectory,
  SwarmPipelineCoordinator,
  SwarmPipelineError,
  SwarmRouter,
  computeManifestHash,
  countActiveReplicasByStage,
  createReferenceStageExecutor,
  createSwarmChatBridge,
  createSwarmHopHandler,
  encodeSwarmHopHeaderJson,
  evaluateComputeWindows,
  formatSwarmMagnet,
  selectRarestStage,
  signPeerAdvertisement,
  validateSwarmManifest,
  verifyManifestMatchesMagnet,
} from '../../packages/swarm/dist/src/index.js';

import {
  ServeConfigError,
  TensorFoldServe,
  encodePowHeader,
  encodeVoucherHeader,
  toHeaderStageState,
} from '../../packages/serve/dist/src/index.js';

import {
  AkashSdlValidationError,
  AntseedAdapter,
  GonkaAdapter,
  OpenAiCompatAdapter,
  PROMETHEUS_CONTENT_TYPE,
  createDefaultAdapterRegistry,
  createGonkaWitnessReceiptJson,
  generateAkashSdl,
  normalizeDeterministicRequest,
  verifyGonkaWitnessHeaders,
} from '../../packages/adapters/dist/src/index.js';

const SWARM_D_MODEL = 64;
const SWARM_WITNESS_DIGEST = 'e'.repeat(64);
const SWARM_INSTANCE_HEX = 'd'.repeat(32);

function listenTcp(server) {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.removeListener('error', reject);
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        reject(new Error('Expected TCP address'));
        return;
      }
      resolve({ port: addr.port, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function closeServer(server) {
  if (!server) return Promise.resolve();
  return new Promise((resolve) => {
    server.closeAllConnections?.();
    server.close(() => resolve());
  });
}

function readReqBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function httpRequest({ url, socketPath, path, method = 'GET', headers = {}, body, lookup, timeoutMs = 5000 }) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const finishResolve = (val) => {
      if (settled) return;
      settled = true;
      resolve(val);
    };
    const finishReject = (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    };

    const reqHeaders = { connection: 'close', ...headers };
    let bodyBuf;
    if (body !== undefined) {
      bodyBuf = Buffer.isBuffer(body)
        ? body
        : body instanceof Uint8Array
          ? Buffer.from(body.buffer, body.byteOffset, body.byteLength)
          : Buffer.from(String(body), 'utf8');
      reqHeaders['content-length'] = String(bodyBuf.byteLength);
    }

    let options;
    if (socketPath) {
      options = {
        socketPath,
        path: path ?? '/',
        method,
        headers: reqHeaders,
        agent: false,
      };
    } else {
      const parsed = new URL(url);
      options = {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || undefined,
        path: `${parsed.pathname}${parsed.search}`,
        method,
        headers: reqHeaders,
        agent: false,
        ...(lookup ? { lookup } : {}),
      };
    }

    const req = http.request(options, (res) => {
      const chunks = [];
      res.on('data', (chunk) => chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)));
      res.on('error', finishReject);
      res.on('aborted', () => finishReject(new Error('HTTP response aborted')));
      res.on('end', () => {
        const rawBody = Buffer.concat(chunks);
        finishResolve({
          status: res.statusCode ?? 0,
          headers: res.headers,
          body: rawBody,
          text: rawBody.toString('utf8'),
        });
      });
    });
    req.setTimeout(timeoutMs, () => {
      const err = new Error(`HTTP request timed out after ${timeoutMs}ms`);
      req.destroy(err);
      finishReject(err);
    });
    req.on('error', finishReject);
    if (bodyBuf) req.write(bodyBuf);
    req.end();
  });
}

function makeInitialActivations(seqLen, dModel = SWARM_D_MODEL) {
  const arr = new Float32Array(seqLen * dModel);
  for (let i = 0; i < arr.length; i++) {
    arr[i] = Math.fround(Math.sin(i * 0.13 + 0.5) * 0.75);
  }
  return arr;
}

function createThreeStageManifest(modelId = 'Qwen/Qwen3-235B-A22B') {
  const manifest = {
    version: 1,
    modelId,
    modelCommitSha: 'a'.repeat(40),
    totalLayers: 96,
    dModel: SWARM_D_MODEL,
    createdAtMs: 1_765_000_000_000,
    stages: [
      {
        stageIndex: 0,
        startLayer: 0,
        endLayer: 31,
        minVramMib: 24_000,
        preferredBackends: ['cuda'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: '1'.repeat(64),
      },
      {
        stageIndex: 1,
        startLayer: 32,
        endLayer: 63,
        minVramMib: 48_000,
        preferredBackends: ['mlx_tf', 'cuda'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: '2'.repeat(64),
      },
      {
        stageIndex: 2,
        startLayer: 64,
        endLayer: 95,
        minVramMib: 24_000,
        preferredBackends: ['vulkan_tf'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: '3'.repeat(64),
      },
    ],
  };
  validateSwarmManifest(manifest);
  return manifest;
}

async function startMockEngineServer({
  backend,
  model,
  witnessKey = generateWitnessKeyPair(),
  e2eKey = generateE2eKeyPair(),
  witnessDigest = 'a'.repeat(64),
  instanceHex = 'b'.repeat(32),
  contentDigest = 'c'.repeat(64),
  expiresAt = Math.floor(Date.now() / 1000) + 3600,
  onInference,
}) {
  const e2eAnnouncement = signEngineE2eKeyAnnouncement(witnessKey, {
    e2e_pubkey: e2eKey.publicKeyHex,
    witness: witnessDigest,
    instance: instanceHex,
    epoch: 1,
    expires_at: expiresAt,
  });

  const capabilities = {
    backend,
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
    free_mem_mib: 32_768,
    device: `mock-${backend}-node`,
    version: '0.1.0-e2e',
  };

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://mock-engine.local');
    if (req.method === 'GET' && url.pathname === '/v1/capabilities') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(capabilities));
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
          content: contentDigest,
          instance: instanceHex,
          epoch: 1,
          path: `${model.replace(/\//g, '_')}/${backend}/tp1/q4/text`,
          signing_pubkey: witnessKey.publicKeyHex,
          files_changed: false,
        }),
      );
      return;
    }
    if (req.method === 'GET' && url.pathname === '/v1/e2e/key') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(e2eAnnouncement));
      return;
    }
    if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
      const body = await readReqBody(req);
      if (onInference) {
        await onInference(req, body, res);
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json; charset=utf-8' });
      res.end(
        JSON.stringify({
          id: 'chatcmpl-e2e-ok',
          object: 'chat.completion',
          model,
          choices: [{ index: 0, message: { role: 'assistant', content: 'verified-response' }, finish_reason: 'stop' }],
        }),
      );
      return;
    }
    res.writeHead(404).end();
  });

  const { port, url } = await listenTcp(server);
  return {
    server,
    port,
    url,
    witnessKey,
    e2eKey,
    witnessDigest,
    instanceHex,
    e2eAnnouncement,
    async close() {
      e2eKey.zeroize();
      await closeServer(server);
    },
  };
}

function createStageWorkerState({
  peerId,
  stageIndex,
  backend,
  region,
  rttMs,
  tokensPerSec,
  stageState = 'active',
  freeMemMib = 98_304,
  ecoMode = false,
  cheatOutput = false,
  promptTokens = 2,
  tokenSchedule = null,
}) {
  const keyPair = generateWitnessKeyPair();
  return {
    keyPair,
    receivedPosOffsets: [],
    receivedDtypes: [],
    hits: 0,
    cheatOutput,
    promptTokens,
    tokenSchedule,
    onBeforeHop: null,
    peer: {
      peerId,
      endpoint: '',
      backend,
      region,
      stageIndex,
      stageState,
      freeMemMib,
      ecoMode,
      rttMs,
      witnessVerified: true,
      signingPubkeyHex: keyPair.publicKeyHex,
      tokensPerSec,
      lastSeenMs: Date.now(),
    },
  };
}

async function startSwarmStageCluster(workersByRouteKey) {
  const server = http.createServer(async (req, res) => {
    const match = /^\/stage\/([a-z0-9-]+)\/v1\/swarm\/hop$/.exec(req.url ?? '');
    if (!match || req.method !== 'POST') {
      res.writeHead(404).end();
      return;
    }
    const worker = workersByRouteKey.get(match[1]);
    if (!worker) {
      res.writeHead(404).end();
      return;
    }
    const rawBody = await readReqBody(req);
    const decoded = decodeActivationFrame(new Uint8Array(rawBody.buffer, rawBody.byteOffset, rawBody.byteLength));
    worker.hits += 1;

    if (worker.onBeforeHop) {
      const override = worker.onBeforeHop(decoded, worker);
      if (override && override.status) {
        res.writeHead(override.status, override.headers ?? {}).end(override.body ?? '');
        return;
      }
    }

    worker.receivedPosOffsets.push(decoded.posOffset);
    worker.receivedDtypes.push(decoded.dtype);

    const input = dequantizeFramePayload(decoded);
    const out = new Float32Array(input.length);
    const stageGain = 1 + (worker.peer.stageIndex + 1) * 0.05;
    const posBias = (decoded.posOffset + 1) * 0.01;
    for (let i = 0; i < input.length; i++) {
      out[i] = worker.cheatOutput
        ? Math.fround(-input[i] * 4.5 + 3.0)
        : Math.fround(input[i] * stageGain + posBias);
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

    let emittedTokens;
    let topkLogits;
    if (worker.peer.stageIndex === 2) {
      if (worker.tokenSchedule) {
        emittedTokens = worker.tokenSchedule(decoded.posOffset, decoded.seqLen);
      } else {
        emittedTokens = Array.from({ length: decoded.seqLen }, (_, i) => `tok_${decoded.posOffset + i}`);
      }
      topkLogits = worker.cheatOutput
        ? [{ tokenId: 101, logit: -9.5 }, { tokenId: 202, logit: 8.7 }]
        : [{ tokenId: 101, logit: Math.fround(5.25 + posBias) }, { tokenId: 202, logit: 2.1 }];
    }

    const fields = {
      witnessHex: SWARM_WITNESS_DIGEST,
      bindingHex: Buffer.from(outDecoded.frameSha256).toString('hex'),
      promptTokens: worker.promptTokens,
      completionTokens: emittedTokens?.length ?? 0,
      topkLogitSha256: topkLogits ? hashTopkLogits([topkLogits]) : ZERO_TOPK_HEX,
      instanceHex: SWARM_INSTANCE_HEX,
      epoch: 7,
      ...(emittedTokens !== undefined ? { emittedTokensSha256: hashEmittedTokens(emittedTokens) } : {}),
    };
    const sigHex = signWitnessReceipt(worker.keyPair, fields);

    const headers = {
      'content-type': 'application/octet-stream',
      'content-length': String(outFrame.byteLength),
      'x-tf-witness-receipt': sigHex,
      'x-tf-witness-digest': SWARM_WITNESS_DIGEST,
      'x-tf-witness-instance': SWARM_INSTANCE_HEX,
      'x-tf-witness-epoch': '7',
      'x-tf-prompt-tokens': String(worker.promptTokens),
      'x-tf-completion-tokens': String(emittedTokens?.length ?? 0),
    };
    if (emittedTokens) headers['x-tf-emitted-tokens'] = encodeSwarmHopHeaderJson(emittedTokens);
    if (topkLogits) headers['x-tf-topk-logits'] = encodeSwarmHopHeaderJson(topkLogits);

    res.writeHead(200, headers).end(Buffer.from(outFrame));
  });

  const { port, url } = await listenTcp(server);
  for (const [routeKey, worker] of workersByRouteKey.entries()) {
    worker.peer = { ...worker.peer, endpoint: `${url}/stage/${routeKey}` };
  }
  return { server, port, url, close: () => closeServer(server) };
}

describe('Pillar 7: Cross-Package Full-Stack TensorFold Mesh E2E Suite', () => {
  it('Test 1: Full Privacy + Cross-Timezone Heterogeneous Swarm + Mid-Stream Failover + Witness + Shadow + Zero-Log', async (t) => {
    const MODEL_ID = 'Qwen/Qwen3-235B-A22B';
    const identityKey = generateWitnessKeyPair();
    const serverE2eKey = generateE2eKeyPair();
    const buyerE2eKey = generateE2eKeyPair();
    const hop1Keys = generateRelayKeyPair();
    const hop2Keys = generateRelayKeyPair();
    const issuerKeys = generateVoucherIssuerKeys(2048);
    const freeIssuerKeys = generateVoucherIssuerKeys(2048);
    const hop1NonceCache = new BoundedNonceCache({ maxEntries: 1000, ttlMs: 120_000 });
    const hop2NonceCache = new BoundedNonceCache({ maxEntries: 1000, ttlMs: 120_000 });
    const capturedLogs = [];
    const piiSession = new PiiVaultSession();
    const sessionTag = piiSession.placeholderTag;
    assert.match(sessionTag, /^[0-9a-f]{6}$/);

    const witnessDigest = createHash('sha256').update('tensorfold-e2e-v4-swarm-witness').digest('hex');
    const manifest = createThreeStageManifest(MODEL_ID);
    const magnet = formatSwarmMagnet(manifest);
    assert.equal(verifyManifestMatchesMagnet(manifest, magnet), true);

    // 3-stage cross-timezone heterogeneous swarm workers
    const londonCuda = createStageWorkerState({
      peerId: 'peer-london-cuda-rtx5090',
      stageIndex: 0,
      backend: 'cuda',
      region: 'eu-london',
      rttMs: 8,
      tokensPerSec: 160,
      promptTokens: 2,
    });
    const nyMlxPrimary = createStageWorkerState({
      peerId: 'peer-ny-mlx-macstudio-primary',
      stageIndex: 1,
      backend: 'mlx_tf',
      region: 'us-ny',
      rttMs: 65,
      tokensPerSec: 220,
      promptTokens: 2,
    });
    const zurichMlxBackup = createStageWorkerState({
      peerId: 'peer-zurich-mlx-macstudio-backup',
      stageIndex: 1,
      backend: 'mlx_tf',
      region: 'eu-zurich',
      rttMs: 18,
      tokensPerSec: 190,
      stageState: 'paused',
      promptTokens: 2,
    });
    const singaporeCudaShadow = createStageWorkerState({
      peerId: 'peer-singapore-cuda-shadow',
      stageIndex: 1,
      backend: 'cuda',
      region: 'ap-singapore',
      rttMs: 165,
      tokensPerSec: 100,
      promptTokens: 2,
    });

    // Stage 2 (Tokyo Vulkan RDNA4) emits redacted session-tagged placeholders split mid-bracket
    // alongside literal user text `[EMAIL_1]` which MUST pass through untouched!
    const outputTokenChunks = [
      'VELVET_COMET_REPLY_4471 literal [EMAIL_1] confirmed for [EM',
      `AIL_${sessionTag}_1] card [CA`,
      `RD_${sessionTag}_1] key [API_`,
      `KEY_${sessionTag}_1] via `,
      'heterogeneous ',
      'swarm.',
    ];
    const tokyoVulkan = createStageWorkerState({
      peerId: 'peer-tokyo-vulkan-rdna4',
      stageIndex: 2,
      backend: 'vulkan_tf',
      region: 'ap-tokyo',
      rttMs: 140,
      tokensPerSec: 120,
      promptTokens: 2,
      tokenSchedule: (posOffset, seqLen) => outputTokenChunks.slice(posOffset, posOffset + seqLen),
    });

    const workersByRoute = new Map([
      ['london-s0', londonCuda],
      ['ny-s1', nyMlxPrimary],
      ['zurich-s1', zurichMlxBackup],
      ['singapore-s1', singaporeCudaShadow],
      ['tokyo-s2', tokyoVulkan],
    ]);

    let cluster;
    let anchorEngine;
    let serve;
    let hop2Server;
    let hop1Server;
    let wrappedRelay;
    let sealedClientReq;

    try {
      cluster = await startSwarmStageCluster(workersByRoute);
      anchorEngine = await startMockEngineServer({
        backend: 'cuda',
        model: 'tensorfold/e2e-anchor',
        witnessKey: identityKey,
        e2eKey: serverE2eKey,
        witnessDigest,
      });

      const regionRttMap = {
        'eu-london->us-ny': 68,
        'eu-london->eu-zurich': 18,
        'eu-london->ap-singapore': 170,
        'us-ny->ap-tokyo': 145,
        'eu-zurich->ap-tokyo': 185,
        'ap-singapore->ap-tokyo': 72,
      };
      const router = new SwarmRouter({
        regionRttMs: (from, to) => regionRttMap[`${from}->${to}`] ?? (from === to ? 5 : 120),
      });
      for (const w of workersByRoute.values()) router.registerPeer(w.peer);
      // Warm up NY primary so it is deterministically selected first on Stage 1
      for (let i = 0; i < 8; i++) {
        router.recordHopOutcome(nyMlxPrimary.peer.peerId, { ok: true, hopMs: 12, tokensPerSec: 220 });
      }

      // Configure NY Stage 1 primary to crash (HTTP 500) on wave 1 (posOffset >= 2)
      // and bring Zurich Mac Studio backup online right as NY fails over!
      nyMlxPrimary.onBeforeHop = (decoded) => {
        if (decoded.posOffset >= 2) {
          router.updatePeerState(zurichMlxBackup.peer.peerId, { stageState: 'active' });
          return { status: 500, body: 'simulated_mid_stream_crash' };
        }
        return null;
      };

      const transport = new HttpStageTransport({ allowPrivateAddresses: true });
      let lastSwarmResult = null;
      let decryptedPromptSeenByServer = null;

      const logger = new ZeroLogLogger({
        service: 'tensorfold-e2e-full-mesh',
        minLevel: 'debug',
        onForbiddenKey: 'throw',
        sink: (line) => capturedLogs.push(line),
      });

      serve = new TensorFoldServe({
        logger,
        allowedHosts: ['worker.serve.test'],
        config: {
          host: '127.0.0.1',
          port: 0,
          e2ePassThrough: true,
          zeroLog: true,
          auth: {
            blindVouchers: {
              scopedKeys: [
                { tierId: 'pro-tier', epoch: 1, publicKey: issuerKeys.publicKey },
                { tierId: 'free-tier', epoch: 1, publicKey: freeIssuerKeys.publicKey },
              ],
              maxSpentEntries: 1000,
            },
            hashcash: {
              secret: randomBytes(32),
              difficultyBits: 8,
            },
          },
          backends: [
            {
              id: 'swarm-qwen-235b',
              kind: 'swarm',
              models: [MODEL_ID],
              backendHint: 'cuda',
              swarmManifest: manifest,
            },
            {
              id: 'e2e-anchor-cuda',
              kind: 'http',
              baseUrl: anchorEngine.url,
              allowPrivateAddresses: true,
              models: ['tensorfold/e2e-anchor'],
              backendHint: 'cuda',
            },
          ],
        },
        swarmHandler: async (ctx) => {
          const buyerEpkHex = ctx.e2eHeaders['x-tensorfold-buyer-epk'];
          const respSaltHex = ctx.e2eHeaders['x-tensorfold-response-salt'];
          assert.ok(buyerEpkHex && respSaltHex, 'Missing E2EE v4 request headers');

          const buyerEpk = new Uint8Array(Buffer.from(buyerEpkHex, 'hex'));
          const respSalt = new Uint8Array(Buffer.from(respSaltHex, 'hex'));
          const opened = openRequest(
            serverE2eKey.privateKey,
            serverE2eKey.publicKey,
            buyerEpk,
            ctx.endpoint,
            ctx.model,
            witnessDigest,
            new Uint8Array(ctx.rawBody.buffer, ctx.rawBody.byteOffset, ctx.rawBody.byteLength),
          );

          let respSessionKey;
          try {
            const decodedPayload = JSON.parse(Buffer.from(opened.plaintext).toString('utf8'));
            decryptedPromptSeenByServer = decodedPayload.messages[0].content;

            const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
              hopTimeoutMs: 250,
              waveSize: 2,
              shadowSampleRate: 1,
              probeRate: 0,
              requireWitnessReceipts: true,
              rng: () => 0.1,
            });
            const swarmRes = await coordinator.execute({
              initialActivations: makeInitialActivations(2),
              promptTokens: 2,
              maxTokens: outputTokenChunks.length,
              signal: ctx.signal,
            });
            lastSwarmResult = swarmRes;

            const completionJson = Buffer.from(
              JSON.stringify({
                id: 'chatcmpl-swarm-e2e-1',
                model: ctx.model,
                chunks: swarmRes.tokens,
                activePeers: swarmRes.activePeerIdsByStage,
              }),
              'utf8',
            );
            respSessionKey = deriveResponseSessionKey(opened.keys.respKey, respSalt);
            const sealedResp = sealResponse(respSessionKey, 200, 0n, true, completionJson);

            ctx.res.writeHead(200, {
              'content-type': 'application/octet-stream',
              'content-length': String(sealedResp.byteLength),
              'x-tensorfold-e2e-v4': '1',
              'x-tensorfold-response-salt': respSaltHex,
              'x-tensorfold-stage-state': ctx.stageState,
              'cache-control': 'no-store',
            });
            ctx.res.end(Buffer.from(sealedResp));
          } finally {
            opened.keys.zeroize();
            if (respSessionKey) respSessionKey.fill(0);
          }
        },
      });

      // Live 2-hop ObliviousRelay HTTP servers (Hop 1 -> Hop 2 -> TensorFoldServe)
      let hop2SeenBytes = 0;
      let hop1SeenBytes = 0;
      let hop1PinnedLookupCalls = 0;
      let hop2PinnedLookupCalls = 0;
      const localRelayLookupFn = async () => [{ address: '127.0.0.1', family: 4 }];

      hop2Server = http.createServer(async (req, res) => {
        if (req.method !== 'POST' || req.url !== '/relay/hop2') {
          res.writeHead(404).end();
          return;
        }
        const rawInner = await readReqBody(req);
        hop2SeenBytes += rawInner.byteLength;
        const opened2 = await openHop2Envelope(
          hop2Keys.privateKey,
          new Uint8Array(rawInner.buffer, rawInner.byteOffset, rawInner.byteLength),
          { nonceCache: hop2NonceCache, allowLocalTargets: true, lookupFn: localRelayLookupFn },
        );
        try {
          assert.equal(typeof opened2.pinnedLookup, 'function');
          const forwarded = JSON.parse(Buffer.from(opened2.payload).toString('utf8'));
          const workerRes = await httpRequest({
            url: opened2.workerTarget,
            method: 'POST',
            headers: forwarded.headers,
            body: Buffer.from(forwarded.bodyBase64, 'base64'),
            lookup: (hostname, opts, cb) => {
              hop2PinnedLookupCalls += 1;
              opened2.pinnedLookup(hostname, opts, cb);
            },
          });
          const replyEnvelope = Buffer.from(
            JSON.stringify({
              status: workerRes.status,
              headers: {
                'x-tensorfold-e2e-v4': workerRes.headers['x-tensorfold-e2e-v4'] ?? '',
                'x-tensorfold-response-salt': workerRes.headers['x-tensorfold-response-salt'] ?? '',
              },
              bodyBase64: workerRes.body.toString('base64'),
            }),
            'utf8',
          );
          const sealedReply = sealRelayReply(opened2.replyKey, 0n, new Uint8Array(replyEnvelope), true);
          res.writeHead(200, {
            'content-type': 'application/octet-stream',
            'content-length': String(sealedReply.byteLength),
          });
          res.end(Buffer.from(sealedReply));
        } finally {
          opened2.zeroize();
        }
      });

      hop1Server = http.createServer(async (req, res) => {
        if (req.method !== 'POST' || req.url !== '/relay/hop1') {
          res.writeHead(404).end();
          return;
        }
        const rawOuter = await readReqBody(req);
        hop1SeenBytes += rawOuter.byteLength;
        const opened1 = await openHop1Envelope(
          hop1Keys.privateKey,
          new Uint8Array(rawOuter.buffer, rawOuter.byteOffset, rawOuter.byteLength),
          { nonceCache: hop1NonceCache, allowLocalTargets: true, lookupFn: localRelayLookupFn },
        );
        assert.equal(typeof opened1.pinnedLookup, 'function');
        const hop2Res = await httpRequest({
          url: opened1.hop2Target,
          method: 'POST',
          headers: { 'content-type': 'application/octet-stream' },
          body: opened1.innerEnvelope,
          lookup: (hostname, opts, cb) => {
            hop1PinnedLookupCalls += 1;
            opened1.pinnedLookup(hostname, opts, cb);
          },
        });
        res.writeHead(hop2Res.status, {
          'content-type': 'application/octet-stream',
          'content-length': String(hop2Res.body.byteLength),
        });
        res.end(hop2Res.body);
      });

      const serveAddr = await serve.start();
      const hop2Addr = await listenTcp(hop2Server);
      const hop1Addr = await listenTcp(hop1Server);

      // 1. Mint a real RSA-2048 blind-signed voucher
      const { blinded, state: blindState } = createBlindedVoucherRequest(issuerKeys.publicKey, 'pro-tier', 1);
      const blindSig = signBlindedVoucher(issuerKeys.privateKey, blinded);
      const voucher = unblindVoucherSignature(blindState, blindSig);
      blindState.zeroize();
      const voucherHeader = encodeVoucherHeader(voucher);

      // 2. Client-side PII redaction with randomized per-session placeholder tag & collision resistance
      const rawEmail = 'alice@example.org';
      const rawCard = '4111-1111-1111-1111';
      const rawApiKey = 'sk-test-abcdef1234567890abcdef1234567890';
      const rawPrompt =
        `QUARTZ_FALCON_PROMPT_9182 literal [EMAIL_1] please audit ${rawEmail} with card ${rawCard} and token ${rawApiKey}.`;

      const { redacted: redactedPrompt, count: piiCount } = piiSession.redactText(rawPrompt);
      assert.equal(piiCount, 3);
      assert.equal(redactedPrompt.includes(rawEmail), false);
      assert.equal(redactedPrompt.includes(rawCard), false);
      assert.equal(redactedPrompt.includes('4111'), false);
      assert.equal(redactedPrompt.includes(rawApiKey), false);
      assert.equal(redactedPrompt.includes('sk-test-'), false);
      assert.equal(redactedPrompt.includes('literal [EMAIL_1]'), true);
      assert.match(redactedPrompt, /\[EMAIL_[0-9a-f]{6}_1\]/);
      assert.match(redactedPrompt, /\[CARD_[0-9a-f]{6}_1\]/);
      assert.match(redactedPrompt, /\[API_KEY_[0-9a-f]{6}_1\]/);
      assert.equal(redactedPrompt.includes(`[EMAIL_${sessionTag}_1]`), true);
      assert.equal(redactedPrompt.includes(`[CARD_${sessionTag}_1]`), true);
      assert.equal(redactedPrompt.includes(`[API_KEY_${sessionTag}_1]`), true);

      // 3. Fetch server /v1/e2e/key and verify its P-256 signature before sealing
      const keyRes = await httpRequest({ url: `${serveAddr.url}/v1/e2e/key` });
      assert.equal(keyRes.status, 200);
      const keyAnnouncement = JSON.parse(keyRes.text);
      const verifiedKey = verifyEngineE2eKeyAnnouncement(keyAnnouncement, {
        expectedWitness: witnessDigest,
        expectedSigningPubkey: identityKey.publicKeyHex,
      });
      assert.equal(verifiedKey.ok, true);

      // 4. Seal request payload with E2EE v4
      const respSalt = new Uint8Array(randomBytes(16));
      const respSaltHex = Buffer.from(respSalt).toString('hex');
      const plaintextReqBytes = Buffer.from(
        JSON.stringify({
          model: MODEL_ID,
          messages: [{ role: 'user', content: redactedPrompt }],
        }),
        'utf8',
      );
      sealedClientReq = sealRequest(
        buyerE2eKey.privateKey,
        buyerE2eKey.publicKey,
        verifiedKey.e2ePublicKey,
        '/v1/chat/completions',
        MODEL_ID,
        verifiedKey.announcement.witness,
        new Uint8Array(plaintextReqBytes),
      );

      // 5. Wrap sealed E2EE request + blind voucher header into a 2-hop ObliviousRelay envelope
      const workerInnerPayload = Buffer.from(
        JSON.stringify({
          headers: {
            'content-type': 'application/octet-stream',
            'x-tensorfold-model': MODEL_ID,
            'x-tensorfold-e2e-v4': '1',
            'x-tensorfold-buyer-epk': buyerE2eKey.publicKeyHex,
            'x-tensorfold-response-salt': respSaltHex,
            'x-tensorfold-voucher': voucherHeader,
          },
          bodyBase64: Buffer.from(sealedClientReq.sealed).toString('base64'),
        }),
        'utf8',
      );

      wrappedRelay = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: `http://hop2.relay.test:${hop2Addr.port}/relay/hop2`,
        workerTarget: `http://worker.serve.test:${serveAddr.port}/v1/chat/completions`,
        encryptedWorkerPayload: new Uint8Array(workerInnerPayload),
      });

      // Send through Hop 1 -> Hop 2 -> TensorFoldServe -> 3-Stage Heterogeneous Swarm
      const relayRes = await httpRequest({
        url: `${hop1Addr.url}/relay/hop1`,
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: wrappedRelay.envelope,
      });
      assert.equal(relayRes.status, 200);
      assert.ok(hop1SeenBytes > 0 && hop2SeenBytes > 0);
      assert.ok(hop1PinnedLookupCalls >= 1, 'Hop 1 HTTP dialer must invoke opened1.pinnedLookup');
      assert.ok(hop2PinnedLookupCalls >= 1, 'Hop 2 HTTP dialer must invoke opened2.pinnedLookup');

      // 6. Open Hop 2's ObliviousRelay reply, decrypt E2EE v4, and rehydrate streaming PII chunks
      const openedRelayReply = openRelayReply(
        wrappedRelay.replyKey,
        0n,
        new Uint8Array(relayRes.body.buffer, relayRes.body.byteOffset, relayRes.body.byteLength),
        true,
      );
      const relayJson = JSON.parse(Buffer.from(openedRelayReply).toString('utf8'));
      assert.equal(relayJson.status, 200);
      assert.equal(relayJson.headers['x-tensorfold-e2e-v4'], '1');
      assert.equal(relayJson.headers['x-tensorfold-response-salt'], respSaltHex);

      const sealedE2eResp = new Uint8Array(Buffer.from(relayJson.bodyBase64, 'base64'));
      const clientRespKey = deriveResponseSessionKey(sealedClientReq.keys.respKey, respSalt);
      let decryptedCompletion;
      try {
        const plainResp = openResponse(clientRespKey, 200, 0n, true, sealedE2eResp);
        decryptedCompletion = JSON.parse(Buffer.from(plainResp).toString('utf8'));
      } finally {
        clientRespKey.fill(0);
      }

      // Server only ever saw redacted prompt (zero raw PII)
      assert.equal(decryptedPromptSeenByServer, redactedPrompt);
      assert.equal(decryptedPromptSeenByServer.includes(rawEmail), false);
      assert.equal(decryptedPromptSeenByServer.includes('4111'), false);
      assert.equal(decryptedPromptSeenByServer.includes('sk-test-'), false);

      // Stream decrypted completion tokens through client-only PiiVaultSession rehydration stream
      const rehydrator = piiSession.createRehydrationStream();
      let rehydratedText = '';
      for (const chunk of decryptedCompletion.chunks) {
        rehydratedText += rehydrator.push(chunk);
      }
      rehydratedText += rehydrator.flush();
      assert.equal(
        rehydratedText,
        `VELVET_COMET_REPLY_4471 literal [EMAIL_1] confirmed for ${rawEmail} card ${rawCard} key ${rawApiKey} via heterogeneous swarm.`,
      );

      // 7. Assert mid-stream swarm failover, RAM ring replay, P-256 witness, and shadow checks
      assert.ok(lastSwarmResult, 'Expected SwarmPipelineCoordinator result');
      assert.equal(lastSwarmResult.failovers.length, 1);
      assert.equal(lastSwarmResult.failovers[0].failedPeerId, nyMlxPrimary.peer.peerId);
      assert.equal(lastSwarmResult.failovers[0].replacementPeerId, zurichMlxBackup.peer.peerId);
      assert.ok(
        lastSwarmResult.failovers[0].recoveryMs < 500,
        `Expected failover recovery < 500ms, got ${lastSwarmResult.failovers[0].recoveryMs}ms`,
      );
      assert.ok(
        lastSwarmResult.failovers[0].replayedFrames >= 1,
        `Expected >= 1 replayed RAM ring frame, got ${lastSwarmResult.failovers[0].replayedFrames}`,
      );
      assert.ok(zurichMlxBackup.receivedPosOffsets.includes(0), 'Zurich backup must receive wave-0 ring replay');
      assert.ok(zurichMlxBackup.receivedPosOffsets.includes(2), 'Zurich backup must execute wave-1');
      assert.ok(lastSwarmResult.witnessReceiptsVerified >= 3);
      assert.ok(lastSwarmResult.shadowChecksPassed >= 1);
      assert.equal(lastSwarmResult.ringZeroized, true);
      assert.deepEqual(lastSwarmResult.activePeerIdsByStage, [
        londonCuda.peer.peerId,
        zurichMlxBackup.peer.peerId,
        tokyoVulkan.peer.peerId,
      ]);

      // 8. Replaying the same ObliviousRelay outer envelope is blocked by Hop 1 BoundedNonceCache
      await assert.rejects(
        () => openHop1Envelope(hop1Keys.privateKey, wrappedRelay.envelope, {
          nonceCache: hop1NonceCache,
          allowLocalTargets: true,
        }),
        (err) => err instanceof ObliviousRelayError && err.code === 'ReplayDetected',
      );

      // 9. Replaying the exact same blind voucher returns HTTP 401 (double-spend prevented!)
      const replayRes = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-model': MODEL_ID,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyerE2eKey.publicKeyHex,
          'x-tensorfold-response-salt': respSaltHex,
          'x-tensorfold-voucher': voucherHeader,
        },
        body: sealedClientReq.sealed,
      });
      assert.equal(replayRes.status, 401);
      assert.equal(JSON.parse(replayRes.text).error.code, 'voucher_already_spent');

      // 9b. Cross-tier blind-voucher forgery (claiming 'pro-tier' signed by 'free-tier' key) MUST be rejected (401)
      const crossTierReq = createBlindedVoucherRequest(freeIssuerKeys.publicKey, 'pro-tier', 1);
      const crossTierVoucher = unblindVoucherSignature(
        crossTierReq.state,
        signBlindedVoucher(freeIssuerKeys.privateKey, crossTierReq.blinded),
      );
      crossTierReq.state.zeroize();
      const crossTierRes = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-model': MODEL_ID,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyerE2eKey.publicKeyHex,
          'x-tensorfold-response-salt': respSaltHex,
          'x-tensorfold-voucher': encodeVoucherHeader(crossTierVoucher),
        },
        body: sealedClientReq.sealed,
      });
      assert.equal(crossTierRes.status, 401);
      assert.equal(JSON.parse(crossTierRes.text).error.code, 'invalid_voucher');

      // 9c. Unregistered scope ('enterprise-tier', 1) MUST fail closed (401)
      const unknownScopeReq = createBlindedVoucherRequest(freeIssuerKeys.publicKey, 'enterprise-tier', 1);
      const unknownScopeVoucher = unblindVoucherSignature(
        unknownScopeReq.state,
        signBlindedVoucher(freeIssuerKeys.privateKey, unknownScopeReq.blinded),
      );
      unknownScopeReq.state.zeroize();
      const unknownScopeRes = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/octet-stream',
          'x-tensorfold-model': MODEL_ID,
          'x-tensorfold-e2e-v4': '1',
          'x-tensorfold-buyer-epk': buyerE2eKey.publicKeyHex,
          'x-tensorfold-response-salt': respSaltHex,
          'x-tensorfold-voucher': encodeVoucherHeader(unknownScopeVoucher),
        },
        body: sealedClientReq.sealed,
      });
      assert.equal(unknownScopeRes.status, 401);
      assert.equal(JSON.parse(unknownScopeRes.text).error.code, 'voucher_scope_rejected');

      // 10. Zeroize PiiVaultSession and verify vault state is completely cleared
      piiSession.destroy();
      assert.equal(piiSession.isDestroyed, true);
      assert.equal(piiSession.entryCount, 0);
      assert.throws(
        () => piiSession.redactText('post-destroy check alice@example.org'),
        (err) => err instanceof PiiVaultError && err.code === 'VaultDestroyed',
      );

      // 11. Zero-Log audit across every emitted JSON log line
      assert.ok(capturedLogs.length > 0, 'Expected structured zero-log entries');
      for (const line of capturedLogs) {
        const parsed = JSON.parse(line);
        assert.equal(parsed.service, 'tensorfold-e2e-full-mesh');
        assert.equal(line.includes(rawEmail), false);
        assert.equal(line.includes('4111'), false);
        assert.equal(line.includes('sk-test-'), false);
        assert.equal(line.includes('QUARTZ_FALCON_PROMPT_9182'), false);
        assert.equal(line.includes('VELVET_COMET_REPLY_4471'), false);
        assert.doesNotMatch(line, /127\.0\.0\.1|::1|localhost/i);
      }

      // Emit concise timing telemetry for E2E verification report (zero PII)
      t.diagnostic(
        `failover_recovery_ms=${lastSwarmResult.failovers[0].recoveryMs} replayed_frames=${lastSwarmResult.failovers[0].replayedFrames} witness_verified=${lastSwarmResult.witnessReceiptsVerified} shadow_passed=${lastSwarmResult.shadowChecksPassed}`,
      );
    } finally {
      piiSession.destroy();
      wrappedRelay?.zeroize();
      sealedClientReq?.keys.zeroize();
      buyerE2eKey.zeroize();
      hop1Keys.zeroize();
      hop2Keys.zeroize();
      await closeServer(hop1Server);
      await closeServer(hop2Server);
      if (serve) await serve.stop();
      if (anchorEngine) await anchorEngine.close();
      if (cluster) await cluster.close();
    }
  });

  it('Test 2: Hashcash Zero-IP PoW + 3-Way Byzantine Shadow Quorum & 2-Party Standoff Fail-Closed', async () => {
    const MODEL_ID = 'tensorfold/qwen-32b';
    const logs = [];
    let engine;
    let serve;
    let cluster;
    let twoPartyCluster;

    try {
      engine = await startMockEngineServer({ backend: 'cuda', model: MODEL_ID });
      serve = new TensorFoldServe({
        logger: new ZeroLogLogger({
          service: 'tensorfold-e2e-pow',
          onForbiddenKey: 'throw',
          sink: (line) => logs.push(line),
        }),
        config: {
          host: '127.0.0.1',
          port: 0,
          auth: {
            hashcash: {
              secret: randomBytes(32),
              difficultyBits: 8,
              ttlMs: 60_000,
              resource: 'tensorfold-e2e-pow',
            },
          },
          backends: [
            {
              id: 'cuda-pow-backend',
              kind: 'http',
              baseUrl: engine.url,
              allowPrivateAddresses: true,
              models: [MODEL_ID],
              backendHint: 'cuda',
            },
          ],
        },
      });

      // Swarm cluster with 3 Stage 1 replicas for 2-of-3 Byzantine shadow quorum tie-breaking
      const manifest = createThreeStageManifest('Qwen/Qwen3-235B-A22B');
      const stage0 = createStageWorkerState({
        peerId: 'cheat-test-s0-cuda',
        stageIndex: 0,
        backend: 'cuda',
        region: 'eu-london',
        rttMs: 10,
        tokensPerSec: 150,
        promptTokens: 2,
      });
      const rogueStage1 = createStageWorkerState({
        peerId: 'cheat-test-s1-rogue',
        stageIndex: 1,
        backend: 'mlx_tf',
        region: 'us-ny',
        rttMs: 30,
        tokensPerSec: 220,
        cheatOutput: true,
        promptTokens: 2,
      });
      const honestStage1Shadow = createStageWorkerState({
        peerId: 'cheat-test-s1-honest-shadow',
        stageIndex: 1,
        backend: 'cuda',
        region: 'eu-zurich',
        rttMs: 40,
        tokensPerSec: 120,
        cheatOutput: false,
        promptTokens: 2,
      });
      const honestStage1TieBreaker = createStageWorkerState({
        peerId: 'cheat-test-s1-honest-tiebreaker',
        stageIndex: 1,
        backend: 'cuda',
        region: 'us-west',
        rttMs: 55,
        tokensPerSec: 115,
        cheatOutput: false,
        promptTokens: 2,
      });
      const stage2 = createStageWorkerState({
        peerId: 'cheat-test-s2-vulkan',
        stageIndex: 2,
        backend: 'vulkan_tf',
        region: 'ap-tokyo',
        rttMs: 90,
        tokensPerSec: 110,
        promptTokens: 2,
      });

      const workers = new Map([
        ['s0', stage0],
        ['s1-rogue', rogueStage1],
        ['s1-honest', honestStage1Shadow],
        ['s1-tiebreaker', honestStage1TieBreaker],
        ['s2', stage2],
      ]);
      cluster = await startSwarmStageCluster(workers);

      const addr = await serve.start();

      // Part A: Zero-IP Hashcash PoW challenge -> solve -> 200 on first use -> 401 on replay
      const unauthRes = await httpRequest({
        url: `${addr.url}/v1/chat/completions`,
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: 'ping' }] }),
      });
      assert.equal(unauthRes.status, 401);

      const challengeRes = await httpRequest({ url: `${addr.url}/v1/pow/challenge` });
      assert.equal(challengeRes.status, 200);
      const challenge = JSON.parse(challengeRes.text);
      assert.equal(challenge.difficultyBits, 8);
      assert.equal(challenge.resource, 'tensorfold-e2e-pow');

      const solved = solveChallenge(challenge);
      assert.ok(solved.leadingZeroBits >= 8);
      const powHeader = encodePowHeader(challenge, solved.counter);

      const reqBody = JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: 'hello pow' }] });
      const firstUse = await httpRequest({
        url: `${addr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-pow': powHeader,
        },
        body: reqBody,
      });
      assert.equal(firstUse.status, 200);
      assert.equal(JSON.parse(firstUse.text).choices[0].message.content, 'verified-response');

      const replayUse = await httpRequest({
        url: `${addr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-pow': powHeader,
        },
        body: reqBody,
      });
      assert.equal(replayUse.status, 401);
      assert.equal(JSON.parse(replayUse.text).error.code, 'pow_replay_detected');

      // Part B: 2-of-3 Byzantine shadow quorum proves rogueStage1 is faulty, chokes it permanently, and fails over cleanly
      const router = new SwarmRouter();
      for (const w of workers.values()) router.registerPeer(w.peer);
      for (let i = 0; i < 6; i++) {
        router.recordHopOutcome(rogueStage1.peer.peerId, { ok: true, hopMs: 10, tokensPerSec: 220 });
      }
      for (let i = 0; i < 3; i++) {
        router.recordHopOutcome(honestStage1Shadow.peer.peerId, { ok: true, hopMs: 25, tokensPerSec: 140 });
      }

      const transport = new HttpStageTransport({ allowPrivateAddresses: true });
      const coordinator = new SwarmPipelineCoordinator(manifest, router, transport, {
        hopTimeoutMs: 250,
        waveSize: 2,
        shadowSampleRate: 1,
        probeRate: 0,
        requireWitnessReceipts: true,
        abortOnShadowViolation: false,
        rng: () => 0.1,
      });

      const res = await coordinator.execute({
        initialActivations: makeInitialActivations(2),
        promptTokens: 2,
        maxTokens: 4,
      });

      assert.ok(res.shadowViolations.length >= 1, '3-way shadow quorum must catch rogue Stage 1 peer');
      assert.equal(res.shadowViolations[0].stageIndex, 1);
      assert.equal(res.shadowViolations[0].peerId, rogueStage1.peer.peerId);
      assert.equal(res.shadowViolations[0].primaryPeerId, rogueStage1.peer.peerId);
      assert.equal(res.shadowViolations[0].shadowPeerId, honestStage1Shadow.peer.peerId);
      assert.equal(res.shadowViolations[0].tieBreakerPeerId, honestStage1TieBreaker.peer.peerId);
      assert.equal(res.shadowViolations[0].verdict, 'primary_faulty');
      assert.equal(res.tokens.length, 4);
      assert.equal(res.activePeerIdsByStage[1], honestStage1Shadow.peer.peerId);
      assert.equal(res.ringZeroized, true);

      const rogueScore = router.getPeerScore(rogueStage1.peer.peerId);
      assert.equal(rogueScore?.choked, true);
      assert.ok((rogueScore?.shadowStrikes ?? 0) >= 1);
      assert.equal(router.getPeerScore(honestStage1Shadow.peer.peerId)?.choked, false);
      assert.equal(router.getPeerScore(honestStage1TieBreaker.peer.peerId)?.choked, false);

      // Even with probeRate=1.0, permanently choked rogue peer is never routed again
      const nextRoute = router.selectRoute(manifest, { probeRate: 1.0, rng: () => 0.0 });
      assert.notEqual(nextRoute.hops[1].peer.peerId, rogueStage1.peer.peerId);
      assert.ok(logs.length > 0);

      // Part C: With ONLY 2 replicas (1 honest primary + 1 malicious shadow), default abortOnShadowViolation=true
      // fails closed with ShadowVerificationFailed and NEVER lets 1 malicious shadow permanently choke an honest primary!
      const twoPartyStage0 = createStageWorkerState({
        peerId: 'standoff-s0-cuda',
        stageIndex: 0,
        backend: 'cuda',
        region: 'eu-london',
        rttMs: 10,
        tokensPerSec: 150,
        promptTokens: 2,
      });
      const honestPrimary = createStageWorkerState({
        peerId: 'standoff-s1-honest-primary',
        stageIndex: 1,
        backend: 'mlx_tf',
        region: 'us-ny',
        rttMs: 20,
        tokensPerSec: 210,
        cheatOutput: false,
        promptTokens: 2,
      });
      const maliciousShadow = createStageWorkerState({
        peerId: 'standoff-s1-malicious-shadow',
        stageIndex: 1,
        backend: 'cuda',
        region: 'eu-zurich',
        rttMs: 45,
        tokensPerSec: 110,
        cheatOutput: true,
        promptTokens: 2,
      });
      const twoPartyStage2 = createStageWorkerState({
        peerId: 'standoff-s2-vulkan',
        stageIndex: 2,
        backend: 'vulkan_tf',
        region: 'ap-tokyo',
        rttMs: 85,
        tokensPerSec: 115,
        promptTokens: 2,
      });
      const twoPartyWorkers = new Map([
        ['s0', twoPartyStage0],
        ['s1-honest-primary', honestPrimary],
        ['s1-malicious-shadow', maliciousShadow],
        ['s2', twoPartyStage2],
      ]);
      twoPartyCluster = await startSwarmStageCluster(twoPartyWorkers);

      const twoPartyRouter = new SwarmRouter();
      for (const w of twoPartyWorkers.values()) twoPartyRouter.registerPeer(w.peer);
      for (let i = 0; i < 6; i++) {
        twoPartyRouter.recordHopOutcome(honestPrimary.peer.peerId, { ok: true, hopMs: 12, tokensPerSec: 210 });
      }
      const strictCoordinator = new SwarmPipelineCoordinator(manifest, twoPartyRouter, transport, {
        hopTimeoutMs: 250,
        waveSize: 2,
        shadowSampleRate: 1,
        probeRate: 0,
        requireWitnessReceipts: true,
        rng: () => 0.1,
      });

      await assert.rejects(
        () => strictCoordinator.execute({
          initialActivations: makeInitialActivations(2),
          promptTokens: 2,
          maxTokens: 4,
        }),
        (err) =>
          err instanceof SwarmPipelineError &&
          err.code === 'ShadowVerificationFailed' &&
          err.shadowViolation?.verdict === 'two_party_standoff',
      );
      const honestPrimaryScore = twoPartyRouter.getPeerScore(honestPrimary.peer.peerId);
      assert.equal(honestPrimaryScore?.choked, false);
      assert.equal(honestPrimaryScore?.shadowStrikes, 0);
    } finally {
      if (serve) await serve.stop();
      if (engine) await engine.close();
      if (cluster) await cluster.close();
      if (twoPartyCluster) await twoPartyCluster.close();
    }
  });

  it('Test 3: 0600 Unix Domain Socket Mode + All 5 Marketplace Adapters Live Verification', async () => {
    const MODEL_ID = 'tensorfold/qwen-32b';
    let currentNowMs = Date.UTC(2026, 5, 1, 12, 0, 0); // Monday 12:00 UTC (inside 00:00..23:00 window)
    let tmpDir;
    let engine;
    let serve;
    let adapterServer;

    try {
      tmpDir = await mkdtemp(join(tmpdir(), 'tf-e2e-'));
      const unixSocketPath = join(tmpDir, 's.sock');
      engine = await startMockEngineServer({
        backend: 'cuda',
        model: MODEL_ID,
        expiresAt: Math.floor(currentNowMs / 1000) + 86_400,
      });

      serve = new TensorFoldServe({
        now: () => currentNowMs,
        logger: new ZeroLogLogger({ service: 'tensorfold-e2e-unix', sink: () => {} }),
        config: {
          unixSocketPath,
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
          defaultComputeMode: 'paused',
          backends: [
            {
              id: 'cuda-unix-backend',
              kind: 'http',
              baseUrl: engine.url,
              allowPrivateAddresses: true,
              models: [MODEL_ID],
              backendHint: 'cuda',
            },
          ],
        },
      });

      const registry = createDefaultAdapterRegistry();
      const handlers = registry
        .list()
        .map((adapter) => adapter.createHttpHandler?.(serve))
        .filter(Boolean);

      adapterServer = http.createServer((req, res) => {
        void (async () => {
          for (const handler of handlers) {
            if (await handler(req, res)) return;
          }
          res.writeHead(404, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ error: 'not_found' }));
        })();
      });

      const listenAddr = await serve.start();
      assert.equal(listenAddr.unixSocketPath, unixSocketPath);
      assert.equal(listenAddr.host, undefined);
      assert.equal(listenAddr.port, undefined);

      // Verify Unix domain socket permissions are strictly 0600 (owner-only)
      const sockStat = await stat(unixSocketPath);
      assert.equal(sockStat.mode & 0o777, 0o600);

      // Verify live request directly over the 0600 Unix domain socket
      const unixHealth = await httpRequest({ socketPath: unixSocketPath, path: '/healthz' });
      assert.equal(unixHealth.status, 200);
      assert.equal(JSON.parse(unixHealth.text).status, 'ok');

      const adapterAddr = await listenTcp(adapterServer);

      // 1. Chutes Adapter: zero-PII Prometheus /metrics and /health
      const metricsRes = await httpRequest({ url: `${adapterAddr.url}/metrics` });
      assert.equal(metricsRes.status, 200);
      assert.equal(metricsRes.headers['content-type'], PROMETHEUS_CONTENT_TYPE);
      assert.match(metricsRes.text, /tensorfold_mesh_backends_healthy 1\n/);
      assert.match(metricsRes.text, /tensorfold_mesh_stage_draining 0\n/);
      assert.doesNotMatch(metricsRes.text, /127\.0\.0\.1|localhost|cuda-unix-backend|\/s\.sock/i);

      const chutesHealth = await httpRequest({ url: `${adapterAddr.url}/health` });
      assert.equal(chutesHealth.status, 200);
      assert.equal(chutesHealth.headers['x-chutes-engine'], 'tensorfold');
      assert.equal(JSON.parse(chutesHealth.text).status, 'ok');

      // 2. Akash Adapter: valid pinned cuda & vulkan_tf SDL v2.0 + fail-closed unpinned commit rejection
      const akashHealth = await httpRequest({ url: `${adapterAddr.url}/healthz/akash` });
      assert.equal(akashHealth.status, 200);

      const cudaSdl = generateAkashSdl({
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
      });
      assert.match(cudaSdl, /version: "2\.0"/);
      assert.match(cudaSdl, /TENSORFOLD_BACKEND=cuda/);
      assert.match(cudaSdl, /TENSORFOLD_ZERO_LOG=1/);
      assert.match(cudaSdl, /vendor:\n\s+nvidia:/);

      const vulkanSdl = generateAkashSdl({
        backend: 'vulkan_tf',
        image: `ghcr.io/tensorfold/tensorfold-vulkan@sha256:${'c'.repeat(64)}`,
        modelRepo: 'tensorfold-org/qwen-32b-tfq4',
        modelCommitSha: '0123456789abcdef0123456789abcdef01234567',
        binarySha256: 'd'.repeat(64),
        gpuUnits: 2,
        cpuUnits: 8,
        memoryGi: 64,
        storageGi: 20,
        port: 8443,
      });
      assert.match(vulkanSdl, /version: "2\.0"/);
      assert.match(vulkanSdl, /TENSORFOLD_BACKEND=vulkan_tf/);
      assert.match(vulkanSdl, /vendor:\n\s+amd:/);

      assert.throws(
        () =>
          generateAkashSdl({
            backend: 'cuda',
            image: `ghcr.io/tensorfold/tensorfold-cuda@sha256:${'a'.repeat(64)}`,
            modelRepo: 'tensorfold-org/qwen-32b-tfq4',
            modelCommitSha: 'main',
            binarySha256: 'b'.repeat(64),
            gpuUnits: 1,
            cpuUnits: 8,
            memoryGi: 48,
            storageGi: 16,
            port: 8000,
          }),
        (err) => err instanceof AkashSdlValidationError && err.field === 'modelCommitSha',
      );

      // 3. Gonka Adapter: deterministic request normalization + real P-256 witness header verification
      const normalized = normalizeDeterministicRequest({
        model: MODEL_ID,
        messages: [{ role: 'user', content: 'deterministic check' }],
        temperature: 0.9,
        top_p: 0.7,
      });
      assert.equal(normalized.temperature, 0);
      assert.equal(normalized.top_p, 1);
      assert.equal(normalized.seed, 0);

      const gonkaWitnessRes = await httpRequest({ url: `${adapterAddr.url}/v1/adapter/gonka/witness` });
      assert.equal(gonkaWitnessRes.status, 200);
      const gonkaAdapter = registry.get('gonka');
      const bodySha256 = createHash('sha256').update('{"choices":[{"text":"ok"}]}').digest('hex');
      const gonkaReceiptJson = createGonkaWitnessReceiptJson(engine.witnessKey, {
        witnessHex: engine.witnessDigest,
        bindingHex: bodySha256,
        promptTokens: 12,
        completionTokens: 4,
        topkLogitSha256: ZERO_TOPK_HEX,
        instanceHex: engine.instanceHex,
        epoch: 1,
      });
      const gonkaHeaders = gonkaAdapter.buildResponseHeaders({
        backend: 'cuda',
        stageState: 'STAGE_ACTIVE',
        witnessDigestHex: engine.witnessDigest,
        witnessPubkeyHex: engine.witnessKey.publicKeyHex,
        witnessReceiptJson: gonkaReceiptJson,
        seed: 0,
      });
      const verifiedGonka = verifyGonkaWitnessHeaders(gonkaHeaders, bodySha256);
      assert.equal(verifiedGonka.ok, true);

      const tamperedDigest = `${engine.witnessDigest.startsWith('a') ? 'b' : 'a'}${engine.witnessDigest.slice(1)}`;
      const failedGonka = verifyGonkaWitnessHeaders(
        { ...gonkaHeaders, 'X-Gonka-Witness-Digest': tamperedDigest },
        bodySha256,
      );
      assert.equal(failedGonka.ok, false);

      // 4. OpenAI-compat Adapter: live endpoint + all 3 presets (venice, hyperbolic, private-mesh)
      const openaiModels = await httpRequest({ url: `${adapterAddr.url}/v1/adapter/openai/models` });
      assert.equal(openaiModels.status, 200);
      assert.equal(openaiModels.headers['cache-control'], 'no-store');
      assert.equal(openaiModels.headers['x-tensorfold-zero-log'], '1');

      for (const preset of ['venice', 'hyperbolic', 'private-mesh']) {
        const presetAdapter = new OpenAiCompatAdapter({ preset });
        const presetHeaders = presetAdapter.buildResponseHeaders({
          backend: 'cuda',
          stageState: 'STAGE_ACTIVE',
        });
        assert.equal(presetHeaders['Cache-Control'], 'no-store');
        assert.equal(presetHeaders['X-TensorFold-Zero-Log'], '1');
        assert.equal(presetAdapter.buildServiceDescriptor(serve.getPoolSnapshot()).metadata.preset, preset);
      }

      // 5. Antseed clean-room Adapter: 200 ready -> 503 STAGE_DRAINING + Retry-After in 2-min drain lead
      const antseedReady = await httpRequest({ url: `${adapterAddr.url}/v1/adapter/antseed/status` });
      assert.equal(antseedReady.status, 200);
      assert.equal(antseedReady.headers['x-tensorfold-stage-state'], 'ready');
      assert.equal(JSON.parse(antseedReady.text).status, 'ready');

      // Advance time to 22:59:00 UTC (60 seconds before 23:00 close -> inside 120s drainLeadSeconds!)
      currentNowMs = Date.UTC(2026, 5, 1, 22, 59, 0);

      const antseedDraining = await httpRequest({ url: `${adapterAddr.url}/v1/adapter/antseed/status` });
      assert.equal(antseedDraining.status, 503);
      assert.equal(antseedDraining.headers['x-tensorfold-stage-state'], 'draining');
      assert.ok(Number(antseedDraining.headers['retry-after']) >= 1);
      const drainBody = JSON.parse(antseedDraining.text);
      assert.equal(drainBody.error, 'STAGE_DRAINING');
      assert.equal(drainBody.stageState, 'STAGE_DRAINING');

      const metricsDraining = await httpRequest({ url: `${adapterAddr.url}/metrics` });
      assert.equal(metricsDraining.status, 200);
      assert.match(metricsDraining.text, /tensorfold_mesh_stage_draining 1\n/);
    } finally {
      await closeServer(adapterServer);
      if (serve) await serve.stop();
      if (engine) await engine.close();
      if (tmpDir) await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('Test 4: 100-Node Heterogeneous Eco-Mode Swarm Placement + Compute Window Drain Scheduling', () => {
    // Build a 70B-class 80-layer, 4-stage SwarmManifest
    const manifest = {
      version: 1,
      modelId: 'meta-llama/Llama-3.3-70B-Instruct',
      modelCommitSha: '0123456789abcdef0123456789abcdef01234567',
      totalLayers: 80,
      dModel: 8192,
      createdAtMs: 1_765_000_000_000,
      stages: [
        {
          stageIndex: 0,
          startLayer: 0,
          endLayer: 19,
          minVramMib: 20_000,
          preferredBackends: ['cuda', 'mlx_tf'],
          requiredDtypeWan: 'int8_blk64',
          requiredDtypeLan: 'bf16',
          weightShardSha256: '1'.repeat(64),
        },
        {
          stageIndex: 1,
          startLayer: 20,
          endLayer: 39,
          minVramMib: 20_000,
          preferredBackends: ['mlx_tf', 'cuda'],
          requiredDtypeWan: 'int8_blk64',
          requiredDtypeLan: 'bf16',
          weightShardSha256: '2'.repeat(64),
        },
        {
          stageIndex: 2,
          startLayer: 40,
          endLayer: 59,
          minVramMib: 20_000,
          preferredBackends: ['vulkan_tf', 'mlx_tf'],
          requiredDtypeWan: 'int8_blk64',
          requiredDtypeLan: 'bf16',
          weightShardSha256: '3'.repeat(64),
        },
        {
          stageIndex: 3,
          startLayer: 60,
          endLayer: 79,
          minVramMib: 20_000,
          preferredBackends: ['cuda', 'vulkan_tf'],
          requiredDtypeWan: 'int8_blk64',
          requiredDtypeLan: 'bf16',
          weightShardSha256: '4'.repeat(64),
        },
      ],
    };
    validateSwarmManifest(manifest);
    const manifestHash = computeManifestHash(manifest);
    assert.equal(verifyManifestMatchesMagnet(manifest, formatSwarmMagnet(manifest)), true);

    const regions = ['americas', 'europe', 'apac'];
    const nowMs = Date.UTC(2026, 5, 2, 3, 0, 0);
    // Reuse a valid P-256 keypair across synthetic descriptors to keep 100-node test sub-100ms
    const fleetKey = generateWitnessKeyPair();
    const placedPeers = [];
    const router = new SwarmRouter({
      regionRttMs: (from, to) => (from === to ? 8 : 95),
    });

    // Place 100 heterogeneous peers (Mac Studios in Eco mode, RTX 5090 CUDA boxes, AMD Vulkan boxes)
    for (let i = 0; i < 100; i++) {
      const region = regions[i % regions.length];
      let backend;
      let ecoMode;
      let freeMemMib;
      let tokensPerSec;
      if (i % 3 === 0) {
        // Mac Studio in Eco mode: requires 20,000 * 1.25 = 25,000 MiB effective headroom
        backend = 'mlx_tf';
        ecoMode = true;
        freeMemMib = 32_768;
        tokensPerSec = 95 + (i % 15);
      } else if (i % 3 === 1) {
        // RTX 5090 CUDA box
        backend = 'cuda';
        ecoMode = false;
        freeMemMib = 32_768;
        tokensPerSec = 150 + (i % 20);
      } else {
        // AMD Vulkan box
        backend = 'vulkan_tf';
        ecoMode = false;
        freeMemMib = 24_576;
        tokensPerSec = 110 + (i % 18);
      }

      const decision = selectRarestStage({
        manifest,
        peers: placedPeers,
        candidateFreeMemMib: freeMemMib,
        candidateBackend: backend,
        ecoMode,
        nowMs,
        maxPeerStalenessMs: 60_000,
      });
      assert.ok(decision !== null, `Node ${i} (${backend}) should be placed`);
      const expectedReq = ecoMode
        ? Math.ceil(manifest.stages[decision.stageIndex].minVramMib * DEFAULT_ECO_MEM_MULTIPLIER)
        : manifest.stages[decision.stageIndex].minVramMib;
      assert.equal(decision.effectiveRequiredVramMib, expectedReq);

      const peer = {
        peerId: `node-${String(i).padStart(3, '0')}-${backend}-${region}`,
        endpoint: `https://node-${i}.${region}.mesh.example:8443`,
        backend,
        region,
        stageIndex: decision.stageIndex,
        stageState: 'active',
        freeMemMib,
        ecoMode,
        rttMs: 12 + (i % 25),
        witnessVerified: true,
        signingPubkeyHex: fleetKey.publicKeyHex,
        tokensPerSec,
        lastSeenMs: nowMs,
      };
      placedPeers.push(peer);
      router.registerPeer(peer);
    }

    // Verify balanced coverage across all 4 stages and zero empty stages
    const counts = countActiveReplicasByStage(manifest, placedPeers, { nowMs, maxPeerStalenessMs: 60_000 });
    assert.equal(counts.length, 4);
    assert.equal(counts.reduce((a, b) => a + b, 0), 100);
    for (const c of counts) {
      assert.ok(c > 0, 'Zero empty stages allowed');
    }
    assert.equal(Math.max(...counts) - Math.min(...counts), 0, `Expected perfectly balanced 25/stage, got ${counts}`);

    // Verify Eco RAM multiplier (1.25x) strictly blocks an Eco Mac Studio with 24,000 MiB (< 25,000 MiB)
    // while allowing the exact same node when ecoMode is false (>= 20,000 MiB)
    const ecoDenied = selectRarestStage({
      manifest,
      peers: placedPeers,
      candidateFreeMemMib: 24_000,
      candidateBackend: 'mlx_tf',
      ecoMode: true,
    });
    assert.equal(ecoDenied, null);
    const nonEcoAllowed = selectRarestStage({
      manifest,
      peers: placedPeers,
      candidateFreeMemMib: 24_000,
      candidateBackend: 'mlx_tf',
      ecoMode: false,
    });
    assert.ok(nonEcoAllowed !== null);
    assert.equal(nonEcoAllowed.effectiveRequiredVramMib, 20_000);

    // Verify SwarmRouter selects valid complete 4-stage routes over the 100-node fleet
    const route = router.selectRoute(manifest, { probeRate: 0, nowMs, maxPeerStalenessMs: 60_000 });
    assert.equal(route.manifestHash, manifestHash);
    assert.equal(route.hops.length, 4);
    for (let s = 0; s < 4; s++) {
      assert.equal(route.hops[s].stageIndex, s);
      if (s > 0) {
        const expectedDtype =
          route.hops[s].estimatedHopRttMs < 15 ? TF_ACT_DTYPE.BF16 : TF_ACT_DTYPE.INT8_BLK64;
        assert.equal(route.hops[s].dtype, expectedDtype);
      }
    }

    // Verify compute window drain scheduling returns STAGE_DRAINING exactly 90 seconds before window close
    const windows = [
      {
        days: [1, 2, 3, 4, 5],
        start: '22:00',
        end: '07:00',
        mode: 'eco',
        timezone: 'utc',
        drainLeadSeconds: 120,
      },
    ];
    // Tuesday 2026-06-02 03:00:00 UTC -> active eco window (started Monday 22:00 UTC)
    const activeEval = evaluateComputeWindows(windows, new Date(Date.UTC(2026, 5, 2, 3, 0, 0)), {
      defaultMode: 'paused',
    });
    assert.equal(activeEval.mode, 'eco');
    assert.equal(activeEval.stageState, 'active');
    assert.equal(toHeaderStageState(activeEval.stageState), 'STAGE_ACTIVE');

    // Tuesday 2026-06-02 06:58:30 UTC -> exactly 90 seconds before 07:00:00 UTC close
    const drainEval = evaluateComputeWindows(windows, new Date(Date.UTC(2026, 5, 2, 6, 58, 30)), {
      defaultMode: 'paused',
    });
    assert.equal(drainEval.mode, 'eco');
    assert.equal(drainEval.stageState, 'draining');
    assert.equal(toHeaderStageState(drainEval.stageState), 'STAGE_DRAINING');
    assert.equal(drainEval.secondsUntilTransition, 90);

    // Tuesday 2026-06-02 07:00:00 UTC -> window closed -> paused
    const pausedEval = evaluateComputeWindows(windows, new Date(Date.UTC(2026, 5, 2, 7, 0, 0)), {
      defaultMode: 'paused',
    });
    assert.equal(pausedEval.mode, 'paused');
    assert.equal(pausedEval.stageState, 'paused');
    assert.equal(toHeaderStageState(pausedEval.stageState), 'STAGE_PAUSED');
  });

  it('Test 5: Negative E2E Security — SSRF Blocking (agent: false), Loopback DNS-Rebinding, Non-Loopback Auth, & STAGE_DRAINING Voucher Preservation', async () => {
    const MODEL_ID = 'tensorfold/qwen-32b';
    let currentNowMs = Date.UTC(2026, 5, 1, 12, 0, 0);
    let privateTargetHits = 0;
    let engine;
    let serve;
    const hop1Keys = generateRelayKeyPair();
    const hop2Keys = generateRelayKeyPair();
    const issuerKeys = generateVoucherIssuerKeys(2048);

    try {
      engine = await startMockEngineServer({
        backend: 'cuda',
        model: MODEL_ID,
        expiresAt: Math.floor(currentNowMs / 1000) + 86_400,
        onInference: async (_req, _body, res) => {
          privateTargetHits += 1;
          res.writeHead(200, { 'content-type': 'application/json; charset=utf-8' });
          res.end(JSON.stringify({
            id: 'chatcmpl-voucher-ok',
            object: 'chat.completion',
            model: MODEL_ID,
            choices: [{ index: 0, message: { role: 'assistant', content: 'voucher-preserved-ok' }, finish_reason: 'stop' }],
          }));
        },
      });

      // 5a. SSRF blocking in TensorFoldEngineClient (literal metadata/loopback + repeated DNS-rebind with agent: false)
      const metaClient = new TensorFoldEngineClient({ baseUrl: 'http://169.254.169.254', timeoutMs: 2000 });
      await assert.rejects(() => metaClient.getCapabilities(), (err) => err instanceof BlockedAddressError);
      await assert.rejects(() => metaClient.getCapabilities(), (err) => err instanceof BlockedAddressError);

      const loopbackClient = new TensorFoldEngineClient({ baseUrl: engine.url, timeoutMs: 2000 });
      await assert.rejects(() => loopbackClient.getCapabilities(), (err) => err instanceof BlockedAddressError);

      let engineLookupCalls = 0;
      const rebindClient = new TensorFoldEngineClient({
        baseUrl: `http://rebind-engine.mesh.test:${engine.port}`,
        timeoutMs: 2000,
        lookup: async () => {
          engineLookupCalls += 1;
          return engineLookupCalls === 1
            ? [{ address: '169.254.169.254', family: 4 }]
            : [{ address: '127.0.0.1', family: 4 }];
        },
      });
      await assert.rejects(() => rebindClient.getCapabilities(), (err) => err instanceof BlockedAddressError);
      await assert.rejects(() => rebindClient.getCapabilities(), (err) => err instanceof BlockedAddressError);
      assert.equal(engineLookupCalls, 2);

      // 5b. SSRF blocking in HttpStageTransport (literal metadata/loopback + repeated DNS-rebind with agent: false)
      const dummyFrame = encodeActivationFrame({
        circuitId: new Uint8Array(16).fill(7),
        stageFrom: 0,
        stageTo: 0,
        posOffset: 0,
        seqLen: 1,
        dModel: SWARM_D_MODEL,
        dtype: TF_ACT_DTYPE.BF16,
        payload: encodeBf16(makeInitialActivations(1)),
      });
      const dummyPeerKey = generateWitnessKeyPair();
      const basePeer = {
        peerId: 'ssrf-peer-0',
        backend: 'cuda',
        region: 'us-east',
        stageIndex: 0,
        stageState: 'active',
        freeMemMib: 32_768,
        ecoMode: false,
        rttMs: 10,
        witnessVerified: true,
        signingPubkeyHex: dummyPeerKey.publicKeyHex,
        tokensPerSec: 100,
        lastSeenMs: Date.now(),
      };

      const strictTransport = new HttpStageTransport();
      await assert.rejects(
        () => strictTransport.executeHop({ ...basePeer, endpoint: 'http://169.254.169.254' }, dummyFrame, 2000),
        (err) => err instanceof BlockedAddressError,
      );
      await assert.rejects(
        () => strictTransport.executeHop({ ...basePeer, endpoint: engine.url }, dummyFrame, 2000),
        (err) => err instanceof BlockedAddressError,
      );

      let hopLookupCalls = 0;
      const rebindTransport = new HttpStageTransport({
        lookup: async () => {
          hopLookupCalls += 1;
          return hopLookupCalls === 1
            ? [{ address: '169.254.169.254', family: 4 }]
            : [{ address: '127.0.0.1', family: 4 }];
        },
      });
      await assert.rejects(
        () => rebindTransport.executeHop({ ...basePeer, endpoint: `http://rebind-hop.mesh.test:${engine.port}` }, dummyFrame, 2000),
        (err) => err instanceof BlockedAddressError,
      );
      await assert.rejects(
        () => rebindTransport.executeHop({ ...basePeer, endpoint: `http://rebind-hop.mesh.test:${engine.port}` }, dummyFrame, 2000),
        (err) => err instanceof BlockedAddressError,
      );
      assert.equal(hopLookupCalls, 2);

      // 5c. SSRF blocking + AAD timestamped replay TTL invariants in ObliviousRelay
      const relayNonceCache = new BoundedNonceCache({ maxEntries: 100, ttlMs: 120_000 });
      const metaRelay = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'http://169.254.169.254/latest/meta-data',
        workerTarget: 'https://worker.mesh.example/v1/chat/completions',
        encryptedWorkerPayload: new Uint8Array([1, 2, 3]),
      });
      try {
        await assert.rejects(
          () => openHop1Envelope(hop1Keys.privateKey, metaRelay.envelope, { nonceCache: relayNonceCache }),
          (err) => err instanceof ObliviousRelayError && err.code === 'BlockedTarget',
        );
      } finally {
        metaRelay.zeroize();
      }

      const loopbackRelay = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'https://hop2.mesh.example/relay/hop2',
        workerTarget: `${engine.url}/v1/chat/completions`,
        encryptedWorkerPayload: new Uint8Array([4, 5, 6]),
      });
      try {
        const hop1Opened = await openHop1Envelope(hop1Keys.privateKey, loopbackRelay.envelope, {
          nonceCache: relayNonceCache,
          lookupFn: async () => [{ address: '93.184.216.34', family: 4 }],
        });
        await assert.rejects(
          () => openHop2Envelope(hop2Keys.privateKey, hop1Opened.innerEnvelope, { nonceCache: relayNonceCache }),
          (err) => err instanceof ObliviousRelayError && err.code === 'BlockedTarget',
        );
      } finally {
        loopbackRelay.zeroize();
      }

      const staleRelay = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'https://hop2.mesh.example/relay/hop2',
        workerTarget: 'https://worker.mesh.example/v1/chat/completions',
        encryptedWorkerPayload: new Uint8Array([7, 8, 9]),
        createdAtMs: Date.now() - 120_000,
      });
      try {
        const shortTtlCache = new BoundedNonceCache({ maxEntries: 100, ttlMs: 60_000 });
        await assert.rejects(
          () => openHop1Envelope(hop1Keys.privateKey, staleRelay.envelope, { nonceCache: shortTtlCache }),
          (err) => err instanceof ObliviousRelayError && err.code === 'InvalidConfig',
        );
        await assert.rejects(
          () => openHop1Envelope(hop1Keys.privateKey, staleRelay.envelope, { nonceCache: relayNonceCache }),
          (err) => err instanceof ObliviousRelayError && err.code === 'EnvelopeExpired',
        );
      } finally {
        staleRelay.zeroize();
      }
      assert.equal(privateTargetHits, 0);

      // 5d. Non-loopback bind without auth fails closed
      assert.throws(
        () => new TensorFoldServe({
          config: {
            host: '0.0.0.0',
            port: 0,
            backends: [{ id: 'b1', kind: 'http', baseUrl: engine.url, allowPrivateAddresses: true, models: [MODEL_ID] }],
          },
        }),
        (err) => err instanceof ServeConfigError && err.code === 'AuthRequiredForPublicBind',
      );

      // 5e. Loopback DNS-rebinding rejection (421) + STAGE_DRAINING returns 503 BEFORE burning blind voucher
      serve = new TensorFoldServe({
        now: () => currentNowMs,
        logger: new ZeroLogLogger({ service: 'tensorfold-e2e-neg', sink: () => {} }),
        config: {
          host: '127.0.0.1',
          port: 0,
          auth: {
            blindVouchers: {
              scopedKeys: [{ tierId: 'pro-tier', epoch: 1, publicKey: issuerKeys.publicKey }],
              maxSpentEntries: 100,
            },
          },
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
          defaultComputeMode: 'paused',
          backends: [
            {
              id: 'cuda-neg-backend',
              kind: 'http',
              baseUrl: engine.url,
              allowPrivateAddresses: true,
              models: [MODEL_ID],
              backendHint: 'cuda',
            },
          ],
        },
      });
      const serveAddr = await serve.start();

      // Rejects non-loopback Host header on loopback listener with 421
      const rebindHostRes = await httpRequest({
        url: `${serveAddr.url}/healthz`,
        headers: { host: `evil.example:${serveAddr.port}` },
      });
      assert.equal(rebindHostRes.status, 421);
      assert.equal(JSON.parse(rebindHostRes.text).error.code, 'invalid_host');

      // Mint a single-use blind voucher and send it during STAGE_DRAINING
      const { blinded, state: blindState } = createBlindedVoucherRequest(issuerKeys.publicKey, 'pro-tier', 1);
      const blindSig = signBlindedVoucher(issuerKeys.privateKey, blinded);
      const voucher = unblindVoucherSignature(blindState, blindSig);
      blindState.zeroize();
      const voucherHeader = encodeVoucherHeader(voucher);

      currentNowMs = Date.UTC(2026, 5, 1, 22, 59, 0); // 60s before 23:00 close -> STAGE_DRAINING
      const drainRes = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-voucher': voucherHeader,
        },
        body: JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: 'during drain' }] }),
      });
      assert.equal(drainRes.status, 503);
      assert.equal(drainRes.headers['x-tensorfold-stage-state'], 'STAGE_DRAINING');
      assert.equal(serve.authenticator.spentVoucherCount, 0);

      // Return to STAGE_ACTIVE -> exact same voucher MUST still succeed (never burned during draining!)
      currentNowMs = Date.UTC(2026, 5, 1, 12, 0, 0);
      const activeRes = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-voucher': voucherHeader,
        },
        body: JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: 'after active' }] }),
      });
      assert.equal(activeRes.status, 200);
      assert.equal(JSON.parse(activeRes.text).choices[0].message.content, 'voucher-preserved-ok');
      assert.equal(serve.authenticator.spentVoucherCount, 1);
      assert.equal(privateTargetHits, 1);

      // Replaying the now-spent voucher fails with 401 voucher_already_spent
      const spentRes = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-voucher': voucherHeader,
        },
        body: JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: 'replay' }] }),
      });
      assert.equal(spentRes.status, 401);
      assert.equal(JSON.parse(spentRes.text).error.code, 'voucher_already_spent');
    } finally {
      hop1Keys.zeroize();
      hop2Keys.zeroize();
      if (serve) await serve.stop();
      if (engine) await engine.close();
    }
  });

  it('Test 6: Mounted adapterHandlers + Multi-Backend E2EE Affinity + SwarmPeerDirectory & Swarm Chat Bridge', async () => {
    const MODEL_ID = 'tensorfold/multi-e2e-70b';
    let currentNowMs = Date.UTC(2026, 5, 1, 12, 0, 0);
    const witnessKeyA = generateWitnessKeyPair();
    const e2eKeyA = generateE2eKeyPair();
    const witnessDigestA = '1'.repeat(64);
    const witnessKeyB = generateWitnessKeyPair();
    const e2eKeyB = generateE2eKeyPair();
    const witnessDigestB = '2'.repeat(64);
    const hopWitnessKey = generateWitnessKeyPair();
    const buyerKeyA = generateE2eKeyPair();
    const buyerKeyB = generateE2eKeyPair();

    let engineA;
    let engineB;
    let serve;
    let bridgeServer;
    let hitsA = 0;
    let hitsB = 0;

    function makeE2eInferenceHandler(backendLabel, e2eKey, witnessDigest, onHit) {
      return async (req, body, res) => {
        onHit();
        const buyerEpkHex = req.headers['x-tensorfold-buyer-epk'];
        const respSaltHex = req.headers['x-tensorfold-response-salt'];
        assert.ok(typeof buyerEpkHex === 'string' && typeof respSaltHex === 'string');
        const opened = openRequest(
          e2eKey.privateKey,
          e2eKey.publicKey,
          new Uint8Array(Buffer.from(buyerEpkHex, 'hex')),
          '/v1/chat/completions',
          MODEL_ID,
          witnessDigest,
          new Uint8Array(body.buffer, body.byteOffset, body.byteLength),
        );
        let respKey;
        try {
          const parsed = JSON.parse(Buffer.from(opened.plaintext).toString('utf8'));
          respKey = deriveResponseSessionKey(opened.keys.respKey, new Uint8Array(Buffer.from(respSaltHex, 'hex')));
          const sealed = sealResponse(
            respKey,
            200,
            0n,
            true,
            new Uint8Array(Buffer.from(JSON.stringify({
              handledBy: backendLabel,
              echoedPrompt: parsed.messages[0].content,
            }), 'utf8')),
          );
          res.writeHead(200, {
            'content-type': 'application/octet-stream',
            'content-length': String(sealed.byteLength),
            'x-tensorfold-e2e-v4': '1',
            'x-tensorfold-response-salt': respSaltHex,
          });
          res.end(Buffer.from(sealed));
        } finally {
          opened.keys.zeroize();
          if (respKey) respKey.fill(0);
        }
      };
    }

    try {
      const expiresAt = Math.floor(currentNowMs / 1000) + 86_400;
      engineA = await startMockEngineServer({
        backend: 'cuda',
        model: MODEL_ID,
        witnessKey: witnessKeyA,
        e2eKey: e2eKeyA,
        witnessDigest: witnessDigestA,
        instanceHex: 'a'.repeat(32),
        expiresAt,
        onInference: makeE2eInferenceHandler('backend-a', e2eKeyA, witnessDigestA, () => { hitsA += 1; }),
      });
      engineB = await startMockEngineServer({
        backend: 'mlx_tf',
        model: MODEL_ID,
        witnessKey: witnessKeyB,
        e2eKey: e2eKeyB,
        witnessDigest: witnessDigestB,
        instanceHex: 'b'.repeat(32),
        expiresAt,
        onInference: makeE2eInferenceHandler('backend-b', e2eKeyB, witnessDigestB, () => { hitsB += 1; }),
      });

      const antseedAdapter = new AntseedAdapter();
      const gonkaAdapter = new GonkaAdapter();
      let antseedHttp;
      let gonkaHttp;

      const swarmHopHandler = createSwarmHopHandler({
        stageIndex: 0,
        executor: createReferenceStageExecutor({ isFinalStage: true, tokenPrefix: 'bridge_' }),
        witness: {
          signer: hopWitnessKey,
          witnessDigestHex: SWARM_WITNESS_DIGEST,
          instanceHex: SWARM_INSTANCE_HEX,
          epoch: 11,
        },
      });

      serve = new TensorFoldServe({
        now: () => currentNowMs,
        logger: new ZeroLogLogger({ service: 'tensorfold-e2e-mounted', sink: () => {} }),
        adapterHandlers: [
          {
            name: 'antseed',
            handleRequest(req, res) {
              antseedHttp ??= antseedAdapter.createHttpHandler(serve);
              return antseedHttp(req, res);
            },
          },
          {
            name: 'gonka',
            handleRequest(req, res) {
              gonkaHttp ??= gonkaAdapter.createHttpHandler(serve);
              return gonkaHttp(req, res);
            },
          },
          {
            name: 'swarm-hop',
            async handleRequest(req, res) {
              const reqPath = (req.url ?? '').split('?')[0];
              if (reqPath !== '/v1/swarm/hop') return false;
              await swarmHopHandler(req, res);
              return true;
            },
          },
        ],
        config: {
          host: '127.0.0.1',
          port: 0,
          e2ePassThrough: true,
          zeroLog: true,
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
          defaultComputeMode: 'paused',
          backends: [
            {
              id: 'backend-a',
              kind: 'http',
              baseUrl: engineA.url,
              allowPrivateAddresses: true,
              models: [MODEL_ID],
              backendHint: 'cuda',
            },
            {
              id: 'backend-b',
              kind: 'http',
              baseUrl: engineB.url,
              allowPrivateAddresses: true,
              models: [MODEL_ID],
              backendHint: 'mlx_tf',
            },
          ],
        },
      });
      const serveAddr = await serve.start();

      // 6a. Mounted AntseedAdapter & GonkaAdapter routes serve on the exact same TensorFoldServe port
      const antseedDesc = await httpRequest({ url: `${serveAddr.url}/v1/adapter/antseed/descriptor` });
      assert.equal(antseedDesc.status, 200);
      assert.equal(JSON.parse(antseedDesc.text).network, 'antseed');

      const antseedReady = await httpRequest({ url: `${serveAddr.url}/v1/adapter/antseed/status` });
      assert.equal(antseedReady.status, 200);
      assert.equal(JSON.parse(antseedReady.text).status, 'ready');

      const gonkaDesc = await httpRequest({ url: `${serveAddr.url}/v1/adapter/gonka/descriptor` });
      assert.equal(gonkaDesc.status, 200);
      assert.equal(JSON.parse(gonkaDesc.text).network, 'gonka');

      const gonkaWitness = await httpRequest({ url: `${serveAddr.url}/v1/adapter/gonka/witness?model=${encodeURIComponent(MODEL_ID)}` });
      assert.equal(gonkaWitness.status, 200);

      // Loopback Host guard protects mounted adapters too
      const evilAdapterHost = await httpRequest({
        url: `${serveAddr.url}/v1/adapter/antseed/descriptor`,
        headers: { host: `evil.example:${serveAddr.port}` },
      });
      assert.equal(evilAdapterHost.status, 421);

      // 6b. Multi-backend /v1/e2e/key -> X-TensorFold-Backend-Id affinity routes ciphertext to exact matching backend
      async function sendAffinityE2eRequest(backendId, buyerKey, expectedWitnessKey, expectedWitnessDigest, promptText) {
        const keyRes = await httpRequest({
          url: `${serveAddr.url}/v1/e2e/key?model=${encodeURIComponent(MODEL_ID)}&backend_id=${encodeURIComponent(backendId)}`,
        });
        assert.equal(keyRes.status, 200);
        assert.equal(keyRes.headers['x-tensorfold-backend-id'], backendId);
        const verified = verifyEngineE2eKeyAnnouncement(JSON.parse(keyRes.text), {
          expectedWitness: expectedWitnessDigest,
          expectedSigningPubkey: expectedWitnessKey.publicKeyHex,
          nowSeconds: Math.floor(currentNowMs / 1000),
        });
        assert.equal(verified.ok, true);

        const respSalt = new Uint8Array(randomBytes(16));
        const respSaltHex = Buffer.from(respSalt).toString('hex');
        const sealedReq = sealRequest(
          buyerKey.privateKey,
          buyerKey.publicKey,
          verified.e2ePublicKey,
          '/v1/chat/completions',
          MODEL_ID,
          verified.announcement.witness,
          new Uint8Array(Buffer.from(JSON.stringify({
            model: MODEL_ID,
            messages: [{ role: 'user', content: promptText }],
          }), 'utf8')),
        );
        let respKey;
        try {
          const infRes = await httpRequest({
            url: `${serveAddr.url}/v1/chat/completions`,
            method: 'POST',
            headers: {
              'content-type': 'application/octet-stream',
              'x-tensorfold-model': MODEL_ID,
              'x-tensorfold-e2e-v4': '1',
              'x-tensorfold-buyer-epk': buyerKey.publicKeyHex,
              'x-tensorfold-response-salt': respSaltHex,
              'x-tensorfold-backend-id': backendId,
              'x-tensorfold-witness': verified.announcement.witness,
            },
            body: sealedReq.sealed,
          });
          assert.equal(infRes.status, 200);
          assert.equal(infRes.headers['x-tensorfold-backend-id'], backendId);
          respKey = deriveResponseSessionKey(sealedReq.keys.respKey, respSalt);
          const plain = openResponse(
            respKey,
            200,
            0n,
            true,
            new Uint8Array(infRes.body.buffer, infRes.body.byteOffset, infRes.body.byteLength),
          );
          return JSON.parse(Buffer.from(plain).toString('utf8'));
        } finally {
          sealedReq.keys.zeroize();
          if (respKey) respKey.fill(0);
        }
      }

      const respB = await sendAffinityE2eRequest('backend-b', buyerKeyB, witnessKeyB, witnessDigestB, 'route-to-b');
      assert.deepEqual(respB, { handledBy: 'backend-b', echoedPrompt: 'route-to-b' });
      assert.equal(hitsB, 1);
      assert.equal(hitsA, 0);

      const respA = await sendAffinityE2eRequest('backend-a', buyerKeyA, witnessKeyA, witnessDigestA, 'route-to-a');
      assert.deepEqual(respA, { handledBy: 'backend-a', echoedPrompt: 'route-to-a' });
      assert.equal(hitsA, 1);
      assert.equal(hitsB, 1);

      const unknownAffinity = await httpRequest({
        url: `${serveAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-tensorfold-backend-id': 'backend-missing',
        },
        body: JSON.stringify({ model: MODEL_ID, messages: [{ role: 'user', content: 'miss' }] }),
      });
      assert.equal(unknownAffinity.status, 404);
      assert.equal(JSON.parse(unknownAffinity.text).error.code, 'backend_not_found');

      // 6c. SwarmPeerDirectory + mounted createSwarmHopHandler + createSwarmChatBridge (JSON + SSE)
      const bridgeManifest = {
        version: 1,
        modelId: 'tensorfold/swarm-bridge-8b',
        modelCommitSha: 'f'.repeat(40),
        totalLayers: 32,
        dModel: SWARM_D_MODEL,
        createdAtMs: 1_765_000_000_000,
        stages: [
          {
            stageIndex: 0,
            startLayer: 0,
            endLayer: 31,
            minVramMib: 16_000,
            preferredBackends: ['cuda'],
            requiredDtypeWan: 'int8_blk64',
            requiredDtypeLan: 'bf16',
            weightShardSha256: '9'.repeat(64),
          },
        ],
      };
      validateSwarmManifest(bridgeManifest);

      const hopNowMs = Date.now();
      const signedPeerAd = signPeerAdvertisement(
        {
          peerId: 'mounted-hop-s0',
          endpoint: serveAddr.url,
          backend: 'cuda',
          region: 'local',
          stageIndex: 0,
          stageState: 'active',
          freeMemMib: 32_768,
          ecoMode: false,
          rttMs: 5,
          witnessVerified: true,
          signingPubkeyHex: hopWitnessKey.publicKeyHex,
          tokensPerSec: 180,
          lastSeenMs: hopNowMs,
        },
        hopWitnessKey.privateKey,
        { issuedAtMs: hopNowMs, ttlMs: 60_000 },
      );
      const directory = new SwarmPeerDirectory({ allowedPublicKeys: [hopWitnessKey.publicKeyHex] });
      directory.upsert(signedPeerAd, hopNowMs);
      const bridgeRouter = new SwarmRouter();
      const synced = directory.syncToRouter(bridgeRouter, hopNowMs);
      assert.equal(synced.registered, 1);

      const bridgeCoordinator = new SwarmPipelineCoordinator(
        bridgeManifest,
        bridgeRouter,
        new HttpStageTransport({ allowPrivateAddresses: true }),
        {
          hopTimeoutMs: 1000,
          waveSize: 2,
          shadowSampleRate: 0,
          probeRate: 0,
          requireWitnessReceipts: true,
        },
      );
      const chatBridgeHandler = createSwarmChatBridge({
        coordinator: bridgeCoordinator,
        modelId: bridgeManifest.modelId,
        encodePrompt: () => ({
          promptTokens: 2,
          initialActivations: makeInitialActivations(2),
        }),
      });
      bridgeServer = http.createServer((req, res) => { void chatBridgeHandler(req, res); });
      const bridgeAddr = await listenTcp(bridgeServer);

      const bridgeJsonRes = await httpRequest({
        url: `${bridgeAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model: bridgeManifest.modelId,
          messages: [{ role: 'user', content: 'hello swarm bridge' }],
          max_tokens: 3,
          stream: false,
        }),
      });
      assert.equal(bridgeJsonRes.status, 200);
      assert.equal(bridgeJsonRes.headers['x-tensorfold-swarm-stages'], '1');
      assert.equal(JSON.parse(bridgeJsonRes.text).choices[0].message.content, 'bridge_0bridge_1bridge_2');

      const bridgeSseRes = await httpRequest({
        url: `${bridgeAddr.url}/v1/chat/completions`,
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model: bridgeManifest.modelId,
          messages: [{ role: 'user', content: 'stream swarm bridge' }],
          max_tokens: 3,
          stream: true,
        }),
      });
      assert.equal(bridgeSseRes.status, 200);
      assert.match(bridgeSseRes.headers['content-type'] ?? '', /^text\/event-stream/);
      assert.match(bridgeSseRes.text, /data: \[DONE\]/);
      let streamedContent = '';
      for (const line of bridgeSseRes.text.split('\n')) {
        if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
        const chunk = JSON.parse(line.slice(6));
        streamedContent += chunk.choices?.[0]?.delta?.content ?? '';
      }
      assert.equal(streamedContent, 'bridge_0bridge_1bridge_2');

      // 6d. STAGE_DRAINING flips mounted AntseedAdapter status from 200 to 503
      currentNowMs = Date.UTC(2026, 5, 1, 22, 59, 0);
      const antseedDraining = await httpRequest({ url: `${serveAddr.url}/v1/adapter/antseed/status` });
      assert.equal(antseedDraining.status, 503);
      assert.equal(antseedDraining.headers['x-tensorfold-stage-state'], 'draining');
      assert.ok(Number(antseedDraining.headers['retry-after']) >= 1);
      assert.equal(JSON.parse(antseedDraining.text).stageState, 'STAGE_DRAINING');

      const drainingKey = await httpRequest({ url: `${serveAddr.url}/v1/e2e/key?model=${encodeURIComponent(MODEL_ID)}` });
      assert.equal(drainingKey.status, 503);
      assert.equal(drainingKey.headers['x-tensorfold-stage-state'], 'STAGE_DRAINING');
    } finally {
      buyerKeyA.zeroize();
      buyerKeyB.zeroize();
      await closeServer(bridgeServer);
      if (serve) await serve.stop();
      if (engineA) await engineA.close();
      if (engineB) await engineB.close();
    }
  });
});
