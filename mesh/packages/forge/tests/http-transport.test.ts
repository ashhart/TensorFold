import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import * as net from 'node:net';
import { chmod, lstat, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import { ZeroLogLogger, generateWitnessKeyPair } from '@tensorfold/core';
import { generateRelayKeyPair, wrapTwoHopEnvelope } from '@tensorfold/privacy';
import { computeCheckpointSha256 } from '../src/aggregator.js';
import { ForgeCoordinator, ForgeCoordinatorError } from '../src/coordinator.js';
import {
  FORGE_HTTP_MAX_BINARY_BYTES,
  FORGE_HTTP_MAX_JSON_BYTES,
  FORGE_RELAY_MAX_REPLY_BYTES,
  ForgeHttpClient,
  ForgeHttpServer,
  ForgeTransportError,
  createForgeHop1RelayServer,
  createForgeObliviousRelayServer,
  decodeRoundCheckpointFrame,
  encodeRoundCheckpointFrame,
} from '../src/http-transport.js';
import { STAGE_ACTIVE, STAGE_DRAINING, STAGE_PAUSED } from '../src/preemption.js';
import {
  decodeRelayRpcRequest,
  deserializeVoucherFromJson,
  encodeRelayRpcRequest,
  mapErrorToHttpStatus,
  raceWithAbort,
} from '../src/http-transport-io.js';
import { signForgeManifest, type ForgeJobManifest } from '../src/manifest.js';
import {
  FORGE_CHECKPOINT_HEADER_BYTES,
  FORGE_MAX_CHECKPOINT_PARAMS,
  FORGE_MAX_FRAME_BYTES,
  ForgeError,
} from '../src/types.js';
import { ForgeWorkerDaemon } from '../src/worker.js';
import { createHash } from 'node:crypto';
import { FORGE_CHECKPOINT_DOMAIN } from '../src/aggregator.js';

const NOW_UNIX = Math.floor(Date.now() / 1000);
const ESCROW = '0x1111111111111111111111111111111111111111';
const PAYOUT = '0x5555555555555555555555555555555555555555';

function makeManifest(): ForgeJobManifest {
  const sponsor = generateWitnessKeyPair();
  return signForgeManifest(
    {
      version: 1,
      jobId: 'http-job-1',
      modelId: 'Qwen/Qwen3-30B-A3B',
      modelCommitSha: 'a'.repeat(40),
      weightsMerkleRoot: 'b'.repeat(64),
      workloadKind: 'quant_slice',
      slotCount: 2,
      slotSpec: { kind: 'quant_slice', layerStart: 0, layerEnd: 3, expertsPerLayer: 4, targetBitWidths: [4] },
      bountyPerSlotUsdc: 1_500_000n,
      escrowContract: ESCROW,
      chainId: 8453,
      maxLeaseMs: 120_000,
      verificationPolicy: {
        maxProxyErr: 0.05,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
      allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
      minFreeMemMib: 4096,
      sponsorPubKeyHex: sponsor.publicKeyHex,
      createdAtUnix: NOW_UNIX - 60,
      expiresAtUnix: NOW_UNIX + 3600,
    },
    sponsor,
  );
}

describe('ForgeHttpServer, ForgeHttpClient, Unix 0600, and 2-hop Oblivious Relay', () => {
  it('completes full claim, heartbeat, binary TF-FORGE/v1 submit, and status over direct HTTP with PoW', async () => {
    const logs: string[] = [];
    const strictLogger = new ZeroLogLogger({ service: 'forge-http-test', onForbiddenKey: 'throw', sink: (l) => logs.push(l) });
    const coord = new ForgeCoordinator({ powSecret: new Uint8Array(32).fill(9), powDifficultyBits: 4, logger: strictLogger });
    const { jobHash } = coord.registerJob(makeManifest());
    const server = new ForgeHttpServer({ coordinator: coord, logger: strictLogger });
    await server.start();
    try {
      const client = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });
      const health = await client.health();
      assert.equal(health.status, 'ok');
      assert.equal(health.powEnabled, true);
      assert.equal(health.jobs, 1);

      const worker = new ForgeWorkerDaemon({ backend: 'cuda', payoutAddress: PAYOUT, client, allowSimulatedExecutor: true, logger: strictLogger });
      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'submitted');
      if (res.status === 'submitted') assert.equal(res.outcome.accepted, true);

      const prog = await client.getJobProgress(jobHash);
      assert.equal(prog.completed, 1);
      assert.equal(prog.open, 1);

      // Verify zero IP / client address leakage in logs
      for (const line of logs) {
        assert.doesNotMatch(line, /127\.0\.0\.1|remoteAddress|x-forwarded-for/i);
      }
    } finally {
      await server.stop();
    }
  });

  it('binds owner-only 0600 Unix socket, executes worker cycle, and unlinks socket on stop', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-sock-'));
    await chmod(dir, 0o700);
    const sockPath = join(dir, 'forge.sock');
    const coord = new ForgeCoordinator();
    const { jobHash } = coord.registerJob(makeManifest());
    const server = new ForgeHttpServer({ coordinator: coord, unixSocketPath: sockPath });
    await server.start();
    try {
      const st = await lstat(sockPath);
      assert.equal(st.isSocket(), true);
      assert.equal(st.mode & 0o777, 0o600);

      const client = new ForgeHttpClient({ unixSocketPath: sockPath });
      const worker = new ForgeWorkerDaemon({ backend: 'mlx_tf', payoutAddress: PAYOUT, client, allowSimulatedExecutor: true });
      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'submitted');
      const prog = await client.getJobProgress(jobHash);
      assert.equal(prog.completed, 1);
    } finally {
      await server.stop();
      await assert.rejects(() => lstat(sockPath));
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('tunnels claims, heartbeats, releases, and binary TF-FORGE/v1 submissions through a real 2-hop oblivious relay', async () => {
    const hop2Keys = generateRelayKeyPair();
    const coord = new ForgeCoordinator({ powSecret: new Uint8Array(32).fill(3), powDifficultyBits: 4 });
    const { jobHash } = coord.registerJob(makeManifest());
    const server = new ForgeHttpServer({
      coordinator: coord,
      relayKeyPair: hop2Keys,
      allowLocalRelayTargets: true,
    });
    const hop1 = createForgeHop1RelayServer({ allowLocalTargets: true });
    await server.start();
    await hop1.start();
    try {
      const client = new ForgeHttpClient({
        baseUrl: server.baseUrl,
        allowPrivateAddresses: true,
        obliviousRelay: {
          hop1Url: hop1.url,
          hop1PubKeyHex: hop1.publicKeyHex,
          hop2PubKeyHex: server.relayPubKeyHex!,
        },
      });
      const health = await client.health();
      assert.equal(health.relayEnabled, true);

      // Run full worker cycle transparently through Hop 1 -> Hop 2 -> Coordinator
      const worker = new ForgeWorkerDaemon({ backend: 'vulkan_tf', payoutAddress: PAYOUT, client, allowSimulatedExecutor: true });
      const res = await worker.runOnce(jobHash);
      assert.equal(res.status, 'submitted');
      if (res.status === 'submitted') assert.equal(res.outcome.accepted, true);

      // Verify explicit claim -> heartbeat -> release over 2-hop relay
      const challenge = await client.getPowChallenge();
      assert.ok(challenge);
      const { solveChallenge } = await import('@tensorfold/privacy');
      const sol = solveChallenge(challenge);
      const lease = await client.claimSlot({
        jobHash, workerAnonId: 'relay-worker-1', backend: 'cuda', freeMemMib: 16384,
        claimRequestId: 'relay-req-1', pow: { challenge, counter: sol.counter },
      });
      assert.ok(lease);
      const hb = await client.heartbeatLease(lease.leaseId, 'relay-worker-1');
      assert.equal(hb.leaseId, lease.leaseId);
      assert.equal(await client.releaseLease(lease.leaseId, 'relay-worker-1'), true);

      const prog = await client.getJobProgress(jobHash);
      assert.equal(prog.completed, 1);
      assert.equal(prog.open, 1);

      // Replaying a captured Hop-1 onion envelope is rejected fail-closed (403)
      const meta = Buffer.from(JSON.stringify({ method: 'GET', path: '/v1/forge/health', headers: {} }), 'utf8');
      const inner = new Uint8Array(4 + meta.byteLength);
      new DataView(inner.buffer).setUint32(0, meta.byteLength, false);
      inner.set(meta, 4);
      const replayWrapped = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hop1.publicKeyHex, 'hex')),
        hop2Pub: hop2Keys.publicKey,
        hop2Target: `${server.baseUrl}/v1/forge/relay`,
        workerTarget: `${server.baseUrl}/v1/forge/relay`,
        encryptedWorkerPayload: inner,
      });
      try {
        const first = await fetch(hop1.url, {
          method: 'POST',
          headers: { 'content-type': 'application/octet-stream' },
          body: Buffer.from(replayWrapped.envelope),
        });
        assert.equal(first.status, 200);
        const second = await fetch(hop1.url, {
          method: 'POST',
          headers: { 'content-type': 'application/octet-stream' },
          body: Buffer.from(replayWrapped.envelope),
        });
        assert.equal(second.status, 403);
      } finally {
        replayWrapped.zeroize();
      }
    } finally {
      await hop1.stop();
      await server.stop();
    }
  });

  it('rejects private/loopback hop2Target at Hop 1 by default (fail-closed SSRF)', async () => {
    const hop2Keys = generateRelayKeyPair();
    const hop1Strict = createForgeHop1RelayServer(); // allowLocalTargets defaults to false
    await hop1Strict.start();
    try {
      const env = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hop1Strict.publicKeyHex, 'hex')),
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'http://127.0.0.1:9999/v1/forge/relay',
        workerTarget: 'http://127.0.0.1:9999/v1/forge/relay',
        encryptedWorkerPayload: new Uint8Array([1, 2, 3]),
      });
      try {
        const res = await fetch(hop1Strict.url, {
          method: 'POST',
          headers: { 'content-type': 'application/octet-stream' },
          body: Buffer.from(env.envelope),
        });
        assert.equal(res.status, 403);
      } finally {
        env.zeroize();
      }
    } finally {
      await hop1Strict.stop();
    }
  });

  it('blocks private/loopback/metadata SSRF origins before calling fetch (stubbed fetch rejects)', async () => {
    let fetchCalls = 0;
    const rejectingFetch: typeof globalThis.fetch = async () => {
      fetchCalls++;
      throw new Error('unexpected fetch call');
    };

    const blockedUrls = [
      'http://127.0.0.1:8080',
      'http://169.254.169.254',
      'http://10.0.0.5:9000',
      'http://[::1]:8080',
      'http://localhost:8080',
    ];
    for (const url of blockedUrls) {
      const client = new ForgeHttpClient({ baseUrl: url, fetchImpl: rejectingFetch });
      await assert.rejects(
        () => client.health(),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'BlockedOrigin',
      );
    }

    // DNS rebinding to private RFC1918 IP blocked before fetch
    const dnsClient = new ForgeHttpClient({
      baseUrl: 'https://forge.example.com',
      lookup: async () => [{ address: '10.20.30.40', family: 4 }],
      fetchImpl: rejectingFetch,
    });
    await assert.rejects(
      () => dnsClient.health(),
      (e: unknown) =>
        e instanceof ForgeTransportError &&
        e.code === 'BlockedOrigin' &&
        e.message === 'Origin address blocked by egress policy' &&
        !e.message.includes('10.20.30.40') &&
        !e.message.includes('forge.example.com'),
    );
    assert.equal(fetchCalls, 0);
  });

  it('rejects oversize requests with HTTP 413 and does not stall on non-settling body.cancel()', async () => {
    const coord = new ForgeCoordinator();
    const server = new ForgeHttpServer({ coordinator: coord });
    await server.start();
    try {
      // Oversize JSON (> 256 KiB) -> 413
      const bigJson = 'x'.repeat(FORGE_HTTP_MAX_JSON_BYTES + 1024);
      const r1 = await fetch(`${server.baseUrl}/v1/forge/claims`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: bigJson,
      });
      assert.equal(r1.status, 413);

      // Oversize binary submit declared via Content-Length (> 16 MiB) -> immediate 413
      const status413 = await new Promise<number>((resolve, reject) => {
        const u = new URL(`${server.baseUrl}/v1/forge/submit`);
        const req = http.request({
          hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST',
          headers: {
            'content-type': 'application/octet-stream',
            'content-length': String(FORGE_HTTP_MAX_BINARY_BYTES + 1),
            'x-forge-lease-id': 'a'.repeat(32),
            'x-forge-worker-id': 'w1',
          },
        }, (res) => { res.resume(); resolve(res.statusCode ?? 0); });
        req.on('error', reject);
        req.write(Buffer.alloc(64));
      });
      assert.equal(status413, 413);

      // Client must fire-and-forget non-settling cancel() on oversize response without hanging
      let cancelCalled = false;
      const fakeFetch: typeof globalThis.fetch = async () => {
        const stream = new ReadableStream<Uint8Array>({
          pull(controller) {
            controller.enqueue(new Uint8Array(FORGE_HTTP_MAX_JSON_BYTES + 16));
          },
          cancel() {
            cancelCalled = true;
            return new Promise<void>(() => {}); // intentionally never settles
          },
        });
        return new Response(stream, { status: 200, headers: { 'content-type': 'application/json' } });
      };
      const client = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        timeoutMs: 2_000,
        fetchImpl: fakeFetch,
      });
      const t0 = Date.now();
      await assert.rejects(
        () => client.health(),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'PayloadTooLarge',
      );
      assert.equal(cancelCalled, true);
      assert.ok(Date.now() - t0 < 500, 'Non-settling cancel() must not block oversize rejection');
    } finally {
      await server.stop();
    }
  });

  it('enforces finite timeout on stalled upstream server', async () => {
    const heldResponses: http.ServerResponse[] = [];
    const stallServer = http.createServer((_req, res) => { heldResponses.push(res); });
    await new Promise<void>((resolve) => stallServer.listen(0, '127.0.0.1', resolve));
    const port = (stallServer.address() as { port: number }).port;
    try {
      const client = new ForgeHttpClient({
        baseUrl: `http://127.0.0.1:${port}`,
        allowPrivateAddresses: true,
        timeoutMs: 100,
      });
      const t0 = Date.now();
      await assert.rejects(
        () => client.health(),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'Timeout',
      );
      assert.ok(Date.now() - t0 < 1000, 'Timeout must reject promptly');
    } finally {
      for (const r of heldResponses) r.destroy();
      await new Promise<void>((resolve) => stallServer.close(() => resolve()));
    }
  });

  it('pins DNS in node:http without globalThis.fetch, avoids client Hop-2 DNS leak, and rejects query/hash baseUrl', async () => {
    const coord = new ForgeCoordinator();
    const server = new ForgeHttpServer({ coordinator: coord, allowedHosts: ['pinned.example.test', '127.0.0.1'] });
    await server.start();
    const port = Number(new URL(server.baseUrl).port);

    const origFetch = globalThis.fetch;
    let globalFetchCalls = 0;
    globalThis.fetch = async () => {
      globalFetchCalls++;
      throw new Error('globalThis.fetch must not be called when fetchImpl is omitted');
    };
    try {
      let lookupCalls = 0;
      const client = new ForgeHttpClient({
        baseUrl: `http://pinned.example.test:${port}`,
        allowPrivateAddresses: true,
        lookup: async () => {
          lookupCalls++;
          if (lookupCalls > 1) throw new Error('DNS rebinding TOCTOU second lookup');
          return [{ address: '127.0.0.1', family: 4 }];
        },
      });
      const h = await client.health();
      assert.equal(h.status, 'ok');
      assert.equal(lookupCalls, 1);
      assert.equal(globalFetchCalls, 0);

      // Query/hash on baseUrl rejected
      assert.throws(
        () => new ForgeHttpClient({ baseUrl: 'https://coord.example.com?evil=1' }),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig',
      );
      assert.throws(
        () => new ForgeHttpClient({ baseUrl: 'https://coord.example.com#frag' }),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig',
      );

      // sendViaRelay MUST NOT resolve hop2TargetUrl via DNS, and MUST resolve hop1Url at most once!
      const lookedUpHosts: string[] = [];
      const hop1Keys = generateRelayKeyPair();
      const hop2Keys = generateRelayKeyPair();
      const relayClient = new ForgeHttpClient({
        lookup: async (host) => {
          lookedUpHosts.push(host);
          return [{ address: '93.184.216.34', family: 4 }];
        },
        fetchImpl: async () => new Response(new Uint8Array(0), { status: 502 }),
        obliviousRelay: {
          hop1Url: 'https://hop1.example.com/v1/forge/relay/hop1',
          hop1PubKeyHex: Buffer.from(hop1Keys.publicKey).toString('hex'),
          hop2PubKeyHex: Buffer.from(hop2Keys.publicKey).toString('hex'),
          hop2TargetUrl: 'https://hidden-hop2.example.com/v1/forge/relay',
        },
      });
      await assert.rejects(() => relayClient.health(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'RelayError');
      assert.deepEqual(lookedUpHosts, ['hop1.example.com']);

      // Syntactic private hop2TargetUrl is still blocked locally without DNS!
      lookedUpHosts.length = 0;
      const blockedHop2Client = new ForgeHttpClient({
        lookup: async (host) => { lookedUpHosts.push(host); return [{ address: '93.184.216.34', family: 4 }]; },
        fetchImpl: async () => new Response(new Uint8Array(0), { status: 200 }),
        obliviousRelay: {
          hop1Url: 'https://hop1.example.com/v1/forge/relay/hop1',
          hop1PubKeyHex: Buffer.from(hop1Keys.publicKey).toString('hex'),
          hop2PubKeyHex: Buffer.from(hop2Keys.publicKey).toString('hex'),
          hop2TargetUrl: 'http://127.0.0.1:9000/v1/forge/relay',
        },
      });
      await assert.rejects(
        () => blockedHop2Client.health(),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'BlockedOrigin' && e.message === 'Origin address blocked by egress policy',
      );
      assert.deepEqual(lookedUpHosts, []);
    } finally {
      globalThis.fetch = origFetch;
      await server.stop();
    }
  });

  it('hardens Hop 1 & Hop 2 relays: zero DNS oracle, tunneled JSON 413, 504 on DNS/upstream timeout, sanitized errors, and key zeroize', async () => {
    const hop2Keys = generateRelayKeyPair();
    const coord = new ForgeCoordinator();
    const server = new ForgeHttpServer({
      coordinator: coord,
      relayKeyPair: hop2Keys,
      allowLocalRelayTargets: false,
    });
    await server.start();
    try {
      // Hop 2 MUST reject external domain workerTarget immediately with 403 and zero hostname reflection (no outbound DNS oracle!).
      const inner = encodeRelayRpcRequest({ method: 'GET', path: '/v1/forge/health', headers: {}, body: new Uint8Array(0) });
      const hop1Tmp = generateRelayKeyPair();
      const { openHop1Envelope } = await import('@tensorfold/privacy');
      const wrappedForHop2 = wrapTwoHopEnvelope({
        hop1Pub: hop1Tmp.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: `${server.baseUrl}/v1/forge/relay`,
        workerTarget: 'https://canary.attacker-oracle.invalid/v1/forge/relay',
        encryptedWorkerPayload: inner,
      });
      const opened1 = await openHop1Envelope(hop1Tmp.privateKey, wrappedForHop2.envelope, { allowLocalTargets: true });
      const oracleRes = await fetch(`${server.baseUrl}/v1/forge/relay`, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(opened1.innerEnvelope),
      });
      assert.equal(oracleRes.status, 403);
      const oracleBody = await oracleRes.text();
      assert.equal(oracleBody.includes('attacker-oracle.invalid'), false);
      wrappedForHop2.zeroize();

      // Tunneled JSON route > FORGE_HTTP_MAX_JSON_BYTES MUST return 413.
      const bigJsonBody = new Uint8Array(FORGE_HTTP_MAX_JSON_BYTES + 128).fill(0x20);
      const bigInner = encodeRelayRpcRequest({
        method: 'POST',
        path: '/v1/forge/claims',
        headers: { 'content-type': 'application/json' },
        body: bigJsonBody,
      });
      const bigWrapped = wrapTwoHopEnvelope({
        hop1Pub: hop1Tmp.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: `${server.baseUrl}/v1/forge/relay`,
        workerTarget: 'https://93.184.216.34/v1/forge/relay',
        encryptedWorkerPayload: bigInner,
      });
      const openedBig = await openHop1Envelope(hop1Tmp.privateKey, bigWrapped.envelope, { allowLocalTargets: true });
      const bigRes = await fetch(`${server.baseUrl}/v1/forge/relay`, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(openedBig.innerEnvelope),
      });
      assert.equal(bigRes.status, 413);
      bigWrapped.zeroize();
    } finally {
      await server.stop();
    }

    // Hop 1 timeout during hanging DNS lookup AND stalled upstream MUST yield 504 (never 502), and blocked hostname MUST NOT leak.
    const hangingDnsRelay = createForgeHop1RelayServer({
      timeoutMs: 60,
      lookupFn: () => new Promise(() => {}),
    });
    await hangingDnsRelay.start();
    try {
      // Double start() rejected
      await assert.rejects(() => hangingDnsRelay.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');

      const dnsHangEnv = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hangingDnsRelay.publicKeyHex, 'hex')),
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'https://slow-dns.example.com/v1/forge/relay',
        workerTarget: 'https://slow-dns.example.com/v1/forge/relay',
        encryptedWorkerPayload: new Uint8Array([1, 2, 3]),
      });
      const dnsTimeoutRes = await fetch(hangingDnsRelay.url, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(dnsHangEnv.envelope),
      });
      assert.equal(dnsTimeoutRes.status, 504);
      dnsHangEnv.zeroize();

      // Blocked hostname sanitized (does NOT reflect secret-internal.corp)
      const blockedEnv = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hangingDnsRelay.publicKeyHex, 'hex')),
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'http://secret-internal.corp:8080/v1/forge/relay',
        workerTarget: 'http://secret-internal.corp:8080/v1/forge/relay',
        encryptedWorkerPayload: new Uint8Array([1, 2, 3]),
      });
      const blockedRes = await fetch(hangingDnsRelay.url, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(blockedEnv.envelope),
      });
      assert.equal(blockedRes.status, 403);
      const blockedText = await blockedRes.text();
      assert.equal(blockedText.includes('secret-internal.corp'), false);
      blockedEnv.zeroize();
    } finally {
      await hangingDnsRelay.stop();
    }
    // Restart after internal keyPair zeroize MUST fail closed
    await assert.rejects(() => hangingDnsRelay.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');

    // Hop 1 stalled upstream -> 504 (not 502) and 204 upstream -> 502
    const held: http.ServerResponse[] = [];
    let send204 = false;
    const stallHop2 = http.createServer((_req, res) => {
      if (send204) { res.writeHead(204); res.end(); return; }
      held.push(res);
    });
    await new Promise<void>((r) => stallHop2.listen(0, '127.0.0.1', r));
    const stallPort = (stallHop2.address() as { port: number }).port;
    const hop1 = createForgeHop1RelayServer({ allowLocalTargets: true, timeoutMs: 70 });
    await hop1.start();
    try {
      const env1 = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hop1.publicKeyHex, 'hex')),
        hop2Pub: hop2Keys.publicKey,
        hop2Target: `http://127.0.0.1:${stallPort}/v1/forge/relay`,
        workerTarget: `http://127.0.0.1:${stallPort}/v1/forge/relay`,
        encryptedWorkerPayload: new Uint8Array([1, 2, 3]),
      });
      const r504 = await fetch(hop1.url, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(env1.envelope),
      });
      assert.equal(r504.status, 504);
      env1.zeroize();

      send204 = true;
      const env2 = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hop1.publicKeyHex, 'hex')),
        hop2Pub: hop2Keys.publicKey,
        hop2Target: `http://127.0.0.1:${stallPort}/v1/forge/relay`,
        workerTarget: `http://127.0.0.1:${stallPort}/v1/forge/relay`,
        encryptedWorkerPayload: new Uint8Array([1, 2, 3]),
      });
      const r502 = await fetch(hop1.url, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(env2.envelope),
      });
      assert.equal(r502.status, 502);
      env2.zeroize();
    } finally {
      for (const h of held) h.destroy();
      await hop1.stop();
      await new Promise<void>((r) => stallHop2.close(() => r()));
    }
  });

  it('enforces Host/CSRF/lease cap/JSON validation, Unix socket non-clobber & 0700 parent checks, and relay/voucher parsing guards', async () => {
    // 1. Unix socket parent dir must be 0700 non-symlink, and MUST NEVER clobber regular file!
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-sock-sec-'));
    try {
      const openDir = join(dir, 'open');
      const { mkdir } = await import('node:fs/promises');
      await mkdir(openDir, { mode: 0o755 });
      await chmod(openDir, 0o755);
      const coord = new ForgeCoordinator();
      const badDirSrv = new ForgeHttpServer({ coordinator: coord, unixSocketPath: join(openDir, 's.sock') });
      await assert.rejects(() => badDirSrv.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');

      const strictDir = join(dir, 'strict');
      await mkdir(strictDir, { mode: 0o700 });
      await chmod(strictDir, 0o700);
      const existingFile = join(strictDir, 'precious.txt');
      await writeFile(existingFile, 'do-not-clobber', 'utf8');
      const clobberSrv = new ForgeHttpServer({ coordinator: coord, unixSocketPath: existingFile });
      await assert.rejects(() => clobberSrv.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');
      assert.equal(await readFile(existingFile, 'utf8'), 'do-not-clobber');

      const symParent = join(dir, 'sym-parent');
      await symlink(strictDir, symParent);
      const symSrv = new ForgeHttpServer({ coordinator: coord, unixSocketPath: join(symParent, 's.sock') });
      await assert.rejects(() => symSrv.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');

      // Failed Unix bind MUST clean up already-started TCP server cleanly (baseUrl reset to '')
      const dualFailSrv = new ForgeHttpServer({
        coordinator: coord,
        host: '127.0.0.1',
        port: 0,
        unixSocketPath: existingFile,
      });
      await assert.rejects(() => dualFailSrv.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');
      assert.equal(dualFailSrv.baseUrl, '');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }

    // 2. Host header DNS-rebinding defense, Content-Type CSRF defense, leaseMs cap, non-object JSON 400
    const coord = new ForgeCoordinator();
    const manifest = makeManifest();
    const { jobHash } = coord.registerJob(manifest);
    const server = new ForgeHttpServer({ coordinator: coord, maxHttpLeaseMs: 15_000 });
    await server.start();
    try {
      // Double start() fails
      await assert.rejects(() => server.start(), (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig');

      // Evil Host header rejected with 403
      const u = new URL(server.baseUrl);
      const evilHostStatus = await new Promise<number>((resolve, reject) => {
        const req = http.request({
          hostname: u.hostname, port: u.port, path: '/v1/forge/health', method: 'GET',
          headers: { host: 'evil-rebind.example:9999' },
        }, (res) => { res.resume(); resolve(res.statusCode ?? 0); });
        req.on('error', reject);
        req.end();
      });
      assert.equal(evilHostStatus, 403);

      // CSRF: POST /v1/forge/claims with text/plain rejected with 415
      const csrfRes = await fetch(`${server.baseUrl}/v1/forge/claims`, {
        method: 'POST',
        headers: { 'content-type': 'text/plain' },
        body: '{}',
      });
      assert.equal(csrfRes.status, 415);

      // Non-object JSON (null, array, primitive) returns 400 (never 500!)
      for (const rawJson of ['null', '[]', '"str"', '42']) {
        const r = await fetch(`${server.baseUrl}/v1/forge/claims`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: rawJson,
        });
        assert.equal(r.status, 400);
      }

      // Untrusted HTTP leaseMs capped to maxHttpLeaseMs (15_000) instead of 7 days!
      const client = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });
      const lease = await client.claimSlot({
        jobHash,
        workerAnonId: 'cap-worker',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'cap-req-1',
        leaseMs: 7 * 24 * 60 * 60 * 1000,
      });
      assert.ok(lease);
      assert.ok(lease.expiresAtMs - lease.leasedAtMs <= 15_000);
    } finally {
      await server.stop();
    }

    // 3. Relay RPC & voucher parsing hardening + amountUsdc > 20 digits cap
    const makeRawRpc = (meta: unknown, body = new Uint8Array(0)): Uint8Array => {
      const m = Buffer.from(JSON.stringify(meta), 'utf8');
      const out = new Uint8Array(4 + m.byteLength + body.byteLength);
      new DataView(out.buffer).setUint32(0, m.byteLength, false);
      out.set(m, 4);
      out.set(body, 4 + m.byteLength);
      return out;
    };
    assert.throws(() => decodeRelayRpcRequest(makeRawRpc({ method: 'GET', path: '/v1/forge/health', headers: 'not-object' })));
    assert.throws(() => decodeRelayRpcRequest(makeRawRpc({ method: 'GET', path: '/v1/forge/health?a=1', headers: {} })));
    assert.throws(() => decodeRelayRpcRequest(makeRawRpc({ method: 'GET', path: '/v1/forge/health%2f..', headers: {} })));
    assert.throws(() => decodeRelayRpcRequest(makeRawRpc({ method: 'GET', path: '/v1/forge/health', headers: {} }, new Uint8Array([1]))));

    assert.throws(
      () => deserializeVoucherFromJson({ tokenHex: 'a'.repeat(64), tierId: 't1', epoch: 1, signatureHex: '1a', extra: true }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => deserializeVoucherFromJson({ tokenHex: 'a'.repeat(64), tierId: 't1', epoch: 1, signatureHex: '0' }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    const hugeUsdcClient = new ForgeHttpClient({
      baseUrl: 'http://127.0.0.1:1',
      allowPrivateAddresses: true,
      fetchImpl: async () => new Response(JSON.stringify({ accepted: true, attestation: { amountUsdc: '9'.repeat(25) } }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    });
    await assert.rejects(
      () => hugeUsdcClient.submitArtifact('a'.repeat(32), 'w1', new Uint8Array([1, 2, 3])),
      (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
    );
  });

  it('supports public domain Hop-2 targets via allowedHosts/relayLookup without OS DNS, enforces Hop-1 Host & Content-Type, validates lease responses, and avoids raceWithAbort unhandled rejections', async () => {
    const hop1Keys = generateRelayKeyPair();
    const hop2Keys = generateRelayKeyPair();
    const coord = new ForgeCoordinator();
    const { openHop1Envelope, openRelayReply } = await import('@tensorfold/privacy');

    // 1. P1-1: Public domain name https://forge.example.com/v1/forge/relay succeeds at Hop 2 via allowedHosts WITHOUT OS DNS,
    //    while unallowlisted attacker probe domains are rejected with 403 and zero hostname reflection!
    const publicServer = new ForgeHttpServer({
      coordinator: coord,
      relayKeyPair: hop2Keys,
      allowLocalRelayTargets: false,
      allowedHosts: ['forge.example.com', '127.0.0.1'],
    });
    await publicServer.start();
    try {
      const innerHealth = encodeRelayRpcRequest({ method: 'GET', path: '/v1/forge/health', headers: {}, body: new Uint8Array(0) });
      const pubWrapped = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'https://forge.example.com/v1/forge/relay',
        workerTarget: 'https://forge.example.com/v1/forge/relay',
        encryptedWorkerPayload: innerHealth,
      });
      const openedPub = await openHop1Envelope(hop1Keys.privateKey, pubWrapped.envelope, {
        lookupFn: async () => [{ address: '93.184.216.34', family: 4 }],
      });
      const pubRes = await fetch(`${publicServer.baseUrl}/v1/forge/relay`, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(openedPub.innerEnvelope),
      });
      assert.equal(pubRes.status, 200);
      const sealedReply = new Uint8Array(await pubRes.arrayBuffer());
      const plainReply = openRelayReply(pubWrapped.replyKey, 0, sealedReply, true);
      assert.ok(Buffer.from(plainReply).toString('utf8').includes('"status":"ok"'));
      pubWrapped.zeroize();

      // Unallowlisted attacker probe domain MUST be rejected with 403 without leaking hostname
      const probeWrapped = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'https://probe.attacker-canary.invalid/v1/forge/relay',
        workerTarget: 'https://probe.attacker-canary.invalid/v1/forge/relay',
        encryptedWorkerPayload: innerHealth,
      });
      const openedProbe = await openHop1Envelope(hop1Keys.privateKey, probeWrapped.envelope, {
        lookupFn: async () => [{ address: '93.184.216.34', family: 4 }],
      });
      const probeRes = await fetch(`${publicServer.baseUrl}/v1/forge/relay`, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(openedProbe.innerEnvelope),
      });
      assert.equal(probeRes.status, 403);
      assert.equal((await probeRes.text()).includes('attacker-canary.invalid'), false);
      probeWrapped.zeroize();

      // Wrong Content-Type at Hop 2 returns 415
      const badCtHop2 = await fetch(`${publicServer.baseUrl}/v1/forge/relay`, {
        method: 'POST',
        headers: { 'content-type': 'text/plain' },
        body: 'not-binary',
      });
      assert.equal(badCtHop2.status, 415);
    } finally {
      await publicServer.stop();
    }

    // 2. P1-1: Explicit options.relayLookup on ForgeHttpServer IS honored (not dead config)
    const relayLookupCalls: string[] = [];
    const customLookupServer = new ForgeHttpServer({
      coordinator: coord,
      relayKeyPair: hop2Keys,
      allowLocalRelayTargets: false,
      relayLookup: async (host) => {
        relayLookupCalls.push(host);
        if (host === 'custom-coord.example.org') return [{ address: '93.184.216.34', family: 4 }];
        throw new Error('blocked');
      },
    });
    await customLookupServer.start();
    try {
      const inner = encodeRelayRpcRequest({ method: 'GET', path: '/v1/forge/health', headers: {}, body: new Uint8Array(0) });
      const w = wrapTwoHopEnvelope({
        hop1Pub: hop1Keys.publicKey,
        hop2Pub: hop2Keys.publicKey,
        hop2Target: 'https://custom-coord.example.org/v1/forge/relay',
        workerTarget: 'https://custom-coord.example.org/v1/forge/relay',
        encryptedWorkerPayload: inner,
      });
      const o1 = await openHop1Envelope(hop1Keys.privateKey, w.envelope, {
        lookupFn: async () => [{ address: '93.184.216.34', family: 4 }],
      });
      const res = await fetch(`${customLookupServer.baseUrl}/v1/forge/relay`, {
        method: 'POST',
        headers: { 'content-type': 'application/octet-stream' },
        body: Buffer.from(o1.innerEnvelope),
      });
      assert.equal(res.status, 200);
      assert.deepEqual(relayLookupCalls, ['custom-coord.example.org']);
      w.zeroize();

      // IPv4-mapped IPv6 loopback Host header [::ffff:127.0.0.1] allowed on default loopback server (P3-6)
      const u = new URL(customLookupServer.baseUrl);
      const mappedStatus = await new Promise<number>((resolve, reject) => {
        const req = http.request({
          hostname: u.hostname, port: u.port, path: '/v1/forge/health', method: 'GET',
          headers: { host: `[::ffff:127.0.0.1]:${u.port}` },
        }, (r) => { r.resume(); resolve(r.statusCode ?? 0); });
        req.on('error', reject);
        req.end();
      });
      assert.equal(mappedStatus, 200);
    } finally {
      await customLookupServer.stop();
    }

    // 3. P2-3: Hop 1 relay enforces Host allowlist (403 on DNS rebinding) AND Content-Type: application/octet-stream (415)
    const hop1 = createForgeHop1RelayServer({ allowLocalTargets: true });
    await hop1.start();
    try {
      const u = new URL(hop1.url);
      const evilHostStatus = await new Promise<number>((resolve, reject) => {
        const req = http.request({
          hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST',
          headers: { host: 'evil-rebind.example:9999', 'content-type': 'application/octet-stream' },
        }, (r) => { r.resume(); resolve(r.statusCode ?? 0); });
        req.on('error', reject);
        req.end(Buffer.from([1, 2, 3]));
      });
      assert.equal(evilHostStatus, 403);

      const wrongCtRes = await fetch(hop1.url, {
        method: 'POST',
        headers: { 'content-type': 'text/plain' },
        body: 'csrf-body',
      });
      assert.equal(wrongCtRes.status, 415);

      const missingCtStatus = await new Promise<number>((resolve, reject) => {
        const req = http.request({
          hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST',
        }, (r) => { r.resume(); resolve(r.statusCode ?? 0); });
        req.on('error', reject);
        req.end(Buffer.from([1, 2, 3]));
      });
      assert.equal(missingCtStatus, 415);
    } finally {
      await hop1.stop();
    }

    // 4. P2-2: ForgeHttpClient validates ForgeSlotLease fields in claimSlot and heartbeatLease
    const badLeases = [
      { leaseId: 'a'.repeat(32), jobHash: 'b'.repeat(64), slotIndex: 0, roundIndex: 0, workloadKind: 'quant_slice', workerAnonId: 'w1', leasedAtMs: 1000, expiresAtMs: 1000, maxDeadlineMs: 2000 },
      { leaseId: 'a'.repeat(32), jobHash: 'b'.repeat(64), slotIndex: -1, roundIndex: 0, workloadKind: 'quant_slice', workerAnonId: 'w1', leasedAtMs: 1000, expiresAtMs: 2000, maxDeadlineMs: 3000 },
      { leaseId: 'a'.repeat(32), jobHash: 'b'.repeat(64), slotIndex: 0, roundIndex: 0, workloadKind: 'quant_slice', workerAnonId: 'w1', leasedAtMs: 'bad', expiresAtMs: 2000, maxDeadlineMs: 3000 },
      { leaseId: 'a'.repeat(32), jobHash: 'b'.repeat(64), slotIndex: 0, roundIndex: 0, workloadKind: 'quant_slice', workerAnonId: 'w1', leasedAtMs: 1000, expiresAtMs: 5000, maxDeadlineMs: 2000 },
    ];
    for (const badLease of badLeases) {
      const badClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(JSON.stringify({ lease: badLease }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      });
      await assert.rejects(
        () => badClient.claimSlot({
          jobHash: 'b'.repeat(64), workerAnonId: 'w1', backend: 'cuda', freeMemMib: 8192, claimRequestId: 'r1',
        }),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );
      await assert.rejects(
        () => badClient.heartbeatLease('a'.repeat(32), 'w1'),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );
    }

    // 5. P2-4: raceWithAbort on already-aborted signal MUST NOT cause unhandledRejection
    let unhandledCount = 0;
    const onUnhandled = (): void => { unhandledCount++; };
    process.on('unhandledRejection', onUnhandled);
    try {
      const ac = new AbortController();
      ac.abort();
      const failingPromise = new Promise<number>((_res, rej) => { setTimeout(() => rej(new Error('late reject')), 5); });
      await assert.rejects(
        () => raceWithAbort(failingPromise, ac.signal),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'Timeout',
      );
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(unhandledCount, 0);
    } finally {
      process.removeListener('unhandledRejection', onUnhandled);
    }
  });

  it('serves verified binary round checkpoints over HTTP, Unix 0600, and 2-hop relay, rejects tampered frames, and supports two-client quorum receipt retrieval with 403 owner isolation', async () => {
    const sponsor = generateWitnessKeyPair();
    const trainManifest = signForgeManifest(
      {
        version: 1,
        jobId: 'http-diloco-ckpt-receipt',
        modelId: 'Qwen/Qwen3-30B-A3B',
        modelCommitSha: 'a'.repeat(40),
        weightsMerkleRoot: 'b'.repeat(64),
        workloadKind: 'disagg_train',
        slotCount: 2,
        slotSpec: {
          kind: 'disagg_train',
          totalParams: 8,
          innerSteps: 2,
          targetQuorum: 2,
          overcommitExtra: 0,
          outerLr: 0.5,
          outerMomentum: 0.5,
          maxRounds: 2,
          byzantineMode: 'trimmed_mean',
          maxByzantineFraction: 0.25,
        },
        bountyPerSlotUsdc: 1_500_000n,
        escrowContract: ESCROW,
        chainId: 8453,
        maxLeaseMs: 120_000,
        verificationPolicy: {
          maxGradL2Norm: 100,
          requireHeldoutChallenge: false,
          requireWitness: true,
          requireConfidential: false,
          minQuorumVerifiers: 1,
        },
        allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
        minFreeMemMib: 4096,
        sponsorPubKeyHex: sponsor.publicKeyHex,
        createdAtUnix: NOW_UNIX - 60,
        expiresAtUnix: NOW_UNIX + 3600,
      },
      sponsor,
    );

    const w0 = new Float32Array([0.25, -0.5, 1.0, 2.5, -1.25, 0.75, 3.0, -4.0]);
    const w1 = new Float32Array([0.5, -0.25, 1.5, 2.0, -1.0, 1.25, 2.5, -3.5]);
    const sha0 = computeCheckpointSha256(0, w0);
    const sha1 = computeCheckpointSha256(1, w1);

    const roundParticipants: Array<{ leaseId: string; workerAnonId: string; slotIndex: number; roundIndex: number }> = [];
    const coord = new ForgeCoordinator({
      onEvaluateSubmission: (ctx) => {
        if (ctx.lease.workerAnonId === 'choked-ckpt-worker') {
          return { accepted: false, byzantine: true, reason: 'poisoned' };
        }
        roundParticipants.push({
          leaseId: ctx.lease.leaseId,
          workerAnonId: ctx.lease.workerAnonId,
          slotIndex: ctx.lease.slotIndex,
          roundIndex: ctx.lease.roundIndex,
        });
        if (roundParticipants.length < 2) {
          return { accepted: true, roundClosed: false, payoutReady: false };
        }
        return {
          accepted: true,
          roundClosed: true,
          nextRound: 1,
          payoutReady: true,
          attestation: { amountUsdc: 1_500_000n, worker: ctx.lease.workerAnonId, evmSig: '0xabcd' },
          roundReceipts: roundParticipants.map((p) => ({
            leaseId: p.leaseId,
            workerAnonId: p.workerAnonId,
            slotIndex: p.slotIndex,
            roundIndex: p.roundIndex,
            accepted: true,
            payoutReady: true,
            attestation: { amountUsdc: 1_500_000n, worker: p.workerAnonId, evmSig: '0xabcd' },
          })),
          publishedCheckpoint: {
            jobHash: ctx.lease.jobHash,
            roundIndex: 1,
            checkpointSha256: sha1,
            totalParams: w1.length,
            weights: new Float32Array(w1),
          },
        };
      },
    });
    const { jobHash } = coord.registerJob(trainManifest);
    const { jobHash: noCkptJobHash } = coord.registerJob(makeManifest());
    coord.setRoundCheckpoint(jobHash, 0, w0, sha0);

    // 1. Direct binary frame codec verification, relay-safe ceiling (P1-3), and verify-before-allocate (P1-4)
    assert.equal(FORGE_RELAY_MAX_REPLY_BYTES, FORGE_MAX_FRAME_BYTES + 128);
    const validFrame = encodeRoundCheckpointFrame({
      jobHash,
      roundIndex: 0,
      checkpointSha256: sha0,
      totalParams: w0.length,
      weights: w0,
    });
    const decoded = decodeRoundCheckpointFrame(jobHash, validFrame);
    assert.equal(decoded.checkpointSha256, sha0);
    assert.deepEqual(Array.from(decoded.weights), Array.from(w0));

    // Exceeding FORGE_MAX_CHECKPOINT_PARAMS is rejected on encode and decode
    assert.throws(
      () =>
        encodeRoundCheckpointFrame({
          jobHash,
          roundIndex: 0,
          checkpointSha256: sha0,
          totalParams: FORGE_MAX_CHECKPOINT_PARAMS + 1,
          weights: new Float32Array(FORGE_MAX_CHECKPOINT_PARAMS + 1),
        }),
      (e: unknown) => e instanceof ForgeTransportError && e.code === 'PayloadTooLarge',
    );
    const oversizeRaw = new Uint8Array(FORGE_CHECKPOINT_HEADER_BYTES + (FORGE_MAX_CHECKPOINT_PARAMS + 1) * 4);
    oversizeRaw.set([0x54, 0x46, 0x43, 0x50], 0);
    new DataView(oversizeRaw.buffer).setUint32(8, FORGE_MAX_CHECKPOINT_PARAMS + 1, false);
    assert.throws(
      () => decodeRoundCheckpointFrame(jobHash, oversizeRaw),
      (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
    );

    const tamperedWeight = validFrame.slice();
    tamperedWeight[tamperedWeight.byteLength - 1] = tamperedWeight[tamperedWeight.byteLength - 1]! ^ 0xff;
    assert.throws(
      () => decodeRoundCheckpointFrame(jobHash, tamperedWeight),
      (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
    );
    const tamperedMagic = validFrame.slice();
    tamperedMagic[0] = 0x00;
    assert.throws(
      () => decodeRoundCheckpointFrame(jobHash, tamperedMagic),
      (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
    );
    // Valid SHA-256 over a NaN payload is still rejected after hash verification
    const nanFrame = new Uint8Array(FORGE_CHECKPOINT_HEADER_BYTES + 4);
    nanFrame.set([0x54, 0x46, 0x43, 0x50], 0);
    const nanView = new DataView(nanFrame.buffer);
    nanView.setUint32(4, 0, false);
    nanView.setUint32(8, 1, false);
    nanView.setFloat32(FORGE_CHECKPOINT_HEADER_BYTES, Number.NaN, true);
    const nanDigest = createHash('sha256')
      .update(FORGE_CHECKPOINT_DOMAIN, 'utf8')
      .update(nanFrame.subarray(4, 8))
      .update(nanFrame.subarray(FORGE_CHECKPOINT_HEADER_BYTES))
      .digest();
    nanFrame.set(nanDigest, 12);
    assert.throws(
      () => decodeRoundCheckpointFrame(jobHash, nanFrame),
      (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
    );

    // 2. Serve over direct HTTP, Unix 0600 socket, AND 2-hop oblivious relay with strict ZeroLog audit
    const httpLogs: string[] = [];
    const httpLogger = new ZeroLogLogger({
      service: 'forge-http-ckpt-test',
      minLevel: 'info',
      onForbiddenKey: 'throw',
      sink: (line) => httpLogs.push(line),
    });
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-ckpt-sock-'));
    await chmod(dir, 0o700);
    const sockPath = join(dir, 'forge.sock');
    const hop2Keys = generateRelayKeyPair();
    const server = new ForgeHttpServer({
      coordinator: coord,
      host: '127.0.0.1',
      port: 0,
      unixSocketPath: sockPath,
      relayKeyPair: hop2Keys,
      allowLocalRelayTargets: true,
      logger: httpLogger,
    });
    const hop1 = createForgeHop1RelayServer({ allowLocalTargets: true });
    await server.start();
    await hop1.start();
    try {
      const httpClient1 = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });
      const unixClient = new ForgeHttpClient({ unixSocketPath: sockPath });
      const relayClient = new ForgeHttpClient({
        baseUrl: server.baseUrl,
        allowPrivateAddresses: true,
        obliviousRelay: {
          hop1Url: hop1.url,
          hop1PubKeyHex: hop1.publicKeyHex,
          hop2PubKeyHex: server.relayPubKeyHex!,
        },
      });

      // P1-2 negative auth tests on GET /v1/forge/checkpoints/:jobHash/:roundIndex:
      // (a) Unauthenticated GET (missing lease headers) -> HTTP 401
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 0),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 401,
      );
      const rawUnauth = await fetch(`${server.baseUrl}/v1/forge/checkpoints/${jobHash}/0`);
      assert.equal(rawUnauth.status, 401);
      // (b) Malformed lease header -> HTTP 400
      const rawBadLease = await fetch(`${server.baseUrl}/v1/forge/checkpoints/${jobHash}/0`, {
        headers: { 'x-forge-lease-id': 'not-32-hex', 'x-forge-worker-id': 'ckpt-reader' },
      });
      assert.equal(rawBadLease.status, 400);
      // (c) Unknown leaseId -> HTTP 403
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 0, undefined, { leaseId: 'e'.repeat(32), workerAnonId: 'ckpt-reader' }),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 403,
      );

      // Claim active round-0 lease to authorize checkpoint downloads across all 3 transports
      const readerLease = await httpClient1.claimSlot({
        jobHash,
        workerAnonId: 'ckpt-reader',
        backend: 'mlx_tf',
        freeMemMib: 8192,
        claimRequestId: 'ckpt-read-r0',
      });
      assert.ok(readerLease);
      const readerAuth = { leaseId: readerLease.leaseId, workerAnonId: 'ckpt-reader' };

      // (d) Wrong worker using readerLease -> HTTP 403
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 0, undefined, { leaseId: readerLease.leaseId, workerAnonId: 'wrong-worker' }),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 403,
      );
      // (e) Wrong round (round 9 or round 1 while holding round 0 lease) -> HTTP 403
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 9, undefined, readerAuth),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 403,
      );
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 1, undefined, readerAuth),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 403,
      );

      // (f) Choked worker attempting checkpoint download -> HTTP 403
      const chokeLease = await httpClient1.claimSlot({
        jobHash,
        workerAnonId: 'choked-ckpt-worker',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'choke-ckpt-1',
      });
      assert.ok(chokeLease);
      await httpClient1.submitArtifact(chokeLease.leaseId, 'choked-ckpt-worker', new Uint8Array([9, 9]));
      assert.equal(coord.isWorkerChoked('choked-ckpt-worker'), true);
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 0, undefined, { leaseId: chokeLease.leaseId, workerAnonId: 'choked-ckpt-worker' }),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 403,
      );

      // All 3 transports (direct HTTP, Unix 0600, and 2-hop oblivious relay) return identical verified TFCP round-0 checkpoint
      for (const client of [httpClient1, unixClient, relayClient]) {
        const ckpt0 = await client.getRoundCheckpoint(jobHash, 0, undefined, readerAuth);
        assert.ok(ckpt0);
        assert.equal(ckpt0.checkpointSha256, sha0);
        assert.deepEqual(Array.from(ckpt0.weights), Array.from(w0));
      }

      // Active lease on a job with no checkpoint stored returns null (HTTP 404)
      const noCkptLease = await httpClient1.claimSlot({
        jobHash: noCkptJobHash,
        workerAnonId: 'ckpt-reader-empty',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'no-ckpt-1',
      });
      assert.ok(noCkptLease);
      assert.equal(
        await httpClient1.getRoundCheckpoint(noCkptJobHash, 0, undefined, { leaseId: noCkptLease.leaseId, workerAnonId: 'ckpt-reader-empty' }),
        null,
      );
      await httpClient1.releaseLease(noCkptLease.leaseId, 'ckpt-reader-empty');

      // Release temporary readerLease -> closed lease rejected with HTTP 409, and slot returns to open for worker1/worker2
      assert.equal(await httpClient1.releaseLease(readerLease.leaseId, 'ckpt-reader'), true);
      await assert.rejects(
        () => httpClient1.getRoundCheckpoint(jobHash, 0, undefined, readerAuth),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 409,
      );

      // Worker executor receives bound ctx.getRoundCheckpoint() and fetches verified round-0 weights over HTTP!
      let fetchedShaFromExec: string | undefined;
      let worker1LeaseId = '';
      const worker1 = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: PAYOUT,
        client: httpClient1,
        executor: {
          backend: 'mlx_tf',
          async executeSlot(ctx) {
            assert.equal(ctx.lease.checkpointSha256, sha0);
            const ckpt = await ctx.getRoundCheckpoint!();
            assert.ok(ckpt);
            fetchedShaFromExec = ckpt.checkpointSha256;
            worker1LeaseId = ctx.lease.leaseId;
            return { artifactBytes: new Uint8Array([1, 2, 3, 4]) };
          },
        },
      });

      // Client 1 submits mid-round and disconnects before quorum closes
      const res1 = await worker1.runOnce(jobHash);
      assert.equal(res1.status, 'submitted');
      assert.equal(fetchedShaFromExec, sha0);
      if (res1.status === 'submitted') {
        assert.equal(res1.outcome.roundClosed, false);
      }
      const pendingRec = await httpClient1.getLeaseReceipt(worker1LeaseId, worker1.workerAnonId);
      assert.equal(pendingRec.status, 'pending');
      assert.equal(pendingRec.payoutReady, false);

      // Client 2 submits via a separate client and closes quorum -> publishes round-1 checkpoint & attestations
      const httpClient2 = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });
      const worker2 = new ForgeWorkerDaemon({
        backend: 'cuda',
        payoutAddress: PAYOUT,
        client: httpClient2,
        executor: {
          backend: 'cuda',
          async executeSlot() { return { artifactBytes: new Uint8Array([5, 6, 7, 8]) }; },
        },
      });
      const res2 = await worker2.runOnce(jobHash);
      assert.equal(res2.status, 'submitted');
      if (res2.status === 'submitted') {
        assert.equal(res2.outcome.roundClosed, true);
        assert.equal(res2.outcome.nextRound, 1);
      }

      // Client 1 reconnects (fresh client instance!) and retrieves its own final receipt with BigInt amountUsdc
      const client1Reconnect = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });
      const finalRec1 = await client1Reconnect.getLeaseReceipt(worker1LeaseId, worker1.workerAnonId);
      assert.equal(finalRec1.status, 'attested');
      assert.equal(finalRec1.payoutReady, true);
      assert.equal((finalRec1.attestation as { amountUsdc: bigint }).amountUsdc, 1_500_000n);

      // Same receipt retrieval works over 2-hop oblivious relay!
      const relayRec1 = await relayClient.getLeaseReceipt(worker1LeaseId, worker1.workerAnonId);
      assert.equal(relayRec1.status, 'attested');
      assert.equal((relayRec1.attestation as { amountUsdc: bigint }).amountUsdc, 1_500_000n);

      // Client 2 trying to read Client 1's receipt gets HTTP 403!
      await assert.rejects(
        () => httpClient2.getLeaseReceipt(worker1LeaseId, worker2.workerAnonId),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 403,
      );

      // Unknown leaseId returns HTTP 404
      await assert.rejects(
        () => httpClient2.getLeaseReceipt('f'.repeat(32), worker2.workerAnonId),
        (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 404,
      );

      // Round-1 checkpoint is fetchable over 2-hop oblivious relay using an active Round-1 lease!
      const r1RelayLease = await relayClient.claimSlot({
        jobHash,
        workerAnonId: 'relay-r1-reader',
        backend: 'vulkan_tf',
        freeMemMib: 8192,
        claimRequestId: 'relay-r1-ckpt',
      });
      assert.ok(r1RelayLease);
      assert.equal(r1RelayLease.roundIndex, 1);
      const ckpt1 = await relayClient.getRoundCheckpoint(jobHash, 1, undefined, {
        leaseId: r1RelayLease.leaseId,
        workerAnonId: 'relay-r1-reader',
      });
      assert.ok(ckpt1);
      assert.equal(ckpt1.checkpointSha256, sha1);
      assert.deepEqual(Array.from(ckpt1.weights), Array.from(w1));
      await relayClient.releaseLease(r1RelayLease.leaseId, 'relay-r1-reader');

      // P2-1: Static route template logging — leaseId & unknown paths MUST NEVER leak into ZeroLogLogger records!
      await httpClient1.getJobProgress(jobHash);
      const unknownRes = await fetch(`${server.baseUrl}/v1/forge/secret-canary-path-999`);
      assert.equal(unknownRes.status, 404);
      const loggedPaths = httpLogs
        .map((line) => JSON.parse(line) as { event?: string; path?: string })
        .filter((rec) => rec.event === 'http_request')
        .map((rec) => rec.path);
      assert.ok(loggedPaths.includes('/v1/forge/receipts/:leaseId'), 'Expected static /v1/forge/receipts/:leaseId template in logs');
      assert.ok(loggedPaths.includes('/v1/forge/checkpoints/:jobHash/:round'), 'Expected static /v1/forge/checkpoints/:jobHash/:round template in logs');
      assert.ok(loggedPaths.includes('/v1/forge/status/:jobHash'), 'Expected static /v1/forge/status/:jobHash template in logs');
      assert.ok(loggedPaths.includes('/v1/forge/unknown'), 'Expected static /v1/forge/unknown template in logs');
      for (const line of httpLogs) {
        assert.equal(line.includes(worker1LeaseId), false, `worker1 leaseId leaked in log: ${line}`);
        assert.equal(line.includes(readerLease.leaseId), false, `reader leaseId leaked in log: ${line}`);
        assert.equal(line.includes('secret-canary-path-999'), false, `unknown path leaked in log: ${line}`);
      }

      // Tampered HTTP checkpoint response rejected by ForgeHttpClient.getRoundCheckpoint
      const tamperClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(Buffer.from(tamperedWeight), {
          status: 200,
          headers: { 'content-type': 'application/octet-stream' },
        }),
      });
      await assert.rejects(
        () => tamperClient.getRoundCheckpoint(jobHash, 0, undefined, readerAuth),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );

      // Oversize amountUsdc (> 20 digits) AND numeric JSON amountUsdc in receipt/submit responses rejected (P2-5/P3)
      const hugeReceiptClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(JSON.stringify({
          leaseId: worker1LeaseId,
          jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workerAnonId: worker1.workerAnonId,
          status: 'attested',
          payoutReady: true,
          attestation: { amountUsdc: '9'.repeat(21) },
        }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      });
      await assert.rejects(
        () => hugeReceiptClient.getLeaseReceipt(worker1LeaseId, worker1.workerAnonId),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );

      const numericAmountClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(JSON.stringify({
          leaseId: worker1LeaseId,
          jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workerAnonId: worker1.workerAnonId,
          status: 'attested',
          payoutReady: true,
          accepted: true,
          attestation: { amountUsdc: 1500000 },
        }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      });
      await assert.rejects(
        () => numericAmountClient.getLeaseReceipt(worker1LeaseId, worker1.workerAnonId),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );
      await assert.rejects(
        () => numericAmountClient.submitArtifact(worker1LeaseId, worker1.workerAnonId, new Uint8Array([1])),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );

      // P2-5: getLeaseReceipt rejects mismatched leaseId or workerAnonId in response body
      for (const badBody of [
        { leaseId: 'd'.repeat(32), workerAnonId: worker1.workerAnonId },
        { leaseId: worker1LeaseId, workerAnonId: 'different-worker-id' },
      ]) {
        const mismatchClient = new ForgeHttpClient({
          baseUrl: 'http://127.0.0.1:1',
          allowPrivateAddresses: true,
          fetchImpl: async () => new Response(JSON.stringify({
            leaseId: badBody.leaseId,
            jobHash,
            slotIndex: 0,
            roundIndex: 0,
            workerAnonId: badBody.workerAnonId,
            status: 'attested',
            payoutReady: true,
          }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          }),
        });
        await assert.rejects(
          () => mismatchClient.getLeaseReceipt(worker1LeaseId, worker1.workerAnonId),
          (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
        );
      }
    } finally {
      await hop1.stop();
      await server.stop();
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('parses accepted_unattested and expired receipt statuses with expiresAtUnix, preserves infraFailure/nonPenalizing over HTTP, and maps EvaluatorRequired to HTTP 400', async () => {
    assert.equal(mapErrorToHttpStatus(new ForgeCoordinatorError('EvaluatorRequired', 'evaluator required')), 400);

    const manifest = makeManifest();
    let evalCall = 0;
    const coord = new ForgeCoordinator({
      onEvaluateSubmission: () => {
        evalCall++;
        if (evalCall === 1) {
          return { accepted: false, infraFailure: true, nonPenalizing: true, reason: 'signer offline' };
        }
        return { accepted: true };
      },
    });
    const { jobHash } = coord.registerJob(manifest);
    const server = new ForgeHttpServer({ coordinator: coord });
    await server.start();
    try {
      const client = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });

      // 1. infraFailure & nonPenalizing preserved over HTTP submitArtifact without penalizing worker
      const l1 = (await client.claimSlot({
        jobHash,
        workerAnonId: 'http-w1',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'http-infra-1',
      }))!;
      const infraOut = await client.submitArtifact(l1.leaseId, 'http-w1', new Uint8Array([1, 2]));
      assert.equal(infraOut.accepted, false);
      assert.equal(infraOut.infraFailure, true);
      assert.equal(infraOut.nonPenalizing, true);
      assert.equal(coord.getWorkerReputation('http-w1').rejectedCount, 0);

      // 2. Unattested accepted submission yields receipt status 'accepted_unattested' with expiresAtUnix over HTTP
      const l2 = (await client.claimSlot({
        jobHash,
        workerAnonId: 'http-w1',
        backend: 'cuda',
        freeMemMib: 8192,
        claimRequestId: 'http-unatt-2',
      }))!;
      const unattOut = await client.submitArtifact(l2.leaseId, 'http-w1', new Uint8Array([3, 4]));
      assert.equal(unattOut.accepted, true);
      const unattReceipt = await client.getLeaseReceipt(l2.leaseId, 'http-w1');
      assert.equal(unattReceipt.status, 'accepted_unattested');
      assert.equal(unattReceipt.payoutReady, false);
      assert.equal(unattReceipt.expiresAtUnix, manifest.expiresAtUnix + 86_400);

      // 3. HTTP client accepts 'expired' receipt status & rejects invalid expiresAtUnix or non-boolean infraFailure
      const expiredReceiptClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(JSON.stringify({
          leaseId: l1.leaseId,
          jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workerAnonId: 'http-w1',
          status: 'expired',
          payoutReady: false,
          reason: 'Job expired before round reached quorum',
          expiresAtUnix: NOW_UNIX + 90_000,
        }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      });
      const expRec = await expiredReceiptClient.getLeaseReceipt(l1.leaseId, 'http-w1');
      assert.equal(expRec.status, 'expired');
      assert.equal(expRec.payoutReady, false);
      assert.equal(expRec.expiresAtUnix, NOW_UNIX + 90_000);

      const badExpiryReceiptClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(JSON.stringify({
          leaseId: l1.leaseId,
          jobHash,
          slotIndex: 0,
          roundIndex: 0,
          workerAnonId: 'http-w1',
          status: 'expired',
          payoutReady: false,
          expiresAtUnix: 0,
        }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      });
      await assert.rejects(
        () => badExpiryReceiptClient.getLeaseReceipt(l1.leaseId, 'http-w1'),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );

      const badInfraSubmitClient = new ForgeHttpClient({
        baseUrl: 'http://127.0.0.1:1',
        allowPrivateAddresses: true,
        fetchImpl: async () => new Response(JSON.stringify({
          accepted: false,
          infraFailure: 'yes',
        }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      });
      await assert.rejects(
        () => badInfraSubmitClient.submitArtifact(l1.leaseId, 'http-w1', new Uint8Array([1])),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidResponse',
      );
    } finally {
      await server.stop();
      coord.destroy();
    }
  });

  it('does not unlink a pre-existing same-UID Unix socket when TCP bind fails with EADDRINUSE', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-sock-eaddrinuse-'));
    await chmod(dir, 0o700);
    const sockPath = join(dir, 'live.sock');
    const coordA = new ForgeCoordinator();
    const serverA = new ForgeHttpServer({
      coordinator: coordA,
      host: '127.0.0.1',
      port: 0,
      unixSocketPath: sockPath,
    });
    await serverA.start();
    try {
      const busyPort = Number(new URL(serverA.baseUrl).port);
      const coordB = new ForgeCoordinator();
      const serverB = new ForgeHttpServer({
        coordinator: coordB,
        host: '127.0.0.1',
        port: busyPort,
        unixSocketPath: sockPath,
      });
      await assert.rejects(() => serverB.start());

      // Pre-existing same-UID Unix socket owned by serverA MUST still exist and serve health requests
      const st = await lstat(sockPath);
      assert.equal(st.isSocket(), true);
      const unixClient = new ForgeHttpClient({ unixSocketPath: sockPath });
      const health = await unixClient.health();
      assert.equal(health.status, 'ok');
      coordB.destroy();
    } finally {
      await serverA.stop();
      await assert.rejects(() => lstat(sockPath));
      coordA.destroy();
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('reports stageState on /v1/forge/health (200 STAGE_ACTIVE, 503 STAGE_DRAINING/STAGE_PAUSED + X-TensorFold-Stage-State) and supports standalone Hop-2 relay', async () => {
    const coord = new ForgeCoordinator();
    const { jobHash } = coord.registerJob(makeManifest());
    const hop2Keys = generateRelayKeyPair();
    const server = new ForgeHttpServer({
      coordinator: coord,
      relayKeyPair: hop2Keys,
      allowLocalRelayTargets: true,
    });
    const hop1 = createForgeHop1RelayServer({ allowLocalTargets: true });
    const standaloneHop2 = createForgeObliviousRelayServer({ hop: 2, allowLocalTargets: true });
    await server.start();
    await hop1.start();
    await standaloneHop2.start();
    try {
      const client = new ForgeHttpClient({ baseUrl: server.baseUrl, allowPrivateAddresses: true });
      const relayedClient = new ForgeHttpClient({
        baseUrl: server.baseUrl,
        allowPrivateAddresses: true,
        obliviousRelay: {
          hop1Url: hop1.url,
          hop1PubKeyHex: hop1.publicKeyHex,
          hop2PubKeyHex: server.relayPubKeyHex!,
        },
      });

      // 1. Active state -> 200 + X-TensorFold-Stage-State: STAGE_ACTIVE + stageState in JSON
      const activeRes = await fetch(`${server.baseUrl}/v1/forge/health`);
      assert.equal(activeRes.status, 200);
      assert.equal(activeRes.headers.get('X-TensorFold-Stage-State'), STAGE_ACTIVE);
      const activeJson = await activeRes.json() as { status: string; stageState: string; jobs: number };
      assert.equal(activeJson.status, 'ok');
      assert.equal(activeJson.stageState, STAGE_ACTIVE);
      assert.equal(activeJson.jobs, 1);
      const clientActive = await client.health();
      assert.equal(clientActive.stageState, STAGE_ACTIVE);

      // 2. Draining state -> 503 + X-TensorFold-Stage-State: STAGE_DRAINING (direct & 2-hop relay)
      coord.setStageState(STAGE_DRAINING);
      const drainRes = await fetch(`${server.baseUrl}/v1/forge/health`);
      assert.equal(drainRes.status, 503);
      assert.equal(drainRes.headers.get('X-TensorFold-Stage-State'), STAGE_DRAINING);
      const drainJson = await drainRes.json() as { status: string; stageState: string };
      assert.equal(drainJson.status, 'draining');
      assert.equal(drainJson.stageState, STAGE_DRAINING);
      await assert.rejects(() => client.health(), (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 503);
      await assert.rejects(() => relayedClient.health(), (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 503);

      // 3. Paused state -> 503 + X-TensorFold-Stage-State: STAGE_PAUSED
      coord.setStageState(STAGE_PAUSED);
      const pauseRes = await fetch(`${server.baseUrl}/v1/forge/health`);
      assert.equal(pauseRes.status, 503);
      assert.equal(pauseRes.headers.get('X-TensorFold-Stage-State'), STAGE_PAUSED);
      const pauseJson = await pauseRes.json() as { status: string; stageState: string };
      assert.equal(pauseJson.status, 'paused');
      assert.equal(pauseJson.stageState, STAGE_PAUSED);
      await assert.rejects(() => client.health(), (e: unknown) => e instanceof ForgeTransportError && e.statusCode === 503);

      // 4. Restore active -> 200 again, and verify standalone Hop-2 relay forwards cleanly to coordinator
      coord.setStageState(STAGE_ACTIVE);
      const recovered = await client.health();
      assert.equal(recovered.status, 'ok');
      assert.equal(recovered.stageState, STAGE_ACTIVE);

      const twoHopEnv = wrapTwoHopEnvelope({
        hop1Pub: new Uint8Array(Buffer.from(hop1.publicKeyHex, 'hex')),
        hop2Pub: new Uint8Array(Buffer.from(standaloneHop2.publicKeyHex, 'hex')),
        hop2Target: standaloneHop2.url,
        workerTarget: server.baseUrl,
        encryptedWorkerPayload: encodeRelayRpcRequest({
          method: 'GET',
          path: `/v1/forge/status/${jobHash}`,
          headers: {},
          body: new Uint8Array(0),
        }),
      });
      try {
        const hop1Res = await fetch(hop1.url, {
          method: 'POST',
          headers: { 'content-type': 'application/octet-stream' },
          body: Buffer.from(twoHopEnv.envelope),
        });
        assert.equal(hop1Res.status, 200);
        const { openRelayReply } = await import('@tensorfold/privacy');
        const plain = openRelayReply(twoHopEnv.replyKey, 0, new Uint8Array(await hop1Res.arrayBuffer()), true);
        assert.ok(Buffer.from(plain).toString('utf8').includes(jobHash));
      } finally {
        twoHopEnv.zeroize();
      }
    } finally {
      await standaloneHop2.stop();
      await hop1.stop();
      await server.stop();
      coord.destroy();
    }
  });

  it('rejects duplicate Host headers on ForgeHttpServer & oblivious relays, prevents live Unix socket hijack, and allowlists Hop-2 forwarded headers', async () => {
    const sendRawHttp = (port: number, rawRequest: string): Promise<string> =>
      new Promise<string>((resolve, reject) => {
        const chunks: Buffer[] = [];
        const sock = net.createConnection({ host: '127.0.0.1', port }, () => {
          sock.write(rawRequest);
        });
        sock.on('data', (c: Buffer) => chunks.push(c));
        sock.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        sock.on('error', reject);
      });

    // 1. Duplicate Host headers rejected with 403 on ForgeHttpServer and Hop-1/Hop-2 relays
    const coord = new ForgeCoordinator();
    const srv = new ForgeHttpServer({ coordinator: coord });
    const hop1 = createForgeHop1RelayServer({ allowLocalTargets: true });
    const hop2 = createForgeObliviousRelayServer({ hop: 2, allowLocalTargets: true });
    await srv.start();
    await hop1.start();
    await hop2.start();
    try {
      const srvPort = Number(new URL(srv.baseUrl).port);
      const dupSrvResp = await sendRawHttp(
        srvPort,
        `GET /v1/forge/health HTTP/1.1\r\nHost: 127.0.0.1:${srvPort}\r\nHost: evil.example\r\nConnection: close\r\n\r\n`,
      );
      assert.match(dupSrvResp, /^HTTP\/1\.1 403 /);

      for (const relay of [hop1, hop2]) {
        const u = new URL(relay.url);
        const dupRelayResp = await sendRawHttp(
          Number(u.port),
          `POST ${u.pathname} HTTP/1.1\r\nHost: 127.0.0.1:${u.port}\r\nHost: evil.example\r\nContent-Type: application/octet-stream\r\nContent-Length: 0\r\nConnection: close\r\n\r\n`,
        );
        assert.match(dupRelayResp, /^HTTP\/1\.1 403 /);
      }

      // 2. Standalone Hop-2 relay filters tunneled headers to strict allowlist & sets Host from workerTarget
      let capturedHeaders: http.IncomingHttpHeaders = {};
      const upstreamCapture = http.createServer((req, res) => {
        capturedHeaders = { ...req.headers };
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      });
      await new Promise<void>((r) => upstreamCapture.listen(0, '127.0.0.1', r));
      const upstreamPort = (upstreamCapture.address() as net.AddressInfo).port;
      const upstreamUrl = `http://127.0.0.1:${upstreamPort}`;
      try {
        const twoHop = wrapTwoHopEnvelope({
          hop1Pub: new Uint8Array(Buffer.from(hop1.publicKeyHex, 'hex')),
          hop2Pub: new Uint8Array(Buffer.from(hop2.publicKeyHex, 'hex')),
          hop2Target: hop2.url,
          workerTarget: upstreamUrl,
          encryptedWorkerPayload: encodeRelayRpcRequest({
            method: 'POST',
            path: '/v1/forge/claims',
            headers: {
              'content-type': 'application/json',
              accept: 'application/json',
              'x-forge-lease-id': 'a'.repeat(32),
              'x-forge-worker-id': 'worker-safe-1',
              host: 'spoofed.internal:9999',
              authorization: 'Bearer top-secret',
              'x-forwarded-for': '203.0.113.9',
              'x-evil-header': 'smuggled',
            },
            body: Buffer.from('{}', 'utf8'),
          }),
        });
        try {
          const r = await fetch(hop1.url, {
            method: 'POST',
            headers: { 'content-type': 'application/octet-stream' },
            body: Buffer.from(twoHop.envelope),
          });
          assert.equal(r.status, 200);
          assert.equal(capturedHeaders['host'], `127.0.0.1:${upstreamPort}`);
          assert.equal(capturedHeaders['content-type'], 'application/json');
          assert.equal(capturedHeaders['accept'], 'application/json');
          assert.equal(capturedHeaders['x-forge-lease-id'], 'a'.repeat(32));
          assert.equal(capturedHeaders['x-forge-worker-id'], 'worker-safe-1');
          assert.equal(capturedHeaders['authorization'], undefined);
          assert.equal(capturedHeaders['x-forwarded-for'], undefined);
          assert.equal(capturedHeaders['x-evil-header'], undefined);
        } finally {
          twoHop.zeroize();
        }
      } finally {
        await new Promise<void>((r) => upstreamCapture.close(() => r()));
      }

      // 2b. ForgeHttpClient routes end-to-end through standalone Hop-1 -> standalone Hop-2 -> coordinator baseUrl
      const standaloneRelayClient = new ForgeHttpClient({
        baseUrl: srv.baseUrl,
        allowPrivateAddresses: true,
        obliviousRelay: {
          hop1Url: hop1.url,
          hop1PubKeyHex: hop1.publicKeyHex,
          hop2PubKeyHex: hop2.publicKeyHex,
          hop2TargetUrl: hop2.url,
        },
      });
      const relayedHealth = await standaloneRelayClient.health();
      assert.equal(relayedHealth.status, 'ok');
      assert.equal(relayedHealth.stageState, 'STAGE_ACTIVE');
    } finally {
      await hop2.stop();
      await hop1.stop();
      await srv.stop();
      coord.destroy();
    }

    // 3. Live Unix-only ForgeHttpServer socket cannot be hijacked/unlinked by a second server
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-unix-nohijack-'));
    await chmod(dir, 0o700);
    const sockPath = join(dir, 'coord.sock');
    const coordA = new ForgeCoordinator();
    const coordB = new ForgeCoordinator();
    const unixA = new ForgeHttpServer({ coordinator: coordA, unixSocketPath: sockPath });
    const unixB = new ForgeHttpServer({ coordinator: coordB, unixSocketPath: sockPath });
    await unixA.start();
    try {
      await assert.rejects(
        () => unixB.start(),
        (e: unknown) => e instanceof ForgeTransportError && e.code === 'InvalidConfig',
      );
      const client = new ForgeHttpClient({ unixSocketPath: sockPath });
      const health = await client.health();
      assert.equal(health.status, 'ok');
    } finally {
      await unixA.stop();
      coordA.destroy();
      coordB.destroy();
      await rm(dir, { recursive: true, force: true });
    }
  });
});
