import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  ForgeCoordinator,
  STAGE_ACTIVE,
  STAGE_DRAINING,
  STAGE_PAUSED,
  computeForgeManifestHash,
  formatForgeMagnet,
  signForgeManifest,
  type ForgeJobManifest,
  type ForgeStageState,
} from '@tensorfold/forge';
import {
  ANTSEED_FORGE_CAPABILITIES,
  ANTSEED_FORGE_PROTOCOL,
  AdapterValidationError,
  AntseedForgeAdapter,
  type ForgeCoordinatorLike,
} from '../src/index.js';

const ESCROW = '0x1111111111111111111111111111111111111111';
const NOW_UNIX = Math.floor(Date.now() / 1000);

function makeManifest(overrides: Partial<ForgeJobManifest> = {}): ForgeJobManifest {
  const sponsor = generateWitnessKeyPair();
  return signForgeManifest(
    {
      version: 1,
      jobId: 'antseed-forge-job-1',
      modelId: 'Qwen/Qwen3-30B-A3B',
      modelCommitSha: 'a'.repeat(40),
      weightsMerkleRoot: 'b'.repeat(64),
      workloadKind: 'disagg_train',
      slotCount: 4,
      slotSpec: {
        kind: 'disagg_train',
        totalParams: 1024,
        innerSteps: 8,
        targetQuorum: 3,
        overcommitExtra: 1,
        outerLr: 0.5,
        outerMomentum: 0.9,
        maxRounds: 5,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      bountyPerSlotUsdc: 2_500_000n,
      escrowContract: ESCROW,
      chainId: 8453,
      maxLeaseMs: 120_000,
      verificationPolicy: {
        maxGradL2Norm: 10,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 2,
      },
      allowedBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
      minFreeMemMib: 8192,
      sponsorPubKeyHex: sponsor.publicKeyHex,
      createdAtUnix: NOW_UNIX - 60,
      expiresAtUnix: NOW_UNIX + 3600,
      ...overrides,
    },
    sponsor,
  );
}

describe('AntseedForgeAdapter', () => {
  it('builds zero-PII DHT-ready advertisements with exact capabilities and antseed://forge magnet URIs', () => {
    assert.deepEqual(ANTSEED_FORGE_CAPABILITIES, [
      'forge.compute.v1',
      'forge.quant.v1',
      'forge.diloco.v1',
      'forge.escrow.base-usdc.v1',
    ]);
    const adapter = new AntseedForgeAdapter({ serviceId: 'forge-bridge-test' });
    const manifest = makeManifest();
    const adv = adapter.buildForgeAdvertisement([manifest], ['mlx_tf', 'cuda'], ESCROW, 8453);

    assert.equal(adv.protocol, ANTSEED_FORGE_PROTOCOL);
    assert.equal(adv.network, 'antseed');
    assert.deepEqual(adv.capabilities, [...ANTSEED_FORGE_CAPABILITIES]);
    assert.deepEqual(adv.workerBackends, ['mlx_tf', 'cuda']);
    assert.equal(adv.escrowContract, ESCROW);
    assert.equal(adv.chainId, 8453);
    assert.deepEqual(adv.magnetUris, [formatForgeMagnet(manifest)]);
    assert.equal(adv.jobs.length, 1);
    assert.equal(adv.jobs[0]!.bountyPerSlotUsdc, '2500000');
    assert.doesNotMatch(JSON.stringify(adv), /127\.0\.0\.1|localhost|bootstrap|secret|privateKey|hostname/i);

    assert.throws(
      () => adapter.buildForgeAdvertisement([manifest], ['mlx_tf', 'mlx_tf'], ESCROW, 8453),
      (e: unknown) => e instanceof AdapterValidationError && e.code === 'InvalidBackends',
    );
    assert.throws(
      () => adapter.buildForgeAdvertisement([manifest], ['cuda'], `0x${'0'.repeat(40)}`, 8453),
      (e: unknown) => e instanceof AdapterValidationError && e.code === 'InvalidEscrowContract',
    );
    assert.throws(
      () => adapter.buildForgeAdvertisement([manifest], ['cuda'], ESCROW, 0),
      (e: unknown) => e instanceof AdapterValidationError && e.code === 'InvalidChainId',
    );
  });

  it('serves /descriptor and /jobs with sanitized headers, zero internal leakage, and 503 when draining or paused', async () => {
    const manifest = makeManifest();
    const hash = computeForgeManifestHash(manifest);
    let stage: ForgeStageState = STAGE_ACTIVE;

    const fakeCoord: ForgeCoordinatorLike = {
      listManifests: () => [manifest],
      getJobProgress: (jobHash) => {
        assert.equal(jobHash, hash);
        return {
          jobHash: hash,
          jobId: manifest.jobId,
          workloadKind: manifest.workloadKind,
          open: 2,
          leased: 1,
          completed: 1,
          totalSlots: 4,
          currentRound: 0,
          maxRounds: 5,
          jobCompleted: false,
          chokedWorkersCount: 0,
        };
      },
      getStageState: () => stage,
    };

    const adapter = new AntseedForgeAdapter({
      escrowContract: ESCROW,
      chainId: 8453,
      workerBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
      retryAfterSeconds: 7,
    });
    const handler = adapter.createForgeHttpHandler(fakeCoord);

    const server = http.createServer((req, res) => {
      void handler(req, res).then((handled) => {
        if (!handled) {
          res.writeHead(404, { 'content-type': 'application/json' });
          res.end('{"error":"not_found"}');
        }
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const base = `http://127.0.0.1:${port}`;

    try {
      const descRes = await fetch(`${base}/v1/adapter/antseed/forge/descriptor`, { redirect: 'error' });
      assert.equal(descRes.status, 200);
      assert.equal(descRes.headers.get('x-antseed-forge-protocol'), 'forge-bridge/v1');
      assert.equal(descRes.headers.get('x-tensorfold-stage-state'), 'ready');
      assert.equal(descRes.headers.get('cache-control'), 'no-store');
      // Never leak internal daemon/bootstrap config headers
      for (const [k] of descRes.headers.entries()) {
        assert.doesNotMatch(k, /bootstrap|daemon|config|internal|socket|upstream/i);
      }
      const descBody = (await descRes.json()) as { magnetUris: string[]; capabilities: string[] };
      assert.deepEqual(descBody.magnetUris, [formatForgeMagnet(manifest)]);
      assert.deepEqual(descBody.capabilities, [...ANTSEED_FORGE_CAPABILITIES]);

      const jobsRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs`, { redirect: 'error' });
      assert.equal(jobsRes.status, 200);
      assert.equal(jobsRes.headers.get('x-antseed-forge-protocol'), 'forge-bridge/v1');
      const jobsBody = (await jobsRes.json()) as {
        jobs: Array<{ magnetUri: string; progress: { open: number; leased: number; completed: number } }>;
      };
      assert.equal(jobsBody.jobs.length, 1);
      assert.equal(jobsBody.jobs[0]!.magnetUri, formatForgeMagnet(manifest));
      assert.deepEqual(
        { open: jobsBody.jobs[0]!.progress.open, leased: jobsBody.jobs[0]!.progress.leased, completed: jobsBody.jobs[0]!.progress.completed },
        { open: 2, leased: 1, completed: 1 },
      );

      // Draining returns 503 with Retry-After
      stage = STAGE_DRAINING;
      const drainDesc = await fetch(`${base}/v1/adapter/antseed/forge/descriptor`, { redirect: 'error' });
      assert.equal(drainDesc.status, 503);
      assert.equal(drainDesc.headers.get('retry-after'), '7');
      assert.equal(drainDesc.headers.get('x-tensorfold-stage-state'), 'draining');
      assert.equal(drainDesc.headers.get('x-antseed-forge-protocol'), 'forge-bridge/v1');

      // Paused returns 503 on /jobs too
      stage = STAGE_PAUSED;
      const pauseJobs = await fetch(`${base}/v1/adapter/antseed/forge/jobs`, { redirect: 'error' });
      assert.equal(pauseJobs.status, 503);
      assert.equal(pauseJobs.headers.get('x-tensorfold-stage-state'), 'paused');

      // Unhandled route / method returns 404
      const postRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs`, { method: 'POST', redirect: 'error' });
      assert.equal(postRes.status, 404);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it('enforces Host validation, sanitized error catching, empty manifest 503, escrow/chain consistency, null-proto headers, and strict retryAfterSeconds', async () => {
    // Invalid retryAfterSeconds MUST throw (never silently default to 5).
    for (const badRetry of [0, -1, Number.NaN, 3601, 1.5]) {
      assert.throws(
        () => new AntseedForgeAdapter({ retryAfterSeconds: badRetry }),
        (e: unknown) => e instanceof AdapterValidationError && e.code === 'InvalidRetryAfter',
      );
    }

    const adapter = new AntseedForgeAdapter({ serviceId: 'forge-sec-test' });
    assert.equal(Object.getPrototypeOf(adapter.buildForgeHeaders(STAGE_ACTIVE)), null);

    // Job descriptor exposes escrowContract, chainId, requiredPrivacyTier, and requiredTeeMeasurements.
    const meas = 'c'.repeat(64);
    const teeManifest = makeManifest({
      requiredPrivacyTier: 'hardware_tee',
      requiredTeeMeasurements: [meas],
    });
    const adv = adapter.buildForgeAdvertisement([teeManifest], ['cuda']);
    assert.equal(adv.jobs[0]!.escrowContract, ESCROW);
    assert.equal(adv.jobs[0]!.chainId, 8453);
    assert.equal(adv.jobs[0]!.requiredPrivacyTier, 'hardware_tee');
    assert.deepEqual(adv.jobs[0]!.requiredTeeMeasurements, [meas]);

    // P1-4B: requireConfidential: true without explicit requiredPrivacyTier advertises zero_log_ephemeral
    const confManifest = makeManifest({
      verificationPolicy: {
        maxGradL2Norm: 10,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: true,
        minQuorumVerifiers: 1,
      },
    });
    const confAdv = adapter.buildForgeAdvertisement([confManifest], ['cuda']);
    assert.equal(confAdv.jobs[0]!.requiredPrivacyTier, 'zero_log_ephemeral');

    // Mismatched escrowContract or chainId across manifests MUST fail clearly.
    const otherEscrowManifest = makeManifest({ escrowContract: '0x2222222222222222222222222222222222222222' });
    assert.throws(
      () => adapter.buildForgeAdvertisement([teeManifest, otherEscrowManifest], ['cuda'], ESCROW, 8453),
      (e: unknown) => e instanceof AdapterValidationError && e.code === 'EscrowMismatch',
    );
    const otherChainManifest = makeManifest({ chainId: 84532 });
    assert.throws(
      () => adapter.buildForgeAdvertisement([teeManifest, otherChainManifest], ['cuda'], ESCROW, 8453),
      (e: unknown) => e instanceof AdapterValidationError && e.code === 'ChainIdMismatch',
    );

    // HTTP handler: empty manifests without escrow -> 503; throwing coordinator -> sanitized 500; bad Host -> 403; /jobs includes completedRounds.
    let mode: 'empty' | 'throw' | 'ok' = 'empty';
    const hash = computeForgeManifestHash(teeManifest);
    const coord: ForgeCoordinatorLike = {
      listManifests: () => {
        if (mode === 'throw') throw new Error('secret backend ip 10.0.0.9 exploded');
        return mode === 'empty' ? [] : [teeManifest];
      },
      getJobProgress: () => ({
        jobHash: hash,
        jobId: teeManifest.jobId,
        workloadKind: teeManifest.workloadKind,
        open: 1, leased: 0, completed: 3, totalSlots: 4,
        currentRound: 2, maxRounds: 5, completedRounds: 2,
        jobCompleted: false, payoutReadySlots: 6, payoutReady: false, currentCheckpointSha256: 'd'.repeat(64),
        chokedWorkersCount: 0,
      }),
    };
    const handler = adapter.createForgeHttpHandler(coord);
    const server = http.createServer((req, res) => {
      void handler(req, res).then((handled) => {
        if (!handled) { res.writeHead(404); res.end(); }
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const base = `http://127.0.0.1:${port}`;
    try {
      const emptyRes = await fetch(`${base}/v1/adapter/antseed/forge/descriptor`, { redirect: 'error' });
      assert.equal(emptyRes.status, 503);
      const emptyBody = (await emptyRes.json()) as { error: string };
      assert.equal(emptyBody.error, 'No active Forge jobs configured');

      // Evil Host header rejected with 421 (invalid_host)
      const badHostRes = await new Promise<{ status: number; body: string }>((resolve, reject) => {
        const req = http.request({
          hostname: '127.0.0.1', port, path: '/v1/adapter/antseed/forge/descriptor', method: 'GET',
          headers: { host: 'evil.rebind.example:1234' },
        }, (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c) => chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c)));
          res.on('end', () => resolve({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') }));
        });
        req.on('error', reject);
        req.end();
      });
      assert.equal(badHostRes.status, 421);
      assert.equal((JSON.parse(badHostRes.body) as { error: string }).error, 'invalid_host');

      // Throwing coordinator returns sanitized 500 (no IP leak, no unhandled rejection)
      mode = 'throw';
      const errRes = await fetch(`${base}/v1/adapter/antseed/forge/descriptor`, { redirect: 'error' });
      assert.equal(errRes.status, 500);
      const errText = await errRes.text();
      assert.equal(errText.includes('10.0.0.9'), false);

      // /jobs exposes completedRounds, payoutReadySlots, payoutReady, and currentCheckpointSha256 when provided
      mode = 'ok';
      const jobsRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs`, { redirect: 'error' });
      assert.equal(jobsRes.status, 200);
      const jobsBody = (await jobsRes.json()) as {
        jobs: Array<{
          completedRounds: number;
          requiredPrivacyTier: string;
          progress: { completedRounds: number; payoutReadySlots?: number; payoutReady?: boolean; currentCheckpointSha256?: string };
        }>;
      };
      assert.equal(jobsBody.jobs[0]!.completedRounds, 2);
      assert.equal(jobsBody.jobs[0]!.progress.completedRounds, 2);
      assert.equal(jobsBody.jobs[0]!.progress.payoutReadySlots, 6);
      assert.equal(jobsBody.jobs[0]!.progress.payoutReady, false);
      assert.equal(jobsBody.jobs[0]!.progress.currentCheckpointSha256, 'd'.repeat(64));
      assert.equal(jobsBody.jobs[0]!.requiredPrivacyTier, 'hardware_tee');
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it('supports post-completion status inspection via /jobs?includeCompleted=true, /jobs?includeInactive=true, and /jobs/:jobHash', async () => {
    const manifest = makeManifest({
      jobId: 'antseed-completed-lookup',
      workloadKind: 'quant_slice',
      slotCount: 1,
      slotSpec: {
        kind: 'quant_slice',
        layerStart: 0,
        layerEnd: 1,
        expertsPerLayer: 1,
        targetBitWidths: [4],
      },
      verificationPolicy: {
        maxProxyErr: 0.05,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
    });
    const coord = new ForgeCoordinator({
      onEvaluateSubmission: () => ({
        accepted: true,
        payoutReady: true,
        attestation: { amountUsdc: 2_500_000n, expiry: NOW_UNIX + 90_000 },
      }),
    });
    const { jobHash } = coord.registerJob(manifest);

    const adapter = new AntseedForgeAdapter({
      escrowContract: ESCROW,
      chainId: 8453,
      workerBackends: ['mlx_tf', 'cuda', 'vulkan_tf'],
    });
    const handler = adapter.createForgeHttpHandler(coord);
    const server = http.createServer((req, res) => {
      void handler(req, res).then((handled) => {
        if (!handled) {
          res.writeHead(404, { 'content-type': 'application/json' });
          res.end('{"error":"not_found"}');
        }
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const base = `http://127.0.0.1:${port}`;

    try {
      // Active job shows payoutReady: false on /jobs
      const activeRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs`, { redirect: 'error' });
      assert.equal(activeRes.status, 200);
      const activeBody = (await activeRes.json()) as {
        jobs: Array<{ manifestHash: string; progress: { jobCompleted: boolean; payoutReady?: boolean } }>;
      };
      assert.equal(activeBody.jobs.length, 1);
      assert.equal(activeBody.jobs[0]!.manifestHash, jobHash);
      assert.equal(activeBody.jobs[0]!.progress.jobCompleted, false);
      assert.equal(activeBody.jobs[0]!.progress.payoutReady, false);

      // Complete the job with an attested payoutReady submission
      const lease = coord.claimSlot({
        jobHash,
        workerAnonId: 'adapter-w1',
        backend: 'cuda',
        freeMemMib: 16_384,
        claimRequestId: 'adapter-claim-1',
      })!;
      const submitOut = await coord.submitArtifact({
        leaseId: lease.leaseId,
        workerAnonId: 'adapter-w1',
        artifactBytes: new Uint8Array([1, 2, 3]),
      });
      assert.equal(submitOut.accepted, true);

      // Default /jobs returns active-only []
      const postDefaultRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs`, { redirect: 'error' });
      assert.equal(postDefaultRes.status, 200);
      const postDefaultBody = (await postDefaultRes.json()) as { jobs: unknown[] };
      assert.deepEqual(postDefaultBody.jobs, []);

      // /jobs?includeCompleted=true and /jobs?includeInactive=true return the completed job with jobCompleted: true, payoutReady: true
      for (const qs of ['includeCompleted=true', 'includeInactive=true']) {
        const incRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs?${qs}`, { redirect: 'error' });
        assert.equal(incRes.status, 200);
        const incBody = (await incRes.json()) as {
          jobs: Array<{ manifestHash: string; progress: { jobCompleted: boolean; payoutReady?: boolean; payoutReadySlots?: number } }>;
        };
        assert.equal(incBody.jobs.length, 1);
        assert.equal(incBody.jobs[0]!.manifestHash, jobHash);
        assert.equal(incBody.jobs[0]!.progress.jobCompleted, true);
        assert.equal(incBody.jobs[0]!.progress.payoutReady, true);
        assert.equal(incBody.jobs[0]!.progress.payoutReadySlots, 1);
      }

      // /jobs/:jobHash returns the completed job with jobCompleted: true, payoutReady: true
      const byHashRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs/${jobHash}`, { redirect: 'error' });
      assert.equal(byHashRes.status, 200);
      assert.equal(byHashRes.headers.get('x-antseed-forge-protocol'), 'forge-bridge/v1');
      const byHashBody = (await byHashRes.json()) as {
        protocol: string;
        job: { manifestHash: string; progress: { jobCompleted: boolean; payoutReady?: boolean } };
      };
      assert.equal(byHashBody.protocol, ANTSEED_FORGE_PROTOCOL);
      assert.equal(byHashBody.job.manifestHash, jobHash);
      assert.equal(byHashBody.job.progress.jobCompleted, true);
      assert.equal(byHashBody.job.progress.payoutReady, true);

      // Invalid jobHash returns 400
      for (const badPath of ['not-a-hex-hash', 'a'.repeat(63), 'A'.repeat(64), `${jobHash}/extra`]) {
        const badRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs/${badPath}`, { redirect: 'error' });
        assert.equal(badRes.status, 400);
        const badBody = (await badRes.json()) as { error: string; protocol: string };
        assert.equal(badBody.error, 'Invalid jobHash');
        assert.equal(badBody.protocol, ANTSEED_FORGE_PROTOCOL);
      }

      // Unknown valid 64-hex jobHash returns 404
      const unknownRes = await fetch(`${base}/v1/adapter/antseed/forge/jobs/${'f'.repeat(64)}`, { redirect: 'error' });
      assert.equal(unknownRes.status, 404);
      const unknownBody = (await unknownRes.json()) as { error: string; protocol: string };
      assert.equal(unknownBody.error, 'Forge job not found');
      assert.equal(unknownBody.protocol, ANTSEED_FORGE_PROTOCOL);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      coord.destroy();
    }
  });

  it('accepts 127.0.0.2 (127.0.0.0/8) loopback, rejects DNS-rebinding Host with 421, and handles multi-escrow /descriptor without collapsing', async () => {
    const escrowA = '0x1111111111111111111111111111111111111111';
    const escrowB = '0x2222222222222222222222222222222222222222';
    const mA = makeManifest({ jobId: 'multi-a', escrowContract: escrowA, chainId: 8453 });
    const mB = makeManifest({ jobId: 'multi-b', escrowContract: escrowB, chainId: 84532 });
    const hashA = computeForgeManifestHash(mA);
    const hashB = computeForgeManifestHash(mB);

    const multiCoord: ForgeCoordinatorLike = {
      listManifests: () => [mA, mB],
      getJobProgress: (jobHash) => ({
        jobHash,
        jobId: jobHash === hashA ? mA.jobId : mB.jobId,
        workloadKind: 'disagg_train',
        open: 4, leased: 0, completed: 0, totalSlots: 4,
        currentRound: 0, maxRounds: 5, jobCompleted: false, chokedWorkersCount: 0,
      }),
    };

    const adapter = new AntseedForgeAdapter({ serviceId: 'forge-multi-test' });
    const advList = adapter.buildForgeAdvertisements([mB, mA], ['cuda']);
    assert.equal(advList.length, 2);
    assert.equal(advList[0]!.chainId, 8453);
    assert.equal(advList[0]!.escrowContract, escrowA);
    assert.equal(advList[1]!.chainId, 84532);
    assert.equal(advList[1]!.escrowContract, escrowB);

    // Synthetic loopback socket check on 127.0.0.2 (127.0.0.0/8) + ::ffff:127.0.0.2
    const handler = adapter.createForgeHttpHandler(multiCoord);
    async function invokeSynthetic(path: string, host: string, localAddress: string): Promise<{ status: number; body: Record<string, unknown> }> {
      let status = 0;
      let rawBody = '';
      const fakeReq = {
        method: 'GET',
        url: path,
        headers: { host },
        rawHeaders: ['Host', host],
        socket: { localAddress },
      } as unknown as http.IncomingMessage;
      const fakeRes = {
        headersSent: false,
        writableEnded: false,
        destroyed: false,
        writeHead(code: number) { status = code; fakeRes.headersSent = true; return fakeRes; },
        end(chunk?: Buffer | string) {
          if (chunk) rawBody += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : chunk;
          fakeRes.writableEnded = true;
          return fakeRes;
        },
      };
      const handled = await handler(fakeReq, fakeRes as unknown as http.ServerResponse);
      assert.equal(handled, true);
      return { status, body: JSON.parse(rawBody) as Record<string, unknown> };
    }

    // 127.0.0.2 loopback Host accepted on 127.0.0.2 socket and returns multi-escrow descriptors
    const multiRes = await invokeSynthetic('/v1/adapter/antseed/forge/descriptor', '127.0.0.2:8080', '127.0.0.2');
    assert.equal(multiRes.status, 200);
    assert.equal(multiRes.body.multiEscrow, true);
    assert.equal(Object.hasOwn(multiRes.body, 'escrowContract'), false);
    assert.equal(Object.hasOwn(multiRes.body, 'chainId'), false);
    const descriptors = multiRes.body.descriptors as Array<{ escrowContract: string; chainId: number; jobs: Array<{ manifestHash: string }> }>;
    assert.equal(descriptors.length, 2);
    assert.equal(descriptors[0]!.escrowContract, escrowA);
    assert.equal(descriptors[0]!.chainId, 8453);
    assert.deepEqual(descriptors[0]!.jobs.map((j) => j.manifestHash), [hashA]);
    assert.equal(descriptors[1]!.escrowContract, escrowB);
    assert.equal(descriptors[1]!.chainId, 84532);
    assert.deepEqual(descriptors[1]!.jobs.map((j) => j.manifestHash), [hashB]);

    // ::ffff:127.0.0.2 socket accepts [::ffff:127.0.0.2]:8080 and query filters to single escrow/chain
    const filteredRes = await invokeSynthetic(
      `/v1/adapter/antseed/forge/descriptor?escrowContract=${escrowB}&chainId=84532`,
      '[::ffff:127.0.0.2]:8080',
      '::ffff:127.0.0.2',
    );
    assert.equal(filteredRes.status, 200);
    assert.equal(filteredRes.body.escrowContract, escrowB);
    assert.equal(filteredRes.body.chainId, 84532);
    assert.equal((filteredRes.body.jobs as Array<{ manifestHash: string }>).length, 1);
    assert.equal((filteredRes.body.jobs as Array<{ manifestHash: string }>)[0]!.manifestHash, hashB);

    // DNS-rebinding Host rejected with 421 on 127.0.0.2 socket
    const evilOnLoopback2 = await invokeSynthetic('/v1/adapter/antseed/forge/descriptor', 'evil.example', '127.0.0.2');
    assert.equal(evilOnLoopback2.status, 421);
    assert.equal(evilOnLoopback2.body.error, 'invalid_host');

    // Explicit adapter escrowContract + chainId config filters multi-escrow coordinator cleanly
    const pinnedAdapter = new AntseedForgeAdapter({ escrowContract: escrowA, chainId: 8453 });
    const pinnedHandler = pinnedAdapter.createForgeHttpHandler(multiCoord);
    let pinnedStatus = 0;
    let pinnedBody = '';
    const pinnedRes = {
      headersSent: false, writableEnded: false, destroyed: false,
      writeHead(code: number) { pinnedStatus = code; pinnedRes.headersSent = true; return pinnedRes; },
      end(c?: Buffer | string) { if (c) pinnedBody += Buffer.isBuffer(c) ? c.toString('utf8') : c; pinnedRes.writableEnded = true; return pinnedRes; },
    };
    await pinnedHandler(
      {
        method: 'GET',
        url: '/v1/adapter/antseed/forge/descriptor',
        headers: { host: '127.0.0.2:9000' },
        rawHeaders: ['Host', '127.0.0.2:9000'],
        socket: { localAddress: '127.0.0.2' },
      } as unknown as http.IncomingMessage,
      pinnedRes as unknown as http.ServerResponse,
    );
    assert.equal(pinnedStatus, 200);
    const parsedPinned = JSON.parse(pinnedBody) as { escrowContract: string; chainId: number; jobs: Array<{ manifestHash: string }> };
    assert.equal(parsedPinned.escrowContract, escrowA);
    assert.equal(parsedPinned.chainId, 8453);
    assert.deepEqual(parsedPinned.jobs.map((j) => j.manifestHash), [hashA]);

    // Invalid query filter returns 400
    const badQuery = await invokeSynthetic('/v1/adapter/antseed/forge/descriptor?chainId=0', '127.0.0.1:8080', '127.0.0.1');
    assert.equal(badQuery.status, 400);
  });
});
