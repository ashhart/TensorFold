import * as assert from 'node:assert/strict';
import { execFile as execFileCb } from 'node:child_process';
import { chmod, lstat, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import { generateVoucherIssuerKeys } from '@tensorfold/privacy';
import {
  ForgeCoordinator,
  ForgeCoordinatorError,
  ForgeError,
  ForgeHttpClient,
  ForgeHttpServer,
  isDirectCliExecution,
  loadBoundedJsonConfig,
  runForgeCli,
  signForgeManifest,
  validateServeCoordinatorConfig,
} from '../src/index.js';

const execFile = promisify(execFileCb);
const NOW_UNIX = Math.floor(Date.now() / 1000);
const ESCROW = '0x1111111111111111111111111111111111111111';
const PAYOUT = '0x5555555555555555555555555555555555555555';

describe('antseed-forge CLI daemon subcommands and symlink entrypoint', () => {
  it('resolves symlinked CLI entrypoints cleanly via realpathSync in-process and as a real child process', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-cli-sym-'));
    try {
      const target = join(dir, 'cli-real.js');
      const link = join(dir, 'antseed-forge-link');
      await writeFile(target, '// test\n', 'utf8');
      await symlink(target, link);

      assert.equal(isDirectCliExecution(target, pathToFileURL(target).href), true);
      assert.equal(isDirectCliExecution(link, pathToFileURL(target).href), true);
      assert.equal(isDirectCliExecution(target, pathToFileURL(link).href), true);
      assert.equal(isDirectCliExecution(join(dir, 'other.js'), pathToFileURL(target).href), false);

      // Spawn the real compiled dist/src/cli.js via a symlink
      const distCli = resolve('dist/src/cli.js');
      const binLink = join(dir, 'antseed-forge');
      await symlink(distCli, binLink);
      const { stdout } = await execFile(process.execPath, [binLink, 'preflight'], { timeout: 5_000 });
      const parsed = JSON.parse(stdout) as { cli: string; schemaVersion: number };
      assert.equal(parsed.cli, 'antseed-forge');
      assert.equal(parsed.schemaVersion, 1);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('rejects symlink, oversize, and prototype-polluted JSON configs in loadBoundedJsonConfig', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-cli-cfg-'));
    try {
      const realCfg = join(dir, 'ok.json');
      const symCfg = join(dir, 'sym.json');
      const bigCfg = join(dir, 'big.json');
      const evilCfg = join(dir, 'evil.json');
      await writeFile(realCfg, JSON.stringify({ host: '127.0.0.1', port: 0 }), 'utf8');
      await symlink(realCfg, symCfg);
      await writeFile(bigCfg, ' '.repeat(1024 * 1024 + 8), 'utf8');
      await writeFile(evilCfg, '{"__proto__":{"pwn":true}}', 'utf8');

      const loaded = await loadBoundedJsonConfig(realCfg);
      assert.equal(loaded.host, '127.0.0.1');
      await assert.rejects(() => loadBoundedJsonConfig(symCfg), ForgeError);
      await assert.rejects(() => loadBoundedJsonConfig(bigCfg), ForgeError);
      await assert.rejects(() => loadBoundedJsonConfig(evilCfg), ForgeError);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('validates options and runs live serve-coordinator (Unix 0600 + SQLite + relay), serve-relay (hop 1 & 2), and run-worker (--once + --pause-file)', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-cli-daemons-'));
    await chmod(dir, 0o700);
    try {
      // 1. Refuse non-loopback TCP coordinator & relay without explicit allowedHosts
      const badCoord = await runForgeCli(['serve-coordinator', '--host', '0.0.0.0', '--port', '0']);
      assert.equal(badCoord.exitCode, 1);
      const badRelay = await runForgeCli(['serve-relay', '--hop', '1', '--host', '0.0.0.0', '--port', '0']);
      assert.equal(badRelay.exitCode, 1);
      const badHop = await runForgeCli(['serve-relay', '--hop', '3']);
      assert.equal(badHop.exitCode, 1);
      const badWorker = await runForgeCli([
        'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT, '--coordinator-url', 'http://127.0.0.1:9999',
      ]);
      assert.equal(badWorker.exitCode, 1);

      // 2. Live serve-coordinator on 0600 Unix socket + SQLite receipt DB + ephemeral relay key
      const sockPath = join(dir, 'coord.sock');
      const dbPath = join(dir, 'receipts.db');
      const cfgPath = join(dir, 'coord.json');
      await writeFile(cfgPath, JSON.stringify({ unixSocketPath: sockPath, receiptDbPath: dbPath, enableRelay: true }), 'utf8');
      const coordAc = new AbortController();
      let readyCoord!: (d: Record<string, unknown>) => void;
      const coordReady = new Promise<Record<string, unknown>>((r) => { readyCoord = r; });
      const coordRun = runForgeCli(['serve-coordinator', '--config', cfgPath], process.env, {
        signal: coordAc.signal,
        onReady: readyCoord,
      });
      const coordDesc = await coordReady;
      assert.equal(coordDesc.command, 'serve-coordinator');
      assert.equal(coordDesc.listenMode, 'unix');
      assert.equal(coordDesc.receiptDbEnabled, true);
      assert.match(String(coordDesc.relayPubKeyHex), /^[0-9a-f]{64}$/);
      assert.equal((await lstat(sockPath)).mode & 0o777, 0o600);

      const unixClient = new ForgeHttpClient({ unixSocketPath: sockPath });
      const health = await unixClient.health();
      assert.equal(health.status, 'ok');
      assert.equal(health.stageState, 'STAGE_ACTIVE');
      assert.equal(health.relayEnabled, true);

      coordAc.abort();
      const coordRes = await coordRun;
      assert.equal(coordRes.exitCode, 0);
      await assert.rejects(() => lstat(sockPath));

      // 3. Live serve-relay --hop 1 and --hop 2 with sanitized startup descriptors (zero private key leakage)
      for (const hop of ['1', '2'] as const) {
        const relayAc = new AbortController();
        let readyRelay!: (d: Record<string, unknown>) => void;
        const relayReady = new Promise<Record<string, unknown>>((r) => { readyRelay = r; });
        const relayRun = runForgeCli(['serve-relay', '--hop', hop, '--allow-local-targets'], process.env, {
          signal: relayAc.signal,
          onReady: readyRelay,
        });
        const relayDesc = await relayReady;
        assert.equal(relayDesc.command, 'serve-relay');
        assert.equal(relayDesc.hop, Number(hop));
        assert.match(String(relayDesc.publicKeyHex), /^[0-9a-f]{64}$/);
        assert.equal(JSON.stringify(relayDesc).includes('privateKey'), false);
        relayAc.abort();
        const relayRes = await relayRun;
        assert.equal(relayRes.exitCode, 0);
      }

      // 4. Live run-worker --once against live ForgeHttpServer: both paused (--pause-file) and active execution!
      const sponsor = generateWitnessKeyPair();
      const manifest = signForgeManifest(
        {
          version: 1, jobId: 'cli-worker-job-1', modelId: 'Qwen/Qwen3-30B-A3B',
          modelCommitSha: 'a'.repeat(40), weightsMerkleRoot: 'b'.repeat(64),
          workloadKind: 'quant_slice', slotCount: 1,
          slotSpec: { kind: 'quant_slice', layerStart: 0, layerEnd: 1, expertsPerLayer: 1, targetBitWidths: [4] },
          bountyPerSlotUsdc: 100_000n, escrowContract: ESCROW, chainId: 8453, maxLeaseMs: 60_000,
          verificationPolicy: { maxProxyErr: 0.1, requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
          allowedBackends: ['mlx_tf'], minFreeMemMib: 1024, sponsorPubKeyHex: sponsor.publicKeyHex,
          createdAtUnix: NOW_UNIX - 30, expiresAtUnix: NOW_UNIX + 3600,
        },
        sponsor,
      );
      const coord = new ForgeCoordinator();
      const { jobHash } = coord.registerJob(manifest);
      const srv = new ForgeHttpServer({ coordinator: coord });
      await srv.start();
      try {
        // Pause file present -> preempted without claiming
        const pauseFile = join(dir, 'eco.pause');
        await writeFile(pauseFile, '1', 'utf8');
        const pausedRes = await runForgeCli([
          'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
          '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
          '--allow-simulated', '--pause-file', pauseFile, '--once',
        ]);
        assert.equal(pausedRes.exitCode, 0);
        const pausedJson = JSON.parse(pausedRes.stdout) as { lastStatus: string; cyclesCompleted: number };
        assert.equal(pausedJson.lastStatus, 'preempted');
        assert.equal(pausedJson.cyclesCompleted, 1);
        assert.equal(pausedRes.stdout.toLowerCase().includes(PAYOUT.slice(2)), false);

        // Remove pause file -> completes slot cleanly!
        await rm(pauseFile);
        const activeRes = await runForgeCli([
          'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
          '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
          '--allow-simulated', '--pause-file', pauseFile, '--job-hash', jobHash, '--once',
        ]);
        assert.equal(activeRes.exitCode, 0);
        const activeJson = JSON.parse(activeRes.stdout) as { lastStatus: string; executorMode: string; cyclesCompleted: number };
        assert.equal(activeJson.lastStatus, 'submitted');
        assert.equal(activeJson.executorMode, 'simulated');
        assert.equal(activeJson.cyclesCompleted, 1);
        assert.equal(activeRes.stdout.toLowerCase().includes(PAYOUT.slice(2)), false);
        assert.equal(coord.getJobProgress(jobHash).completed, 1);
      } finally {
        await srv.stop();
        coord.destroy();
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('enforces non-loopback auth, strict config validation, flag-swallowing rejection, dual-mode host default, and continuous worker cycle tracking', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-cli-harden-'));
    await chmod(dir, 0o700);
    try {
      // 1. Strict config validation rejects unknown keys and wrong-typed fields (never silent fallback)
      assert.throws(
        () => validateServeCoordinatorConfig({ powDifficultyBits: '16' }),
        (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
      );
      assert.throws(
        () => validateServeCoordinatorConfig({ unknownOption: true }),
        (e: unknown) => e instanceof ForgeCoordinatorError && e.code === 'InvalidConfig',
      );
      const mistypedCfg = join(dir, 'mistyped.json');
      await writeFile(mistypedCfg, JSON.stringify({ powDifficultyBits: '16' }), 'utf8');
      const mistypedRes = await runForgeCli(['serve-coordinator', '--config', mistypedCfg]);
      assert.equal(mistypedRes.exitCode, 1);

      const unknownKeyCfg = join(dir, 'unknown.json');
      await writeFile(unknownKeyCfg, JSON.stringify({ bogusKey: 42 }), 'utf8');
      const unknownKeyRes = await runForgeCli(['serve-coordinator', '--config', unknownKeyCfg]);
      assert.equal(unknownKeyRes.exitCode, 1);

      // 2. readNextArg rejects flag-swallowing (--receipt-db --enable-relay)
      const swallowedRes = await runForgeCli(['serve-coordinator', '--receipt-db', '--enable-relay']);
      assert.equal(swallowedRes.exitCode, 1);

      // 3. Non-loopback 0.0.0.0 bind fails closed without PoW (bits + secretHex), voucherScopedKeys, or --allow-unauthenticated
      const unauthNonLoopback = await runForgeCli([
        'serve-coordinator', '--host', '0.0.0.0', '--port', '0', '--allowed-hosts', 'forge.example.com',
      ]);
      assert.equal(unauthNonLoopback.exitCode, 1);
      const powBitsNoSecret = await runForgeCli([
        'serve-coordinator', '--host', '0.0.0.0', '--port', '0', '--allowed-hosts', 'forge.example.com', '--pow-bits', '12',
      ]);
      assert.equal(powBitsNoSecret.exitCode, 1);

      // All-zero powSecretHex with receiptDbPath fails closed inside try/finally without leaking open DB
      const zeroSecretCfg = join(dir, 'zero-secret.json');
      const zeroDbPath = join(dir, 'zero.db');
      await writeFile(zeroSecretCfg, JSON.stringify({
        receiptDbPath: zeroDbPath,
        powDifficultyBits: 12,
        powSecretHex: '00'.repeat(32),
      }), 'utf8');
      const zeroSecretRes = await runForgeCli(['serve-coordinator', '--config', zeroSecretCfg]);
      assert.equal(zeroSecretRes.exitCode, 1);

      // Non-loopback 0.0.0.0 succeeds with PoW (bits + secretHex), voucherScopedKeys, or --allow-unauthenticated
      const voucherKey = generateVoucherIssuerKeys(2048);
      const voucherCfg = join(dir, 'voucher.json');
      await writeFile(voucherCfg, JSON.stringify({
        host: '0.0.0.0',
        port: 0,
        allowedHosts: ['forge.example.com'],
        voucherScopedKeys: [{
          tierId: 'forge-worker',
          epoch: 1,
          publicKey: { n: voucherKey.publicKey.n.toString(10), e: voucherKey.publicKey.e.toString(10), keyBits: voucherKey.publicKey.keyBits },
        }],
      }), 'utf8');
      const vAc = new AbortController();
      let vReady!: (d: Record<string, unknown>) => void;
      const vP = new Promise<Record<string, unknown>>((r) => { vReady = r; });
      const vRun = runForgeCli(['serve-coordinator', '--config', voucherCfg], process.env, { signal: vAc.signal, onReady: vReady });
      const vDesc = await vP;
      assert.equal(vDesc.voucherEnabled, true);
      vAc.abort();
      assert.equal((await vRun).exitCode, 0);

      // Non-loopback 0.0.0.0 succeeds with powDifficultyBits + powSecretHex
      const powCfg = join(dir, 'pow.json');
      await writeFile(powCfg, JSON.stringify({
        host: '0.0.0.0',
        port: 0,
        allowedHosts: ['forge.example.com'],
        powDifficultyBits: 12,
        powSecretHex: 'ab'.repeat(32),
      }), 'utf8');
      const pAc = new AbortController();
      let pReady!: (d: Record<string, unknown>) => void;
      const pP = new Promise<Record<string, unknown>>((r) => { pReady = r; });
      const pRun = runForgeCli(['serve-coordinator', '--config', powCfg], process.env, { signal: pAc.signal, onReady: pReady });
      const pDesc = await pP;
      assert.equal(pDesc.powEnabled, true);
      pAc.abort();
      assert.equal((await pRun).exitCode, 0);

      // Non-loopback 0.0.0.0 succeeds with explicit --allow-unauthenticated
      const uAc = new AbortController();
      let uReady!: (d: Record<string, unknown>) => void;
      const uP = new Promise<Record<string, unknown>>((r) => { uReady = r; });
      const uRun = runForgeCli(
        ['serve-coordinator', '--host', '0.0.0.0', '--port', '0', '--allowed-hosts', 'forge.example.com', '--allow-unauthenticated'],
        process.env,
        { signal: uAc.signal, onReady: uReady },
      );
      const uDesc = await uP;
      assert.equal(uDesc.powEnabled, false);
      uAc.abort();
      assert.equal((await uRun).exitCode, 0);

      // 4. Dual-mode --unix-socket <sock> --host 127.0.0.1 (without --port) defaults port = 0 and listens on BOTH
      const dualSock = join(dir, 'dual.sock');
      const dualAc = new AbortController();
      let dualReady!: (d: Record<string, unknown>) => void;
      const dualP = new Promise<Record<string, unknown>>((r) => { dualReady = r; });
      const dualRun = runForgeCli(
        ['serve-coordinator', '--unix-socket', dualSock, '--host', '127.0.0.1'],
        process.env,
        { signal: dualAc.signal, onReady: dualReady },
      );
      const dualDesc = await dualP;
      assert.equal(dualDesc.listenMode, 'dual');
      assert.match(String(dualDesc.url), /^http:\/\/127\.0\.0\.1:\d+$/);
      assert.equal(dualDesc.socketPath, dualSock);
      dualAc.abort();
      assert.equal((await dualRun).exitCode, 0);

      // 5. Continuous run-worker (no --once / --max-rounds) increments cyclesCompleted & updates lastStatus
      const sponsor = generateWitnessKeyPair();
      const manifest = signForgeManifest(
        {
          version: 1, jobId: 'cli-cont-worker-1', modelId: 'Qwen/Qwen3-30B-A3B',
          modelCommitSha: 'a'.repeat(40), weightsMerkleRoot: 'b'.repeat(64),
          workloadKind: 'quant_slice', slotCount: 1,
          slotSpec: { kind: 'quant_slice', layerStart: 0, layerEnd: 1, expertsPerLayer: 1, targetBitWidths: [4] },
          bountyPerSlotUsdc: 100_000n, escrowContract: ESCROW, chainId: 8453, maxLeaseMs: 60_000,
          verificationPolicy: { maxProxyErr: 0.1, requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
          allowedBackends: ['mlx_tf'], minFreeMemMib: 1024, sponsorPubKeyHex: sponsor.publicKeyHex,
          createdAtUnix: NOW_UNIX - 30, expiresAtUnix: NOW_UNIX + 3600,
        },
        sponsor,
      );
      const coord = new ForgeCoordinator();
      const { jobHash } = coord.registerJob(manifest);
      const srv = new ForgeHttpServer({ coordinator: coord });
      await srv.start();
      try {
        const wAc = new AbortController();
        const wRun = runForgeCli([
          'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
          '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
          '--allow-simulated', '--job-hash', jobHash, '--idle-backoff-ms', '20',
        ], process.env, { signal: wAc.signal });
        const deadline = Date.now() + 5_000;
        while (coord.getJobProgress(jobHash).completed < 1 && Date.now() < deadline) {
          await new Promise((r) => setTimeout(r, 15));
        }
        wAc.abort();
        const wRes = await wRun;
        assert.equal(wRes.exitCode, 0);
        const wJson = JSON.parse(wRes.stdout) as { cyclesCompleted: number; lastStatus: string };
        assert.ok(wJson.cyclesCompleted >= 1, `Expected cyclesCompleted >= 1, got ${wJson.cyclesCompleted}`);
        assert.ok(['submitted', 'idle', 'preempted'].includes(wJson.lastStatus));
      } finally {
        await srv.stop();
        coord.destroy();
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('routes run-worker --hop2-target-url end-to-end through standalone Hop-1 and Hop-2 serve-relay daemons', async () => {
    const helpRes = await runForgeCli(['--help']);
    assert.equal(helpRes.exitCode, 0);
    assert.ok(helpRes.stdout.includes('--hop2-target-url'));

    const sponsor = generateWitnessKeyPair();
    const makeManifest = (jobId: string) => signForgeManifest(
      {
        version: 1, jobId, modelId: 'Qwen/Qwen3-30B-A3B',
        modelCommitSha: 'a'.repeat(40), weightsMerkleRoot: 'b'.repeat(64),
        workloadKind: 'quant_slice', slotCount: 1,
        slotSpec: { kind: 'quant_slice', layerStart: 0, layerEnd: 1, expertsPerLayer: 1, targetBitWidths: [4] },
        bountyPerSlotUsdc: 100_000n, escrowContract: ESCROW, chainId: 8453, maxLeaseMs: 60_000,
        verificationPolicy: { maxProxyErr: 0.1, requireHeldoutChallenge: false, requireWitness: true, requireConfidential: false, minQuorumVerifiers: 1 },
        allowedBackends: ['mlx_tf'], minFreeMemMib: 1024, sponsorPubKeyHex: sponsor.publicKeyHex,
        createdAtUnix: NOW_UNIX - 30, expiresAtUnix: NOW_UNIX + 3600,
      },
      sponsor,
    );

    const coord = new ForgeCoordinator();
    const { jobHash: job1 } = coord.registerJob(makeManifest('cli-hop2-job-1'));
    const { jobHash: job2 } = coord.registerJob(makeManifest('cli-hop2-job-2'));
    const { jobHash: job3 } = coord.registerJob(makeManifest('cli-hop2-job-3'));
    // Coordinator has NO embedded relayKeyPair: ONLY standalone Hop-1 -> Hop-2 routing can work!
    const srv = new ForgeHttpServer({ coordinator: coord });
    await srv.start();
    assert.equal(srv.relayPubKeyHex, undefined);

    const hop1Ac = new AbortController();
    const hop2Ac = new AbortController();
    let resolveHop1!: (d: Record<string, unknown>) => void;
    let resolveHop2!: (d: Record<string, unknown>) => void;
    const hop1Ready = new Promise<Record<string, unknown>>((r) => { resolveHop1 = r; });
    const hop2Ready = new Promise<Record<string, unknown>>((r) => { resolveHop2 = r; });
    const hop1Run = runForgeCli(['serve-relay', '--hop', '1', '--allow-local-targets'], process.env, {
      signal: hop1Ac.signal, onReady: resolveHop1,
    });
    const hop2Run = runForgeCli(['serve-relay', '--hop', '2', '--allow-local-targets'], process.env, {
      signal: hop2Ac.signal, onReady: resolveHop2,
    });

    try {
      const hop1Desc = await hop1Ready;
      const hop2Desc = await hop2Ready;
      const hop1Url = String(hop1Desc.url);
      const hop1Pub = String(hop1Desc.publicKeyHex);
      const hop2Url = String(hop2Desc.url);
      const hop2Pub = String(hop2Desc.publicKeyHex);

      // 1. Passing --hop2-target-url without hop1/pubkeys fails closed
      const incompleteRes = await runForgeCli([
        'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
        '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
        '--allow-simulated', '--hop2-target-url', hop2Url, '--once',
      ]);
      assert.equal(incompleteRes.exitCode, 1);

      // 2. End-to-end standalone Hop-1 -> Hop-2 -> Coordinator via --hop1-url/--hop1-pubkey/--hop2-pubkey/--hop2-target-url
      const res1 = await runForgeCli([
        'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
        '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
        '--allow-simulated',
        '--hop1-url', hop1Url, '--hop1-pubkey', hop1Pub,
        '--hop2-pubkey', hop2Pub, '--hop2-target-url', hop2Url,
        '--job-hash', job1, '--once',
      ]);
      assert.equal(res1.exitCode, 0, res1.stderr);
      const out1 = JSON.parse(res1.stdout) as { lastStatus: string; cyclesCompleted: number };
      assert.equal(out1.lastStatus, 'submitted');
      assert.equal(out1.cyclesCompleted, 1);
      assert.equal(coord.getJobProgress(job1).completed, 1);

      // 3. Also accepts --relay-hop1-url / --relay-hop1-pubkey / --relay-hop2-pubkey aliases with --hop2-target-url
      const res2 = await runForgeCli([
        'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
        '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
        '--allow-simulated',
        '--relay-hop1-url', hop1Url, '--relay-hop1-pubkey', hop1Pub,
        '--relay-hop2-pubkey', hop2Pub, '--hop2-target-url', hop2Url,
        '--job-hash', job2, '--once',
      ]);
      assert.equal(res2.exitCode, 0, res2.stderr);
      const out2 = JSON.parse(res2.stdout) as { lastStatus: string; cyclesCompleted: number };
      assert.equal(out2.lastStatus, 'submitted');
      assert.equal(out2.cyclesCompleted, 1);
      assert.equal(coord.getJobProgress(job2).completed, 1);

      // 4. Stopping standalone Hop-2 breaks the relay path (proves traffic genuinely traverses Hop-2, not direct coordinator)
      hop2Ac.abort();
      assert.equal((await hop2Run).exitCode, 0);
      const res3 = await runForgeCli([
        'run-worker', '--backend', 'mlx_tf', '--payout', PAYOUT,
        '--coordinator-url', srv.baseUrl, '--allow-private-coordinator',
        '--allow-simulated',
        '--hop1-url', hop1Url, '--hop1-pubkey', hop1Pub,
        '--hop2-pubkey', hop2Pub, '--hop2-target-url', hop2Url,
        '--job-hash', job3, '--once',
      ]);
      assert.equal(res3.exitCode, 1);
      assert.equal(coord.getJobProgress(job3).completed, 0);
    } finally {
      hop2Ac.abort();
      hop1Ac.abort();
      await Promise.allSettled([hop1Run, hop2Run]);
      await srv.stop();
      coord.destroy();
    }
  });
});
