import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import * as http from 'node:http';
import { chmod, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import {
  EngineIpcError,
  bindPrivateUnixSocket,
  generateWitnessKeyPair,
  hashTopkLogits,
  signWitnessReceipt,
} from '@tensorfold/core';
import {
  ForgeCoordinator,
  ForgeError,
  ForgeVerifier,
  ForgeWorkerDaemon,
  TF_GRAD_MODE,
  computeCheckpointSha256,
  computeNativeExecutionBindingHex,
  createLocalForgeClient,
  createNativeTensorFoldExecutor,
  decodePseudoGradient,
  encodePseudoGradient,
  signForgeManifest,
  unpackForgeArtifact,
  type ForgeJobManifest,
} from '../src/index.js';

const NOW_UNIX = Math.floor(Date.now() / 1000);
const ESCROW = '0x1111111111111111111111111111111111111111';
const PAYOUT = '0x5555555555555555555555555555555555555555';

function makeTrainManifest(totalParams = 64): ForgeJobManifest {
  const sponsor = generateWitnessKeyPair();
  return signForgeManifest(
    {
      version: 1,
      jobId: 'native-exec-train-1',
      modelId: 'Qwen/Qwen3-30B-A3B',
      modelCommitSha: 'a'.repeat(40),
      weightsMerkleRoot: 'b'.repeat(64),
      workloadKind: 'disagg_train',
      slotCount: 1,
      slotSpec: {
        kind: 'disagg_train',
        totalParams,
        innerSteps: 4,
        targetQuorum: 1,
        overcommitExtra: 0,
        outerLr: 0.5,
        outerMomentum: 0.5,
        maxRounds: 1,
        byzantineMode: 'trimmed_mean',
        maxByzantineFraction: 0.25,
      },
      bountyPerSlotUsdc: 250_000n,
      escrowContract: ESCROW,
      chainId: 8453,
      maxLeaseMs: 60_000,
      verificationPolicy: {
        minGradL2Norm: 0.01,
        maxGradL2Norm: 500,
        requireHeldoutChallenge: false,
        requireWitness: true,
        requireConfidential: false,
        minQuorumVerifiers: 1,
      },
      allowedBackends: ['mlx_tf', 'cuda'],
      minFreeMemMib: 4096,
      sponsorPubKeyHex: sponsor.publicKeyHex,
      createdAtUnix: NOW_UNIX - 30,
      expiresAtUnix: NOW_UNIX + 3600,
    },
    sponsor,
  );
}

describe('createNativeTensorFoldExecutor over verified 0600 Unix domain socket', () => {
  it('executes disagg_train over 0600 Unix socket, verifies witness_receipt, passes ForgeVerifier, and rejects 0644 socket / malformed payloads / timeout', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-native-exec-'));
    await chmod(dir, 0o700);
    const sockPath = join(dir, 'engine.sock');
    const engineKey = generateWitnessKeyPair();
    const manifest = makeTrainManifest(64);
    const initWeights = new Float32Array(64).fill(2.0);
    const ckptSha = computeCheckpointSha256(0, initWeights);

    type MockMode =
      | 'ok'
      | 'bad_witness'
      | 'wrong_binding'
      | 'missing_witness'
      | 'nan'
      | 'wrong_len'
      | 'stall'
      | 'malformed'
      | 'tensor_nan'
      | 'tensor_inf'
      | 'tensor_bad_shape'
      | 'tensor_corrupt_grad'
      | 'tensor_valid_grad';
    let mode: MockMode = 'ok';
    let lastReqBody = '';
    let lastAuthHeader: string | undefined;
    const heldRes: http.ServerResponse[] = [];

    const engineServer = http.createServer((req, res) => {
      assert.equal(req.method, 'POST');
      assert.equal(req.url, '/v1/forge/execute');
      lastAuthHeader = req.headers.authorization;
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        lastReqBody = Buffer.concat(chunks).toString('utf8');
        if (mode === 'stall') { heldRes.push(res); return; }
        if (mode === 'malformed') {
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end('not-valid-json{');
          return;
        }
        const reqObj = JSON.parse(lastReqBody) as {
          jobHash: string;
          slotIndex: number;
          roundIndex: number;
          checkpointSha256?: string;
        };
        const witnessHex = 'a'.repeat(64);
        const topkLogitSha256 = hashTopkLogits([[{ tokenId: 1, logit: 3.0 }]]);
        const instanceHex = 'c'.repeat(32);

        const makeSignedReceipt = (bindingHex: string) => {
          const signatureHex = signWitnessReceipt(engineKey, {
            witnessHex, bindingHex, promptTokens: 64, completionTokens: 32, topkLogitSha256, instanceHex, epoch: 3,
          });
          return {
            signingPubKeyHex: engineKey.publicKeyHex,
            signatureHex: mode === 'bad_witness' ? '0'.repeat(128) : signatureHex,
            witnessHex, bindingHex, promptTokens: 64, completionTokens: 32, topkLogitSha256, instanceHex, epoch: 3,
          };
        };

        if (
          mode === 'tensor_nan' ||
          mode === 'tensor_inf' ||
          mode === 'tensor_bad_shape' ||
          mode === 'tensor_corrupt_grad' ||
          mode === 'tensor_valid_grad'
        ) {
          let payloadTensors: Array<{ name: string; dtype: 'f32' | 'u8'; shape: number[]; dataBase64: string }>;
          let bindingTensors: Array<{ name: string; dtype: 'f32' | 'u8'; shape: number[]; sha256: string }>;
          if (mode === 'tensor_nan' || mode === 'tensor_inf') {
            const arr = new Float32Array([1.0, mode === 'tensor_nan' ? Number.NaN : Number.POSITIVE_INFINITY]);
            const bytes = new Uint8Array(arr.buffer);
            payloadTensors = [{ name: 'weights', dtype: 'f32', shape: [2], dataBase64: Buffer.from(bytes).toString('base64') }];
            bindingTensors = [{ name: 'weights', dtype: 'f32', shape: [2], sha256: createHash('sha256').update(bytes).digest('hex') }];
          } else if (mode === 'tensor_bad_shape') {
            const bytes = new Uint8Array(4);
            payloadTensors = [{ name: 'weights', dtype: 'f32', shape: [-1], dataBase64: Buffer.from(bytes).toString('base64') }];
            bindingTensors = [{ name: 'weights', dtype: 'f32', shape: [1], sha256: createHash('sha256').update(bytes).digest('hex') }];
          } else {
            const grad = encodePseudoGradient({
              values: new Float32Array(64).fill(0.25),
              mode: TF_GRAD_MODE.DENSE_INT8_BLK64,
              stepIndex: reqObj.roundIndex,
              innerSteps: 4,
            });
            if (mode === 'tensor_corrupt_grad') grad[grad.byteLength - 1] = grad[grad.byteLength - 1]! ^ 0xff;
            payloadTensors = [{ name: 'grad_frame', dtype: 'u8', shape: [grad.byteLength], dataBase64: Buffer.from(grad).toString('base64') }];
            bindingTensors = [{ name: 'grad_frame', dtype: 'u8', shape: [grad.byteLength], sha256: createHash('sha256').update(grad).digest('hex') }];
          }
          const bindingHex = computeNativeExecutionBindingHex({
            jobHash: reqObj.jobHash,
            slotIndex: reqObj.slotIndex,
            roundIndex: reqObj.roundIndex,
            ...(reqObj.checkpointSha256 ? { checkpointSha256: reqObj.checkpointSha256 } : {}),
            tensors: bindingTensors,
          });
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({
            tensors: payloadTensors,
            witness_receipt: makeSignedReceipt(bindingHex),
          }));
          return;
        }

        const delta = new Float32Array(mode === 'wrong_len' ? 32 : 64).fill(0.25);
        if (mode === 'nan') delta[5] = Number.NaN;
        const deltaBytes = new Uint8Array(delta.buffer);
        const deltaF32Base64 = Buffer.from(deltaBytes).toString('base64');
        const computedBinding = computeNativeExecutionBindingHex({
          jobHash: reqObj.jobHash,
          slotIndex: reqObj.slotIndex,
          roundIndex: reqObj.roundIndex,
          ...(reqObj.checkpointSha256 ? { checkpointSha256: reqObj.checkpointSha256 } : {}),
          deltaF32Bytes: deltaBytes,
        });
        const bindingHex = mode === 'wrong_binding' ? 'f'.repeat(64) : computedBinding;
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          deltaF32Base64,
          metrics: { grad_l2_norm: 2.0 },
          ...(mode === 'missing_witness' ? {} : { witness_receipt: makeSignedReceipt(bindingHex) }),
        }));
      });
    });

    await bindPrivateUnixSocket(engineServer, sockPath);
    try {
      // 1. Happy path integrated with ForgeWorkerDaemon (no allowSimulatedExecutor!) + ForgeVerifier
      const verifier = new ForgeVerifier({
        manifest,
        verifierSigner: generateWitnessKeyPair(),
        escrowJobIdBytes32: `0x${'44'.repeat(32)}`,
      });
      let verifiedArtifactBytes: Uint8Array | null = null;
      const coord = new ForgeCoordinator({
        onEvaluateSubmission: async (ctx) => {
          verifiedArtifactBytes = ctx.artifactBytes.slice();
          const res = await verifier.verifyArtifact(ctx.artifactBytes, {
            expectedWorkerAnonId: ctx.lease.workerAnonId,
            expectedSlotIndex: ctx.lease.slotIndex,
            expectedRoundIndex: ctx.lease.roundIndex,
            disaggTrain: { expectedRoundIndex: 0, currentWeights: initWeights },
          });
          return res.ok ? { accepted: true, attestation: res.attestation, payoutReady: true } : { accepted: false, reason: res.reason };
        },
      });
      const { jobHash } = coord.registerJob(manifest);
      coord.setRoundCheckpoint(jobHash, 0, initWeights, ckptSha);

      const executor = createNativeTensorFoldExecutor({
        socketPath: sockPath,
        backend: 'mlx_tf',
        timeoutMs: 2_000,
        requireEngineWitnessReceipt: true,
        expectedEnginePubKeyHex: engineKey.publicKeyHex,
      });
      assert.equal(executor.isSimulated, false);

      const worker = new ForgeWorkerDaemon({
        backend: 'mlx_tf',
        payoutAddress: PAYOUT,
        client: createLocalForgeClient(coord),
        executor,
      });
      const cycle = await worker.runOnce(jobHash);
      assert.equal(cycle.status, 'submitted');
      if (cycle.status === 'submitted') {
        assert.equal(cycle.outcome.accepted, true);
      }
      assert.equal(lastReqBody.includes(ckptSha), true, 'Request must include round checkpoint digest');
      assert.equal(lastReqBody.toLowerCase().includes(PAYOUT.slice(2)), false, 'Payout address must never be sent to native engine');
      assert.ok(verifiedArtifactBytes);
      const unpacked = unpackForgeArtifact(verifiedArtifactBytes!);
      const gradTensor = unpacked.tensors.find((t) => t.name === 'grad_frame');
      assert.ok(gradTensor);
      const decoded = decodePseudoGradient(gradTensor.data);
      assert.equal(decoded.totalParams, 64);
      assert.ok(Math.abs(decoded.values[0]! - 0.25) < 0.02);

      // Helper direct execute context for negative fail-closed tests
      const kp = generateWitnessKeyPair();
      const baseCtx = {
        manifest,
        lease: {
          leaseId: 'a'.repeat(32), jobHash, slotIndex: 0, roundIndex: 0, workloadKind: 'disagg_train' as const,
          workerAnonId: 'w-native-neg', leasedAtMs: Date.now(), expiresAtMs: Date.now() + 60_000, maxDeadlineMs: Date.now() + 60_000,
        },
        backend: 'mlx_tf' as const,
        workerAnonId: 'w-native-neg',
        payoutAddress: PAYOUT,
        witnessKeyPair: kp,
        witnessInstanceHex: 'd'.repeat(32),
        witnessEpoch: 1,
        signal: new AbortController().signal,
        effectiveMemBudgetMib: 8192,
      };

      // 2. Construction rejects invalid P-256 expectedEnginePubKeyHex and malformed apiKey, and auto-enables witness requirement when pubkey is pinned
      assert.throws(
        () => createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', expectedEnginePubKeyHex: 'not-a-p256-key' }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', apiKey: '' }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', apiKey: 'bad\r\nkey' }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', apiKey: ' padded ' }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', apiKey: 'ctrl\x07key' }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.throws(
        () => createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', apiKey: 'del\x7fkey' }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      const pinnedOnlyExec = createNativeTensorFoldExecutor({
        socketPath: sockPath,
        backend: 'mlx_tf',
        apiKey: 'forge-unix-secret',
        timeoutMs: 2_000,
        expectedEnginePubKeyHex: engineKey.publicKeyHex,
      });

      // 3. Forged / replayed bindingHex / missing witness receipt fail closed
      mode = 'bad_witness';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidWitness');
      mode = 'wrong_binding';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidWitness');
      mode = 'missing_witness';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidWitness');
      await assert.rejects(() => pinnedOnlyExec.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidWitness');

      // 4. Non-finite float32 in delta & resp.tensors, bad shape, corrupt grad_frame, length mismatch, malformed JSON fail closed
      mode = 'nan';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber');
      mode = 'tensor_nan';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber');
      mode = 'tensor_inf';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'NonFiniteNumber');
      mode = 'tensor_bad_shape';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidTensorLayout');
      mode = 'tensor_corrupt_grad';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'ChecksumMismatch');
      mode = 'tensor_valid_grad';
      const validGradOut = await pinnedOnlyExec.executeSlot(baseCtx);
      assert.equal(lastAuthHeader, 'Bearer forge-unix-secret');
      assert.ok(validGradOut.artifactBytes.byteLength > 0);
      mode = 'wrong_len';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'LengthMismatch');
      mode = 'malformed';
      await assert.rejects(() => executor.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');

      // 5. Timeout fails closed promptly
      mode = 'stall';
      const fastTimeoutExec = createNativeTensorFoldExecutor({ socketPath: sockPath, backend: 'mlx_tf', timeoutMs: 60 });
      const t0 = Date.now();
      await assert.rejects(() => fastTimeoutExec.executeSlot(baseCtx), (e: unknown) => e instanceof ForgeError && e.code === 'Timeout');
      assert.ok(Date.now() - t0 < 1_000);

      // 5. Rejects 0644 (world-readable) Unix socket via verifyOwnerOnlySocket
      mode = 'ok';
      await chmod(sockPath, 0o644);
      await assert.rejects(
        () => executor.executeSlot(baseCtx),
        (e: unknown) => e instanceof EngineIpcError && e.code === 'InsecureSocketPermissions',
      );
      coord.destroy();
    } finally {
      for (const r of heldRes) r.destroy();
      await new Promise<void>((r) => engineServer.close(() => r()));
      await rm(dir, { recursive: true, force: true });
    }
  });
});
