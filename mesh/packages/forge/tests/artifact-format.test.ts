import * as assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  FORGE_MAX_FRAME_BYTES,
  ForgeError,
  TF_FORGE_MAGIC,
  TF_FORGE_MAX_TENSORS,
  TF_FORGE_PREFIX_BYTES,
  TF_FORGE_TRAILER_BYTES,
  buildForgePreflightChecklist,
  packForgeArtifact,
  runForgeCli,
  unpackForgeArtifact,
  type PackForgeArtifactInput,
} from '../src/index.js';

function makeInput(pubKeyHex: string, overrides: Partial<PackForgeArtifactInput> = {}): PackForgeArtifactInput {
  const f32 = new Uint8Array(new Float32Array([1.25, -2.5, 3.75, 0.5]).buffer);
  const i8 = new Uint8Array([1, 2, 3, 4, 5, 6]);
  return {
    jobHash: 'a'.repeat(64),
    slotIndex: 3,
    roundIndex: 1,
    workloadKind: 'quant_slice',
    workerAnonId: 'anon-worker-42',
    workerPayoutAddress: '0x2222222222222222222222222222222222222222',
    backend: 'mlx_tf',
    nonceHex: '0123456789abcdef0123456789abcdef',
    timestampMs: 1_700_000_000_000,
    witnessPath: 'qwen3-30b/mlx_tf/tp1/q4_0/text',
    witnessDigestHex: 'c'.repeat(64),
    witnessSigningPubKeyHex: pubKeyHex,
    witnessReceiptSigHex: 'd'.repeat(128),
    witnessInstanceHex: 'e'.repeat(32),
    witnessEpoch: 7,
    promptTokens: 128,
    completionTokens: 64,
    topkLogitSha256: 'f'.repeat(64),
    tensors: [
      { name: 'layer.0.scales', dtype: 'f32', shape: [4], data: f32 },
      { name: 'layer.0.qweight', dtype: 'i8', shape: [2, 3], data: i8 },
    ],
    metrics: { proxy_err: 0.012, plain_err: 0.031 },
    ...overrides,
  };
}

function forgeRawArtifact(headerJson: string, payload: Uint8Array, reserved: [number, number, number] = [0, 0, 0]): Uint8Array {
  const headerBytes = Buffer.from(headerJson, 'utf8');
  const total = TF_FORGE_PREFIX_BYTES + headerBytes.byteLength + payload.byteLength + TF_FORGE_TRAILER_BYTES;
  const out = new Uint8Array(total);
  out.set(TF_FORGE_MAGIC, 0);
  out[4] = 1;
  out[5] = reserved[0];
  out[6] = reserved[1];
  out[7] = reserved[2];
  new DataView(out.buffer).setUint32(8, headerBytes.byteLength, false);
  out.set(headerBytes, TF_FORGE_PREFIX_BYTES);
  out.set(payload, TF_FORGE_PREFIX_BYTES + headerBytes.byteLength);
  const digest = createHash('sha256').update(out.subarray(0, total - TF_FORGE_TRAILER_BYTES)).digest();
  out.set(digest, total - TF_FORGE_TRAILER_BYTES);
  return out;
}

describe('TF-FORGE/v1 binary artifact container', () => {
  it('packs and unpacks multi-dtype tensors and metrics cleanly', () => {
    const kp = generateWitnessKeyPair();
    const input = makeInput(kp.publicKeyHex, {
      tensors: [
        { name: 't.f32', dtype: 'f32', shape: [2], data: new Uint8Array(8).fill(1) },
        { name: 't.bf16', dtype: 'bf16', shape: [3], data: new Uint8Array(6).fill(2) },
        { name: 't.i8', dtype: 'i8', shape: [4], data: new Uint8Array(4).fill(3) },
        { name: 't.u8', dtype: 'u8', shape: [5], data: new Uint8Array(5).fill(4) },
        { name: 't.i32', dtype: 'i32', shape: [2], data: new Uint8Array(8).fill(5) },
        { name: 't.u32', dtype: 'u32', shape: [1, 2], data: new Uint8Array(8).fill(6) },
      ],
    });
    const packed = packForgeArtifact(input);
    const unpacked = unpackForgeArtifact(packed);

    assert.equal(unpacked.header.jobHash, input.jobHash);
    assert.equal(unpacked.header.slotIndex, 3);
    assert.equal(unpacked.header.backend, 'mlx_tf');
    assert.equal(unpacked.tensors.length, 6);
    assert.equal(Object.getPrototypeOf(unpacked.header.metrics), null);
    assert.equal(unpacked.header.metrics?.proxy_err, 0.012);
    assert.deepEqual(Array.from(unpacked.tensors[0]!.data), Array.from(new Uint8Array(8).fill(1)));
    assert.deepEqual(Array.from(unpacked.tensors[5]!.data), Array.from(new Uint8Array(8).fill(6)));
    assert.equal(unpacked.artifactSha256.byteLength, 32);
  });

  it('rejects non-zero reserved bytes, whole-artifact tampering, and per-tensor SHA-256 tampering', () => {
    const kp = generateWitnessKeyPair();
    const packed = packForgeArtifact(makeInput(kp.publicKeyHex));

    // Tampered payload fails whole-artifact SHA-256
    const tampered = packed.slice();
    const flipIdx = tampered.byteLength - TF_FORGE_TRAILER_BYTES - 1;
    tampered[flipIdx] = tampered[flipIdx]! ^ 0xff;
    assert.throws(() => unpackForgeArtifact(tampered), (e: unknown) => e instanceof ForgeError && e.code === 'ChecksumMismatch');

    const headerLen = new DataView(packed.buffer, packed.byteOffset, packed.byteLength).getUint32(8, false);
    const headerText = new TextDecoder().decode(packed.subarray(TF_FORGE_PREFIX_BYTES, TF_FORGE_PREFIX_BYTES + headerLen));
    const payload = packed.subarray(TF_FORGE_PREFIX_BYTES + headerLen, packed.byteLength - TF_FORGE_TRAILER_BYTES);

    // Non-zero reserved byte even with re-signed trailer
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(headerText, payload, [0, 1, 0])),
      (e: unknown) => e instanceof ForgeError && e.code === 'NonZeroReserved',
    );

    // Per-tensor SHA-256 mismatch with valid whole-artifact trailer
    const parsedHeader = JSON.parse(headerText) as Record<string, unknown>;
    const tensors = parsedHeader.tensors as Array<Record<string, unknown>>;
    tensors[0]!.sha256 = '0'.repeat(64);
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(JSON.stringify(parsedHeader), payload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'TensorChecksumMismatch',
    );
  });

  it('rejects gaps, overlaps, trailing payload garbage, prototype pollution, non-finite metrics, and >64 tensors', () => {
    const kp = generateWitnessKeyPair();
    const base = makeInput(kp.publicKeyHex);
    const packed = packForgeArtifact(base);
    const headerLen = new DataView(packed.buffer, packed.byteOffset, packed.byteLength).getUint32(8, false);
    const headerText = new TextDecoder().decode(packed.subarray(TF_FORGE_PREFIX_BYTES, TF_FORGE_PREFIX_BYTES + headerLen));
    const payload = packed.subarray(TF_FORGE_PREFIX_BYTES + headerLen, packed.byteLength - TF_FORGE_TRAILER_BYTES);

    // Trailing payload garbage
    const extraPayload = new Uint8Array(payload.byteLength + 1);
    extraPayload.set(payload, 0);
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(headerText, extraPayload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'TrailingGarbage',
    );

    // Non-contiguous tensor offset (gap)
    const gapHeader = JSON.parse(headerText) as Record<string, unknown>;
    (gapHeader.tensors as Array<Record<string, unknown>>)[1]!.offset = 17;
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(JSON.stringify(gapHeader), extraPayload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidTensorLayout',
    );

    // Prototype pollution in header JSON
    const pollutedJson = headerText.replace('{', '{"__proto__":{"pwn":true},');
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(pollutedJson, payload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'PrototypePollution',
    );

    // Non-finite metric via JSON overflow (1e309 -> Infinity) rejected on unpack
    const infMetricJson = headerText.replace('"proxy_err":0.012', '"proxy_err":1e309');
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(infMetricJson, payload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidMetrics',
    );

    // Non-zero first tensor offset and overlapping tensors rejected on unpack
    const nonZeroFirst = JSON.parse(headerText) as Record<string, unknown>;
    (nonZeroFirst.tensors as Array<Record<string, unknown>>)[0]!.offset = 1;
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(JSON.stringify(nonZeroFirst), extraPayload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidTensorLayout',
    );

    const overlapHeader = JSON.parse(headerText) as Record<string, unknown>;
    (overlapHeader.tensors as Array<Record<string, unknown>>)[1]!.offset = 8;
    assert.throws(
      () => unpackForgeArtifact(forgeRawArtifact(JSON.stringify(overlapHeader), payload)),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidTensorLayout',
    );

    // Non-finite metrics rejected on pack
    assert.throws(
      () => packForgeArtifact(makeInput(kp.publicKeyHex, { metrics: { loss: Number.NaN } })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidMetrics',
    );
    assert.throws(
      () => packForgeArtifact(makeInput(kp.publicKeyHex, { metrics: { loss: Infinity } })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidMetrics',
    );

    // Backend mismatch vs witnessPath rejected
    assert.throws(
      () => packForgeArtifact(makeInput(kp.publicKeyHex, { backend: 'cuda' })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidWitness',
    );

    // > 64 tensors rejected
    const tooMany = Array.from({ length: TF_FORGE_MAX_TENSORS + 1 }, (_, i) => ({
      name: `t.${i}`,
      dtype: 'u8' as const,
      shape: [1],
      data: new Uint8Array([i & 0xff]),
    }));
    assert.throws(
      () => packForgeArtifact(makeInput(kp.publicKeyHex, { tensors: tooMany })),
      (e: unknown) => e instanceof ForgeError && e.code === 'TooManyTensors',
    );

    // > 16 MiB frame rejected
    assert.throws(
      () => unpackForgeArtifact(new Uint8Array(FORGE_MAX_FRAME_BYTES + 1)),
      (e: unknown) => e instanceof ForgeError && e.code === 'FrameTooLarge',
    );

    // Non-plain tensor object prototypes and unexpected fields rejected on pack
    class CustomTensor {
      name = 't.evil';
      dtype = 'u8' as const;
      shape = [1];
      data = new Uint8Array([1]);
    }
    assert.throws(
      () => packForgeArtifact(makeInput(kp.publicKeyHex, { tensors: [new CustomTensor()] })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidHeader',
    );
    assert.throws(
      () => packForgeArtifact(makeInput(kp.publicKeyHex, {
        tensors: [{ name: 't.extra', dtype: 'u8', shape: [1], data: new Uint8Array([1]), extra: 1 } as unknown as PackForgeArtifactInput['tensors'][number]],
      })),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidHeader',
    );
  });

  it('hardens antseed-forge CLI: symlink rejection, payout omission by default, TEE measurement output, and Terraform/wallet env filtering', async () => {
    const preflight = buildForgePreflightChecklist({
      TF_ZERO_LOG: '1',
      RLIMIT_CORE: '0',
      HF_HUB_DISABLE_TELEMETRY: '1',
      DO_NOT_TRACK: '1',
      MESA_SHADER_CACHE_DISABLE: '1',
      TF_VAR_db_host: 'internal.db',
      TF_VAR_wallet: '0xabc',
      TF_RPC_URL: 'https://rpc.example',
      TF_MNEMONIC: 'word1 word2',
    });
    assert.equal(preflight.sanitizedEnvKeys.includes('TF_ZERO_LOG'), true);
    assert.equal(preflight.sanitizedEnvKeys.includes('TF_VAR_db_host'), false);
    assert.equal(preflight.sanitizedEnvKeys.includes('TF_VAR_wallet'), false);
    assert.equal(preflight.sanitizedEnvKeys.includes('TF_RPC_URL'), false);
    assert.equal(preflight.sanitizedEnvKeys.includes('TF_MNEMONIC'), false);
    assert.equal(preflight.checks.find((c) => c.id === 'telemetry_and_caches')?.status, 'ok');
    const rlimitCheck = preflight.checks.find((c) => c.id === 'rlimit_core_zero');
    assert.equal(rlimitCheck?.status, 'ok');
    assert.match(rlimitCheck?.detail ?? '', /advisory/i);

    const dir = await mkdtemp(join(tmpdir(), 'tf-forge-cli-sec-'));
    try {
      const kp = generateWitnessKeyPair();
      const teeMeas = '9'.repeat(64);
      const packed = packForgeArtifact(makeInput(kp.publicKeyHex, { teeMeasurementSha256: teeMeas }));
      const artPath = join(dir, 'ok.tffg');
      const linkPath = join(dir, 'link.tffg');
      await writeFile(artPath, packed);
      await symlink(artPath, linkPath);

      // Default inspect-artifact MUST NOT emit workerPayoutAddress or forbidden 'tensors' key.
      const defRes = await runForgeCli(['inspect-artifact', artPath]);
      assert.equal(defRes.exitCode, 0);
      const defJson = JSON.parse(defRes.stdout) as Record<string, unknown>;
      assert.equal(defJson.workerPayoutAddress, undefined);
      assert.equal(defJson.tensors, undefined);
      assert.equal(Array.isArray(defJson.tensorMetadata), true);
      assert.equal((defJson.tensorMetadata as unknown[]).length, 2);
      assert.equal(defJson.teeMeasurementSha256, teeMeas);

      // Explicit --show-payout opt-in includes workerPayoutAddress.
      const showRes = await runForgeCli(['inspect-artifact', artPath, '--show-payout']);
      assert.equal(showRes.exitCode, 0);
      const showJson = JSON.parse(showRes.stdout) as Record<string, unknown>;
      assert.equal(showJson.workerPayoutAddress, '0x2222222222222222222222222222222222222222');

      // Symlink artifact MUST be rejected via O_NOFOLLOW.
      const symRes = await runForgeCli(['inspect-artifact', linkPath]);
      assert.equal(symRes.exitCode, 1);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
