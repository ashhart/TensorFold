import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  SwarmManifestError,
  computeManifestHash,
  formatSwarmMagnet,
  parseSwarmMagnet,
  validateSwarmManifest,
  verifyManifestMatchesMagnet,
  type SwarmManifest,
} from '../src/index.js';

const COMMIT_SHA = 'a'.repeat(40);
const SHARD_0 = '1'.repeat(64);
const SHARD_1 = '2'.repeat(64);
const SHARD_2 = '3'.repeat(64);

function makeValidManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: 'Qwen/Qwen3-235B-A22B',
    modelCommitSha: COMMIT_SHA,
    totalLayers: 96,
    dModel: 4096,
    createdAtMs: 1_765_000_000_000,
    stages: [
      {
        stageIndex: 0,
        startLayer: 0,
        endLayer: 31,
        minVramMib: 24_576,
        preferredBackends: ['cuda'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: SHARD_0,
      },
      {
        stageIndex: 1,
        startLayer: 32,
        endLayer: 63,
        minVramMib: 49_152,
        preferredBackends: ['mlx_tf'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: SHARD_1,
      },
      {
        stageIndex: 2,
        startLayer: 64,
        endLayer: 95,
        minVramMib: 24_576,
        preferredBackends: ['vulkan_tf', 'mlx_tf'],
        requiredDtypeWan: 'int8_blk64',
        requiredDtypeLan: 'bf16',
        weightShardSha256: SHARD_2,
      },
    ],
  };
}

test('computeManifestHash is deterministic independent of key insertion order', () => {
  const m1 = makeValidManifest();
  const m2: SwarmManifest = {
    stages: [
      {
        weightShardSha256: SHARD_0,
        requiredDtypeLan: 'bf16',
        requiredDtypeWan: 'int8_blk64',
        preferredBackends: ['cuda'],
        minVramMib: 24_576,
        endLayer: 31,
        startLayer: 0,
        stageIndex: 0,
      },
      m1.stages[1]!,
      m1.stages[2]!,
    ],
    createdAtMs: m1.createdAtMs,
    dModel: m1.dModel,
    totalLayers: m1.totalLayers,
    modelCommitSha: m1.modelCommitSha,
    modelId: m1.modelId,
    version: 1,
  };

  const h1 = computeManifestHash(m1);
  const h2 = computeManifestHash(m2);
  assert.equal(h1, h2);
  assert.match(h1, /^[0-9a-f]{64}$/);

  const mutated: SwarmManifest = { ...m1, dModel: 8192 };
  assert.notEqual(computeManifestHash(mutated), h1);
});

test('formatSwarmMagnet and parseSwarmMagnet round-trip cleanly and verify manifest', () => {
  const manifest = makeValidManifest();
  const hash = computeManifestHash(manifest);
  const uri = formatSwarmMagnet(manifest);
  assert.equal(uri, `tensorfold://swarm/${hash}?model=Qwen/Qwen3-235B-A22B&stages=3`);

  const parsed = parseSwarmMagnet(uri);
  assert.deepEqual(parsed, {
    manifestHash: hash,
    modelId: 'Qwen/Qwen3-235B-A22B',
    stages: 3,
  });
  assert.equal(verifyManifestMatchesMagnet(manifest, uri), true);
  assert.equal(verifyManifestMatchesMagnet({ ...manifest, totalLayers: 95, stages: manifest.stages }, uri), false);
  assert.equal(verifyManifestMatchesMagnet({ ...manifest, modelId: 'other/model' }, uri), false);
});

test('validateSwarmManifest rejects non-contiguous, overlapping, and incomplete layers', () => {
  const base = makeValidManifest();

  const withGap: SwarmManifest = {
    ...base,
    stages: [
      base.stages[0]!,
      { ...base.stages[1]!, startLayer: 33 },
      base.stages[2]!,
    ],
  };
  assert.throws(() => validateSwarmManifest(withGap), (err: unknown) =>
    err instanceof SwarmManifestError && err.code === 'NonContiguousLayers',
  );

  const withOverlap: SwarmManifest = {
    ...base,
    stages: [
      base.stages[0]!,
      { ...base.stages[1]!, startLayer: 31 },
      base.stages[2]!,
    ],
  };
  assert.throws(() => validateSwarmManifest(withOverlap), (err: unknown) =>
    err instanceof SwarmManifestError && err.code === 'NonContiguousLayers',
  );

  const shortEnd: SwarmManifest = {
    ...base,
    stages: [
      base.stages[0]!,
      base.stages[1]!,
      { ...base.stages[2]!, endLayer: 94 },
    ],
  };
  assert.throws(() => validateSwarmManifest(shortEnd), (err: unknown) =>
    err instanceof SwarmManifestError && err.code === 'NonContiguousLayers',
  );
});

test('validateSwarmManifest rejects invalid commit SHA, shard hashes, dModel, and stage count', () => {
  const base = makeValidManifest();

  assert.throws(
    () => validateSwarmManifest({ ...base, modelCommitSha: 'A'.repeat(40) }),
    (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidModelCommitSha',
  );
  assert.throws(
    () => validateSwarmManifest({ ...base, modelCommitSha: 'a'.repeat(39) }),
    (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidModelCommitSha',
  );
  assert.throws(
    () => validateSwarmManifest({
      ...base,
      stages: [{ ...base.stages[0]!, weightShardSha256: 'z'.repeat(64) }, base.stages[1]!, base.stages[2]!],
    }),
    (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidShardSha256',
  );
  assert.throws(
    () => validateSwarmManifest({ ...base, dModel: 0 }),
    (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidDModel',
  );
  assert.throws(
    () => validateSwarmManifest({ ...base, stages: [] }),
    (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidStages',
  );
  const tooMany = Array.from({ length: 65 }, (_, i) => ({
    stageIndex: i,
    startLayer: i,
    endLayer: i,
    minVramMib: 1024,
    requiredDtypeWan: 'int8_blk64' as const,
    requiredDtypeLan: 'bf16' as const,
    weightShardSha256: SHARD_0,
  }));
  assert.throws(
    () => validateSwarmManifest({ ...base, totalLayers: 65, stages: tooMany }),
    (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidStages',
  );
});

test('parseSwarmMagnet fails closed on malformed URIs', () => {
  const validHash = 'f'.repeat(64);
  const badUris = [
    `https://swarm/${validHash}?model=foo&stages=3`,
    `tensorfold://swarm/${'F'.repeat(64)}?model=foo&stages=3`,
    `tensorfold://swarm/${validHash}?model=foo&stages=0`,
    `tensorfold://swarm/${validHash}?model=foo&stages=65`,
    `tensorfold://swarm/${validHash}?model=../etc&stages=3`,
    `tensorfold://swarm/${validHash}?model=foo&stages=3&extra=1`,
    `tensorfold://user:pass@swarm/${validHash}?model=foo&stages=3`,
    `tensorfold://swarm/${validHash}?model=foo&stages=3#frag`,
  ];
  for (const uri of badUris) {
    assert.throws(
      () => parseSwarmMagnet(uri),
      (err: unknown) => err instanceof SwarmManifestError && err.code === 'InvalidMagnetUri',
      `Expected failure for ${uri}`,
    );
  }
});
