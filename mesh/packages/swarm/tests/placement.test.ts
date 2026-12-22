import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import { generateWitnessKeyPair, type TensorFoldBackend } from '@tensorfold/core';
import {
  SwarmPlacementError,
  countActiveReplicasByStage,
  selectRarestStage,
  type SwarmManifest,
  type SwarmPeerDescriptor,
} from '../src/index.js';

const KEY = generateWitnessKeyPair().publicKeyHex;

function make405BManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: 'meta-llama/Llama-3.1-405B',
    modelCommitSha: 'b'.repeat(40),
    totalLayers: 128,
    dModel: 16384,
    createdAtMs: 1_765_000_000_000,
    stages: [
      {
        stageIndex: 0, startLayer: 0, endLayer: 23, minVramMib: 24_000,
        preferredBackends: ['cuda'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: 'a'.repeat(64),
      },
      {
        stageIndex: 1, startLayer: 24, endLayer: 63, minVramMib: 64_000,
        preferredBackends: ['mlx_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: 'b'.repeat(64),
      },
      {
        stageIndex: 2, startLayer: 64, endLayer: 103, minVramMib: 64_000,
        preferredBackends: ['mlx_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: 'c'.repeat(64),
      },
      {
        stageIndex: 3, startLayer: 104, endLayer: 127, minVramMib: 24_000,
        preferredBackends: ['vulkan_tf', 'mlx_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: 'd'.repeat(64),
      },
    ],
  };
}

function makePeer(
  peerId: string,
  stageIndex: number,
  backend: TensorFoldBackend,
  overrides: Partial<SwarmPeerDescriptor> = {},
): SwarmPeerDescriptor {
  return {
    peerId,
    endpoint: `https://${peerId}.swarm.example:8443`,
    backend,
    region: 'us-east-1',
    stageIndex,
    stageState: 'active',
    freeMemMib: 32_768,
    ecoMode: false,
    rttMs: 25,
    witnessVerified: true,
    signingPubkeyHex: KEY,
    tokensPerSec: 45,
    lastSeenMs: 1_000_000,
    ...overrides,
  };
}

test('100-node heterogeneous Mac Studio + RTX 5090 + Vulkan swarm balances every shard evenly', () => {
  const manifest = make405BManifest();
  const peers: SwarmPeerDescriptor[] = [];

  // 25 RTX 5090 (32 GiB cuda), 50 Mac Studio (128 GiB mlx_tf, half in ecoMode), 25 Vulkan (32 GiB vulkan_tf)
  interface JoiningNode {
    id: string;
    backend: TensorFoldBackend;
    freeMemMib: number;
    ecoMode: boolean;
  }
  const fleet: JoiningNode[] = [];
  for (let i = 0; i < 25; i++) {
    fleet.push({ id: `rtx5090-${i}`, backend: 'cuda', freeMemMib: 32_768, ecoMode: i % 3 === 0 });
    fleet.push({ id: `mac-studio-${i * 2}`, backend: 'mlx_tf', freeMemMib: 131_072, ecoMode: i % 2 === 0 });
    fleet.push({ id: `mac-studio-${i * 2 + 1}`, backend: 'mlx_tf', freeMemMib: 131_072, ecoMode: i % 2 === 1 });
    fleet.push({ id: `vulkan-gpu-${i}`, backend: 'vulkan_tf', freeMemMib: 32_768, ecoMode: i % 4 === 0 });
  }
  assert.equal(fleet.length, 100);

  for (const node of fleet) {
    const decision = selectRarestStage({
      manifest,
      peers,
      candidateFreeMemMib: node.freeMemMib,
      candidateBackend: node.backend,
      ecoMode: node.ecoMode,
    });
    assert.ok(decision !== null, `Node ${node.id} should fit at least one stage`);
    if (!decision) throw new Error('unreachable');
    const required = node.ecoMode ? Math.ceil(decision.stage.minVramMib * 1.25) : decision.stage.minVramMib;
    assert.ok(node.freeMemMib >= required, 'Must respect VRAM and Eco Mode headroom ceiling');
    peers.push(makePeer(node.id, decision.stageIndex, node.backend, {
      freeMemMib: node.freeMemMib,
      ecoMode: node.ecoMode,
    }));
  }

  const finalCounts = countActiveReplicasByStage(manifest, peers);
  assert.equal(finalCounts.reduce((a, b) => a + b, 0), 100);
  assert.deepEqual(finalCounts, [25, 25, 25, 25]);

  // Verify backend affinity concentrated hardware onto preferred stages
  const stage0Cuda = peers.filter((p) => p.stageIndex === 0 && p.backend === 'cuda').length;
  const stage3Vulkan = peers.filter((p) => p.stageIndex === 3 && p.backend === 'vulkan_tf').length;
  const middleMlx = peers.filter((p) => (p.stageIndex === 1 || p.stageIndex === 2) && p.backend === 'mlx_tf').length;
  assert.equal(stage0Cuda, 25);
  assert.equal(stage3Vulkan, 25);
  assert.equal(middleMlx, 50);
});

test('selectRarestStage respects Eco Mode RAM headroom multiplier and returns null if none fit', () => {
  const manifest = make405BManifest();
  // 26_000 MiB fits 24_000 MiB in full mode, but NOT in ecoMode (24_000 * 1.25 = 30_000)
  const fullDecision = selectRarestStage({
    manifest,
    peers: [],
    candidateFreeMemMib: 26_000,
    candidateBackend: 'vulkan_tf',
    ecoMode: false,
  });
  assert.ok(fullDecision !== null);
  if (!fullDecision) throw new Error('unreachable');
  assert.equal(fullDecision.stageIndex, 3);
  assert.equal(fullDecision.effectiveRequiredVramMib, 24_000);

  const ecoDecision = selectRarestStage({
    manifest,
    peers: [],
    candidateFreeMemMib: 26_000,
    candidateBackend: 'vulkan_tf',
    ecoMode: true,
  });
  assert.equal(ecoDecision, null);
});

test('countActiveReplicasByStage ignores draining, paused, unverified, duplicate, and stale peers', () => {
  const manifest = make405BManifest();
  const peers: SwarmPeerDescriptor[] = [
    makePeer('active-0', 0, 'cuda', { lastSeenMs: 9_900 }),
    makePeer('active-0', 0, 'cuda', { lastSeenMs: 9_900 }), // duplicate
    makePeer('draining-0', 0, 'cuda', { stageState: 'draining', lastSeenMs: 9_900 }),
    makePeer('paused-0', 0, 'cuda', { stageState: 'paused', lastSeenMs: 9_900 }),
    makePeer('unverified-0', 0, 'cuda', { witnessVerified: false, lastSeenMs: 9_900 }),
    makePeer('stale-1', 1, 'mlx_tf', { lastSeenMs: 1_000 }),
    makePeer('fresh-1', 1, 'mlx_tf', { lastSeenMs: 9_800 }),
  ];

  const counts = countActiveReplicasByStage(manifest, peers, { nowMs: 10_000, maxPeerStalenessMs: 5_000 });
  assert.deepEqual(counts, [1, 1, 0, 0]);

  const decision = selectRarestStage({
    manifest,
    peers,
    candidateFreeMemMib: 131_072,
    candidateBackend: 'mlx_tf',
    ecoMode: false,
    nowMs: 10_000,
    maxPeerStalenessMs: 5_000,
  });
  assert.ok(decision !== null);
  if (!decision) throw new Error('unreachable');
  assert.equal(decision.stageIndex, 2); // Stage 2 has 0 active replicas & prefers mlx_tf
  assert.equal(decision.preferredBackendMatch, true);
});

test('P2: placement guards against NaN/non-finite metrics and picks freshest lastSeenMs for duplicate peerIds', () => {
  const manifest = make405BManifest();
  const peers: SwarmPeerDescriptor[] = [
    // Duplicate peer-a: older record is draining, newer record is active -> freshest wins!
    makePeer('peer-a', 0, 'cuda', { stageState: 'draining', lastSeenMs: 1_000 }),
    makePeer('peer-a', 0, 'cuda', { stageState: 'active', lastSeenMs: 9_500 }),
    // Duplicate peer-b: older record is active, newer record is draining -> freshest wins (not counted)!
    makePeer('peer-b', 1, 'mlx_tf', { stageState: 'active', lastSeenMs: 2_000 }),
    makePeer('peer-b', 1, 'mlx_tf', { stageState: 'draining', lastSeenMs: 9_800 }),
    // Corrupt NaN / Infinity metrics must be ignored fail-closed
    makePeer('nan-rtt', 2, 'mlx_tf', { rttMs: Number.NaN, lastSeenMs: 9_900 }),
    makePeer('inf-tps', 2, 'mlx_tf', { tokensPerSec: Number.POSITIVE_INFINITY, lastSeenMs: 9_900 }),
    makePeer('nan-mem', 3, 'vulkan_tf', { freeMemMib: Number.NaN, lastSeenMs: 9_900 }),
    makePeer('neg-seen', 3, 'vulkan_tf', { lastSeenMs: -5 }),
  ];

  const counts = countActiveReplicasByStage(manifest, peers, { nowMs: 10_000, maxPeerStalenessMs: 5_000 });
  assert.deepEqual(counts, [1, 0, 0, 0]);

  assert.throws(
    () => countActiveReplicasByStage(manifest, peers, { nowMs: Number.NaN, maxPeerStalenessMs: 5_000 }),
    SwarmPlacementError,
  );
  assert.throws(
    () => countActiveReplicasByStage(manifest, peers, { nowMs: 10_000, maxPeerStalenessMs: -1 }),
    SwarmPlacementError,
  );
});
