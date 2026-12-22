import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import { TF_ACT_DTYPE, generateWitnessKeyPair, type TensorFoldBackend } from '@tensorfold/core';
import {
  SwarmPeerDirectory,
  SwarmRouter,
  SwarmRouterError,
  selectHopDtype,
  signPeerAdvertisement,
  type SwarmManifest,
  type SwarmPeerDescriptor,
} from '../src/index.js';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeManifest(): SwarmManifest {
  return {
    version: 1,
    modelId: 'Qwen/Qwen3-235B',
    modelCommitSha: 'c'.repeat(40),
    totalLayers: 60,
    dModel: 4096,
    createdAtMs: 1_765_000_000_000,
    stages: [
      {
        stageIndex: 0, startLayer: 0, endLayer: 19, minVramMib: 20_000,
        preferredBackends: ['cuda'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: '1'.repeat(64),
      },
      {
        stageIndex: 1, startLayer: 20, endLayer: 39, minVramMib: 40_000,
        preferredBackends: ['mlx_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: '2'.repeat(64),
      },
      {
        stageIndex: 2, startLayer: 40, endLayer: 59, minVramMib: 20_000,
        preferredBackends: ['vulkan_tf'], requiredDtypeWan: 'int8_blk64', requiredDtypeLan: 'bf16',
        weightShardSha256: '3'.repeat(64),
      },
    ],
  };
}

function makePeer(
  peerId: string,
  stageIndex: number,
  backend: TensorFoldBackend,
  region: string,
  rttMs: number,
  tokensPerSec: number,
  overrides: Partial<SwarmPeerDescriptor> = {},
): SwarmPeerDescriptor {
  return {
    peerId,
    endpoint: `https://${peerId}.example:8443`,
    backend,
    region,
    stageIndex,
    stageState: 'active',
    freeMemMib: 65_536,
    ecoMode: false,
    rttMs,
    witnessVerified: true,
    signingPubkeyHex: generateWitnessKeyPair().publicKeyHex,
    tokensPerSec,
    lastSeenMs: 100_000,
    ...overrides,
  };
}

test('tit-for-tat prefers fast verified peers and 5% optimistic unchoking probes newcomers', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter();

  router.registerPeer(makePeer('s0-fast', 0, 'cuda', 'eu-london', 10, 120));
  router.registerPeer(makePeer('s1-incumbent', 1, 'mlx_tf', 'us-ny', 40, 90));
  router.registerPeer(makePeer('s1-newcomer', 1, 'mlx_tf', 'us-ny', 45, 50));
  router.registerPeer(makePeer('s2-fast', 2, 'vulkan_tf', 'ap-tokyo', 80, 75));

  for (let i = 0; i < 15; i++) {
    router.recordHopOutcome('s0-fast', { ok: true, hopMs: 15, tokensPerSec: 120 });
    router.recordHopOutcome('s1-incumbent', { ok: true, hopMs: 25, tokensPerSec: 90 });
    router.recordHopOutcome('s2-fast', { ok: true, hopMs: 30, tokensPerSec: 75 });
  }

  // With probeRate = 0, incumbent always wins
  const deterministic = router.selectRoute(manifest, { probeRate: 0 });
  assert.equal(deterministic.hops[1]!.peer.peerId, 's1-incumbent');
  assert.equal(deterministic.optimisticStageIndex, null);

  // With default 5% probeRate across 2000 routes, newcomer is probed ~5% of the time
  const rng = mulberry32(42);
  let newcomerPicks = 0;
  let incumbentPicks = 0;
  const total = 2000;
  for (let i = 0; i < total; i++) {
    const route = router.selectRoute(manifest, { rng });
    if (route.hops[1]!.peer.peerId === 's1-newcomer') {
      assert.equal(route.hops[1]!.optimisticProbe, true);
      assert.equal(route.optimisticStageIndex, 1);
      newcomerPicks += 1;
    } else {
      assert.equal(route.hops[1]!.peer.peerId, 's1-incumbent');
      assert.equal(route.hops[1]!.optimisticProbe, false);
      incumbentPicks += 1;
    }
  }
  const probeRatio = newcomerPicks / total;
  assert.ok(probeRatio > 0.03 && probeRatio < 0.08, `Expected ~5% optimistic probing, got ${(probeRatio * 100).toFixed(2)}%`);
  assert.equal(newcomerPicks + incumbentPicks, total);
});

test('draining, paused, unverified, shadow-cheating, and invalid-witness peers receive zero new routes', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter();

  router.registerPeer(makePeer('s0-draining', 0, 'cuda', 'eu-london', 5, 200));
  router.registerPeer(makePeer('s0-healthy', 0, 'cuda', 'eu-london', 20, 80));
  router.registerPeer(makePeer('s1-cheater', 1, 'mlx_tf', 'us-ny', 10, 300));
  router.registerPeer(makePeer('s1-honest', 1, 'mlx_tf', 'us-ny', 50, 70));
  router.registerPeer(makePeer('s2-forger', 2, 'vulkan_tf', 'ap-tokyo', 10, 300));
  router.registerPeer(makePeer('s2-honest', 2, 'vulkan_tf', 'ap-tokyo', 60, 60));

  router.updatePeerState('s0-draining', { stageState: 'draining' });
  router.recordShadowVerdict('s1-cheater', false, 'shadow_logit_divergence');
  router.recordHopOutcome('s2-forger', { ok: false, hopMs: 12, witnessValid: false });

  // Re-registering a choked peer cannot unchoke it!
  router.registerPeer(makePeer('s1-cheater', 1, 'mlx_tf', 'us-ny', 5, 500));
  assert.equal(router.getPeerScore('s1-cheater')?.choked, true);
  assert.equal(router.getPeerScore('s1-cheater')?.shadowStrikes, 1);
  assert.equal(router.getPeerScore('s2-forger')?.choked, true);
  assert.equal(router.getPeerScore('s2-forger')?.witnessStrikes, 1);

  for (let i = 0; i < 20; i++) {
    const route = router.selectRoute(manifest, { probeRate: 1.0, rng: mulberry32(i + 1) });
    assert.deepEqual(
      route.hops.map((h) => h.peer.peerId),
      ['s0-healthy', 's1-honest', 's2-honest'],
    );
  }

  // Fails closed when a stage has zero eligible peers
  router.chokePeer('s2-honest', 'manual_quarantine');
  assert.throws(
    () => router.selectRoute(manifest),
    (err: unknown) => err instanceof SwarmRouterError && err.code === 'NoEligiblePeer',
  );
});

test('selectHopDtype and selectRoute choose BF16 on LAN (<15ms) and INT8_BLK64 on WAN/cross-timezone (>=15ms)', () => {
  assert.equal(selectHopDtype(2), TF_ACT_DTYPE.BF16);
  assert.equal(selectHopDtype(14.9), TF_ACT_DTYPE.BF16);
  assert.equal(selectHopDtype(15), TF_ACT_DTYPE.INT8_BLK64);
  assert.equal(selectHopDtype(85), TF_ACT_DTYPE.INT8_BLK64);

  const manifest = makeManifest();

  // LAN / Thunderbolt 5 cluster (all same region, <15ms RTT) -> BF16 everywhere
  const lanRouter = new SwarmRouter();
  lanRouter.registerPeer(makePeer('tb-0', 0, 'cuda', 'lan-studio', 1.2, 100));
  lanRouter.registerPeer(makePeer('tb-1', 1, 'mlx_tf', 'lan-studio', 2.0, 100));
  lanRouter.registerPeer(makePeer('tb-2', 2, 'mlx_tf', 'lan-studio', 2.5, 100));
  const lanRoute = lanRouter.selectRoute(manifest, { probeRate: 0 });
  assert.deepEqual(
    lanRoute.hops.map((h) => h.dtype),
    [TF_ACT_DTYPE.BF16, TF_ACT_DTYPE.BF16, TF_ACT_DTYPE.BF16],
  );

  // Cross-continent WAN: London (local 8ms) -> NY (75ms) -> Tokyo (140ms)
  const wanRouter = new SwarmRouter();
  wanRouter.registerPeer(makePeer('lon-5090', 0, 'cuda', 'eu-london', 8, 130));
  wanRouter.registerPeer(makePeer('ny-mac', 1, 'mlx_tf', 'us-ny', 75, 90));
  wanRouter.registerPeer(makePeer('tyo-vk', 2, 'vulkan_tf', 'ap-tokyo', 140, 70));
  const wanRoute = wanRouter.selectRoute(manifest, { probeRate: 0 });
  assert.deepEqual(
    wanRoute.hops.map((h) => h.dtype),
    [TF_ACT_DTYPE.BF16, TF_ACT_DTYPE.INT8_BLK64, TF_ACT_DTYPE.INT8_BLK64],
  );
});

test('registerPeer fails closed on invalid P-256 signingPubkeyHex or expectedWitnessDigestHex', () => {
  const router = new SwarmRouter();
  const badPeer = makePeer('bad-key', 0, 'cuda', 'eu-london', 10, 50, { signingPubkeyHex: '04' + '00'.repeat(64) });
  assert.throws(
    () => router.registerPeer(badPeer),
    (err: unknown) => err instanceof SwarmRouterError && err.code === 'InvalidPeer',
  );
  const badWitnessPeer = makePeer('bad-wit', 0, 'cuda', 'eu-london', 10, 50, {
    expectedWitnessDigestHex: 'A'.repeat(64),
  });
  assert.throws(
    () => router.registerPeer(badWitnessPeer),
    (err: unknown) => err instanceof SwarmRouterError && err.code === 'InvalidPeer',
  );
  const goodWitnessPeer = makePeer('good-wit', 0, 'cuda', 'eu-london', 10, 50, {
    expectedWitnessDigestHex: 'a'.repeat(64),
  });
  router.registerPeer(goodWitnessPeer);
  assert.equal(router.getPeer('good-wit')?.expectedWitnessDigestHex, 'a'.repeat(64));
});

test('P2: router enforces maxPeers cap, unregisterPeer, pruneStalePeers, and never refreshes lastSeenMs on failed hops', () => {
  const router = new SwarmRouter({ maxPeers: 2 });
  router.registerPeer(makePeer('p1', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 1_000 }));
  router.registerPeer(makePeer('p2', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 2_000 }));

  // 3rd distinct peer exceeds maxPeers=2
  assert.throws(
    () => router.registerPeer(makePeer('p3', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 3_000 })),
    (err: unknown) => err instanceof SwarmRouterError && err.code === 'CapacityExceeded',
  );

  // Failed hop on p1 at nowMs=10_000 MUST NOT refresh lastSeenMs (stays 1_000)
  router.recordHopOutcome('p1', { ok: false, hopMs: 500, nowMs: 10_000 });
  assert.equal(router.getPeer('p1')?.lastSeenMs, 1_000);

  // Successful hop on p2 at nowMs=10_000 DOES refresh lastSeenMs
  router.recordHopOutcome('p2', { ok: true, hopMs: 20, nowMs: 10_000 });
  assert.equal(router.getPeer('p2')?.lastSeenMs, 10_000);

  // Pruning with maxAgeMs=5_000 at nowMs=10_000 removes dead p1, keeps live p2
  const pruned = router.pruneStalePeers(10_000, 5_000);
  assert.equal(pruned, 1);
  assert.equal(router.getPeer('p1'), undefined);
  assert.ok(router.getPeer('p2') !== undefined);

  // Freed slot allows registering p3; unregisterPeer removes it
  router.registerPeer(makePeer('p3', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 10_000 }));
  assert.equal(router.unregisterPeer('p3'), true);
  assert.equal(router.unregisterPeer('p3'), false);
});

test('P2: registerPeer preserves measured EWMA/strikes/failures/draining and auto-chokes after maxConsecutiveFailures', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter({ maxConsecutiveFailures: 3 });

  router.registerPeer(makePeer('s0-slow', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 5_000 }));
  router.registerPeer(makePeer('s0-steady', 0, 'cuda', 'eu-london', 15, 90, { lastSeenMs: 5_000 }));
  router.registerPeer(makePeer('s1', 1, 'mlx_tf', 'us-ny', 40, 80, { lastSeenMs: 5_000 }));
  router.registerPeer(makePeer('s2', 2, 'vulkan_tf', 'ap-tokyo', 80, 70, { lastSeenMs: 5_000 }));

  // Measure slowness + 2 consecutive failures on s0-slow; steady successes on s0-steady
  router.recordHopOutcome('s0-slow', { ok: false, hopMs: 400, rttMs: 200, tokensPerSec: 10, nowMs: 6_000 });
  router.recordHopOutcome('s0-slow', { ok: false, hopMs: 400, rttMs: 200, tokensPerSec: 10, nowMs: 6_500 });
  router.recordHopOutcome('s0-steady', { ok: true, hopMs: 12, rttMs: 12, tokensPerSec: 120, nowMs: 6_500 });

  const slowBefore = router.getPeerScore('s0-slow')!;
  assert.equal(slowBefore.consecutiveFailures, 2);
  assert.equal(slowBefore.choked, false);

  // s0-slow tries to game ranking by re-registering with bogus rttMs=1, tokensPerSec=9999
  router.registerPeer(makePeer('s0-slow', 0, 'cuda', 'eu-london', 1, 9_999, { lastSeenMs: 7_000 }));
  const slowAfter = router.getPeerScore('s0-slow')!;
  assert.equal(slowAfter.ewmaRttMs, slowBefore.ewmaRttMs);
  assert.equal(slowAfter.ewmaHopMs, slowBefore.ewmaHopMs);
  assert.equal(slowAfter.tokensPerSec, slowBefore.tokensPerSec);
  assert.equal(slowAfter.consecutiveFailures, 2);
  assert.equal(router.selectRoute(manifest, { probeRate: 0 }).hops[0]!.peer.peerId, 's0-steady');

  // 3rd consecutive failure auto-chokes s0-slow!
  router.recordHopOutcome('s0-slow', { ok: false, hopMs: 400, nowMs: 7_500 });
  assert.equal(router.getPeerScore('s0-slow')?.choked, true);
  assert.equal(router.getPeerScore('s0-slow')?.chokeReason, 'max_consecutive_failures');

  // Stale re-registration cannot clear draining state
  router.recordHopOutcome('s1', { ok: false, hopMs: 20, draining: true, nowMs: 8_000 });
  assert.equal(router.getPeer('s1')?.stageState, 'draining');
  router.registerPeer(makePeer('s1', 1, 'mlx_tf', 'us-ny', 40, 80, { stageState: 'active', lastSeenMs: 7_900 }));
  assert.equal(router.getPeer('s1')?.stageState, 'draining');
});

test('P2: router breaks exact score ties by freshest lastSeenMs', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter();
  router.registerPeer(makePeer('s0-older', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 1_000 }));
  router.registerPeer(makePeer('s0-fresher', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 9_000 }));
  router.registerPeer(makePeer('s1', 1, 'mlx_tf', 'us-ny', 40, 80, { lastSeenMs: 9_000 }));
  router.registerPeer(makePeer('s2', 2, 'vulkan_tf', 'ap-tokyo', 80, 70, { lastSeenMs: 9_000 }));

  const route = router.selectRoute(manifest, { probeRate: 0 });
  assert.equal(route.hops[0]!.peer.peerId, 's0-fresher');
});

test('Opus 1 P2-1: router preserves permanent choke & strikes across unregisterPeer, pruneStalePeers, ad expiry, and pubkey reuse', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter({ maxConsecutiveFailures: 2, maxPenaltyEntries: 16 });
  const cheaterKey = generateWitnessKeyPair();
  const forgerKey = generateWitnessKeyPair();
  const witnessKey = generateWitnessKeyPair();
  const witnessPem = witnessKey.publicKey.export({ format: 'pem', type: 'spki' }) as string;

  const cheaterPeer = makePeer('s1-cheater', 1, 'mlx_tf', 'us-ny', 10, 300, {
    signingPubkeyHex: cheaterKey.publicKeyHex,
    lastSeenMs: 1_000,
  });
  const forgerPeer = makePeer('s2-forger', 2, 'vulkan_tf', 'ap-tokyo', 10, 300, {
    signingPubkeyHex: forgerKey.publicKeyHex,
    witnessPublicKeyPem: witnessPem,
    lastSeenMs: 1_000,
  });
  const honest0 = makePeer('s0-ok', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: 50_000 });
  const honest1 = makePeer('s1-ok', 1, 'mlx_tf', 'us-ny', 30, 80, { lastSeenMs: 50_000 });
  const honest2 = makePeer('s2-ok', 2, 'vulkan_tf', 'ap-tokyo', 50, 70, { lastSeenMs: 50_000 });

  for (const p of [honest0, cheaterPeer, honest1, forgerPeer, honest2]) router.registerPeer(p);
  router.recordShadowViolation('s1-cheater', 'shadow_emitted_token_mismatch');
  router.recordHopOutcome('s2-forger', { ok: false, hopMs: 15, witnessValid: false, nowMs: 1_100 });

  // 1) unregisterPeer + re-register same peerId preserves choke & strikes
  assert.equal(router.unregisterPeer('s1-cheater'), true);
  assert.equal(router.getPeer('s1-cheater'), undefined);
  router.registerPeer({ ...cheaterPeer, lastSeenMs: 60_000 });
  assert.equal(router.getPeerScore('s1-cheater')?.choked, true);
  assert.equal(router.getPeerScore('s1-cheater')?.shadowStrikes, 1);
  assert.equal(router.getPeerScore('s1-cheater')?.chokeReason, 'shadow_emitted_token_mismatch');

  // 2) Sybil re-register with NEW peerId but SAME signingPubkeyHex inherits choke!
  router.registerPeer(makePeer('s1-sybil', 1, 'mlx_tf', 'us-ny', 5, 500, {
    signingPubkeyHex: cheaterKey.publicKeyHex,
    lastSeenMs: 60_000,
  }));
  assert.equal(router.getPeerScore('s1-sybil')?.choked, true);
  assert.equal(router.getPeerScore('s1-sybil')?.shadowStrikes, 1);

  // 3) pruneStalePeers + re-register preserves witness strike & choke for same peerId and same signingPubkeyHex
  const pruned = router.pruneStalePeers(50_000, 10_000);
  assert.equal(pruned, 1);
  assert.equal(router.getPeer('s2-forger'), undefined);
  router.registerPeer({ ...forgerPeer, lastSeenMs: 60_000 });
  assert.equal(router.getPeerScore('s2-forger')?.choked, true);
  assert.equal(router.getPeerScore('s2-forger')?.witnessStrikes, 1);
  assert.equal(router.getPeerScore('s2-forger')?.chokeReason, 'invalid_witness_receipt');

  // Re-registering under new peerId with SAME signingPubkeyHex stays choked, while an unrelated peer sharing only unverified witnessPublicKeyPem is NOT poisoned!
  router.registerPeer(makePeer('s2-sybil-key', 2, 'vulkan_tf', 'ap-tokyo', 5, 500, {
    signingPubkeyHex: forgerKey.publicKeyHex,
    lastSeenMs: 60_000,
  }));
  assert.equal(router.getPeerScore('s2-sybil-key')?.choked, true);
  assert.equal(router.getPeerScore('s2-sybil-key')?.witnessStrikes, 1);

  router.registerPeer(makePeer('s2-unrelated-wit', 2, 'vulkan_tf', 'ap-tokyo', 5, 500, {
    witnessPublicKeyPem: witnessPem,
    lastSeenMs: 60_000,
  }));
  assert.equal(router.getPeerScore('s2-unrelated-wit')?.choked, false);
  assert.equal(router.getPeerScore('s2-unrelated-wit')?.witnessStrikes, 0);
  router.unregisterPeer('s2-unrelated-wit');

  // 4) Full peer-directory ad expiry -> syncToRouter(unregister) -> fresh ad -> syncToRouter(register) NEVER wipes choke!
  let now = 100_000;
  const dirKey = generateWitnessKeyPair();
  const dirPrivPem = dirKey.privateKey.export({ format: 'pem', type: 'pkcs8' }) as string;
  const dirPubPem = dirKey.publicKey.export({ format: 'pem', type: 'spki' }) as string;
  const dir = new SwarmPeerDirectory({ allowedPublicKeys: [dirPubPem], nowMs: () => now });
  const adPeer = makePeer('s1-dir-bad', 1, 'mlx_tf', 'us-ny', 5, 900, {
    signingPubkeyHex: dirKey.publicKeyHex,
    lastSeenMs: now,
  });
  dir.upsert(signPeerAdvertisement(adPeer, dirPrivPem, { issuedAtMs: now, ttlMs: 10_000 }), now);
  dir.syncToRouter(router, now);
  router.recordShadowViolation('s1-dir-bad', 'byzantine_divergence');
  assert.equal(router.getPeerScore('s1-dir-bad')?.choked, true);

  // Expire ad & sync -> unregistered from router
  now += 20_000;
  assert.deepEqual(dir.syncToRouter(router, now), { registered: 0, removed: 1 });
  assert.equal(router.getPeer('s1-dir-bad'), undefined);

  // Publish fresh ad & sync -> re-registered in router, MUST remain permanently choked!
  const freshAd = signPeerAdvertisement({ ...adPeer, lastSeenMs: now }, dirPrivPem, { issuedAtMs: now, ttlMs: 30_000 });
  dir.upsert(freshAd, now);
  dir.syncToRouter(router, now);
  assert.equal(router.getPeerScore('s1-dir-bad')?.choked, true);
  assert.equal(router.getPeerScore('s1-dir-bad')?.shadowStrikes, 1);
  assert.equal(router.getPeerScore('s1-dir-bad')?.chokeReason, 'byzantine_divergence');

  // Route selection never picks any choked peer!
  for (let i = 0; i < 10; i++) {
    const route = router.selectRoute(manifest, { probeRate: 1.0, rng: mulberry32(i + 7) });
    assert.deepEqual(route.hops.map((h) => h.peer.peerId), ['s0-ok', 's1-ok', 's2-ok']);
  }

  // 5) Invalid maxPenaltyEntries rejected
  assert.throws(
    () => new SwarmRouter({ maxPenaltyEntries: 0 }),
    (err: unknown) => err instanceof SwarmRouterError && err.code === 'InvalidPeer',
  );
});

test('Opus Confirm 1 P2-A: Peer A advertising Peer B witnessPublicKeyPem and failing verification cannot choke Peer B', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter();
  const now = 200_000;

  const keyA = generateWitnessKeyPair();
  const privAPem = keyA.privateKey.export({ format: 'pem', type: 'pkcs8' }) as string;
  const pubAPem = keyA.publicKey.export({ format: 'pem', type: 'spki' }) as string;

  const keyB = generateWitnessKeyPair();
  const privBPem = keyB.privateKey.export({ format: 'pem', type: 'pkcs8' }) as string;
  const pubBPem = keyB.publicKey.export({ format: 'pem', type: 'spki' }) as string;

  const dir = new SwarmPeerDirectory({
    allowedPublicKeys: [pubAPem, pubBPem],
    nowMs: () => now,
  });

  // Malicious allowlisted Peer A advertises Peer B's witnessPublicKeyPem while signing ad with its own key A
  const peerA = makePeer('peer-a-attacker', 1, 'mlx_tf', 'us-ny', 10, 200, {
    signingPubkeyHex: keyA.publicKeyHex,
    witnessPublicKeyPem: pubBPem,
    lastSeenMs: now,
  });
  dir.upsert(signPeerAdvertisement(peerA, privAPem, { issuedAtMs: now, ttlMs: 60_000 }), now);
  dir.syncToRouter(router, now);

  // Peer A intentionally fails witness signature verification & shadow verification
  router.recordHopOutcome('peer-a-attacker', { ok: false, hopMs: 12, witnessValid: false, nowMs: now + 10 });
  router.recordShadowViolation('peer-a-attacker', 'shadow_verification_failed');
  assert.equal(router.getPeerScore('peer-a-attacker')?.choked, true);
  assert.equal(router.getPeerScore('peer-a-attacker')?.witnessStrikes, 1);
  assert.equal(router.getPeerScore('peer-a-attacker')?.shadowStrikes, 1);

  // Victim Peer B registers honestly via syncToRouter AND direct registerPeer — MUST NOT be poisoned!
  const peerB = makePeer('peer-b-victim', 1, 'mlx_tf', 'us-ny', 20, 150, {
    signingPubkeyHex: keyB.publicKeyHex,
    witnessPublicKeyPem: pubBPem,
    lastSeenMs: now + 20,
  });
  dir.upsert(signPeerAdvertisement(peerB, privBPem, { issuedAtMs: now + 20, ttlMs: 60_000 }), now + 20);
  dir.syncToRouter(router, now + 20);
  assert.equal(router.getPeerScore('peer-b-victim')?.choked, false);
  assert.equal(router.getPeerScore('peer-b-victim')?.witnessStrikes, 0);
  assert.equal(router.getPeerScore('peer-b-victim')?.shadowStrikes, 0);

  // Unregistering and directly re-registering Peer B still keeps Peer B unchoked
  router.unregisterPeer('peer-b-victim');
  router.registerPeer(peerB);
  assert.equal(router.getPeerScore('peer-b-victim')?.choked, false);

  // Route selection picks honest Peer B, never attacker Peer A
  router.registerPeer(makePeer('s0-ok', 0, 'cuda', 'eu-london', 10, 100, { lastSeenMs: now + 20 }));
  router.registerPeer(makePeer('s2-ok', 2, 'vulkan_tf', 'ap-tokyo', 40, 100, { lastSeenMs: now + 20 }));
  const route = router.selectRoute(manifest, { probeRate: 0 });
  assert.equal(route.hops[1]!.peer.peerId, 'peer-b-victim');

  // Meanwhile Peer A re-registering with a new peerId under its own signingPubkeyHex STILL stays choked
  router.registerPeer(makePeer('peer-a-sybil', 1, 'mlx_tf', 'us-ny', 5, 500, {
    signingPubkeyHex: keyA.publicKeyHex,
    lastSeenMs: now + 30,
  }));
  assert.equal(router.getPeerScore('peer-a-sybil')?.choked, true);
  assert.equal(router.getPeerScore('peer-a-sybil')?.witnessStrikes, 1);
});

test('Opus Confirm 1 P2-B (Part 2): transient max_consecutive_failures does not persist across re-registration while Byzantine strikes do', () => {
  const manifest = makeManifest();
  const router = new SwarmRouter({ maxConsecutiveFailures: 2 });
  const flakyKey = generateWitnessKeyPair();
  const byzKey = generateWitnessKeyPair();
  const witKey = generateWitnessKeyPair();

  const flaky = makePeer('p-flaky', 0, 'cuda', 'eu-london', 10, 100, {
    signingPubkeyHex: flakyKey.publicKeyHex,
    lastSeenMs: 1_000,
  });
  const byzShadow = makePeer('p-byz-shadow', 1, 'mlx_tf', 'us-ny', 20, 100, {
    signingPubkeyHex: byzKey.publicKeyHex,
    lastSeenMs: 1_000,
  });
  const byzWit = makePeer('p-byz-wit', 2, 'vulkan_tf', 'ap-tokyo', 30, 100, {
    signingPubkeyHex: witKey.publicKeyHex,
    lastSeenMs: 1_000,
  });
  const s1Ok = makePeer('p-s1-ok', 1, 'mlx_tf', 'us-ny', 25, 100, { lastSeenMs: 50_000 });
  const s2Ok = makePeer('p-s2-ok', 2, 'vulkan_tf', 'ap-tokyo', 35, 100, { lastSeenMs: 50_000 });
  for (const p of [flaky, byzShadow, byzWit, s1Ok, s2Ok]) router.registerPeer(p);

  // Trigger transient max_consecutive_failures on p-flaky (no Byzantine strikes)
  router.recordHopOutcome('p-flaky', { ok: false, hopMs: 500, nowMs: 1_100 });
  router.recordHopOutcome('p-flaky', { ok: false, hopMs: 500, nowMs: 1_200 });
  assert.equal(router.getPeerScore('p-flaky')?.choked, true);
  assert.equal(router.getPeerScore('p-flaky')?.chokeReason, 'max_consecutive_failures');
  assert.equal(router.getPeerScore('p-flaky')?.consecutiveFailures, 2);

  // Trigger Byzantine strikes on p-byz-shadow and p-byz-wit
  router.recordShadowViolation('p-byz-shadow', 'shadow_verification_failed');
  router.recordHopOutcome('p-byz-wit', { ok: false, hopMs: 20, witnessValid: false, nowMs: 1_200 });

  // 1) unregisterPeer + registerPeer clears transient max_consecutive_failures
  assert.equal(router.unregisterPeer('p-flaky'), true);
  router.registerPeer({ ...flaky, lastSeenMs: 2_000 });
  assert.equal(router.getPeerScore('p-flaky')?.choked, false);
  assert.equal(router.getPeerScore('p-flaky')?.chokeReason, undefined);
  assert.equal(router.getPeerScore('p-flaky')?.consecutiveFailures, 0);
  assert.equal(router.selectRoute(manifest, { probeRate: 0 }).hops[0]!.peer.peerId, 'p-flaky');

  // 2) pruneStalePeers + registerPeer clears transient max_consecutive_failures, while Byzantine strikes persist!
  router.recordHopOutcome('p-flaky', { ok: false, hopMs: 500, nowMs: 2_100 });
  router.recordHopOutcome('p-flaky', { ok: false, hopMs: 500, nowMs: 2_200 });
  assert.equal(router.getPeerScore('p-flaky')?.choked, true);

  const pruned = router.pruneStalePeers(50_000, 10_000);
  assert.equal(pruned, 3);

  router.registerPeer({ ...flaky, lastSeenMs: 51_000 });
  router.registerPeer({ ...byzShadow, lastSeenMs: 51_000 });
  router.registerPeer({ ...byzWit, lastSeenMs: 51_000 });

  // Honest peer recovered after prune + re-register
  assert.equal(router.getPeerScore('p-flaky')?.choked, false);
  assert.equal(router.getPeerScore('p-flaky')?.consecutiveFailures, 0);
  assert.equal(router.selectRoute(manifest, { probeRate: 0 }).hops[0]!.peer.peerId, 'p-flaky');

  // Byzantine peers stay permanently choked!
  assert.equal(router.getPeerScore('p-byz-shadow')?.choked, true);
  assert.equal(router.getPeerScore('p-byz-shadow')?.shadowStrikes, 1);
  assert.equal(router.getPeerScore('p-byz-wit')?.choked, true);
  assert.equal(router.getPeerScore('p-byz-wit')?.witnessStrikes, 1);
});
