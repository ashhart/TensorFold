import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import { generateWitnessKeyPair, type WitnessKeyPair } from '@tensorfold/core';
import {
  MAX_PEER_AD_TTL_MS,
  PeerDirectoryError,
  SwarmPeerDirectory,
  SwarmRouter,
  derivePeerIdFromPublicKey,
  signPeerAdvertisement,
  verifyPeerAdvertisement,
  type SwarmPeerDescriptor,
} from '../src/index.js';

function makeSignedFixture(peerId: string, stageIndex = 0, overrides: Partial<SwarmPeerDescriptor> = {}): {
  keyPair: WitnessKeyPair;
  privateKeyPem: string;
  publicKeyPem: string;
  peer: SwarmPeerDescriptor;
} {
  const keyPair = generateWitnessKeyPair();
  const privateKeyPem = keyPair.privateKey.export({ format: 'pem', type: 'pkcs8' }) as string;
  const publicKeyPem = keyPair.publicKey.export({ format: 'pem', type: 'spki' }) as string;
  const peer: SwarmPeerDescriptor = {
    peerId,
    endpoint: `https://${peerId}.mesh.example:8443`,
    backend: 'mlx_tf',
    region: 'us-west-1',
    stageIndex,
    stageState: 'active',
    freeMemMib: 65_536,
    ecoMode: false,
    rttMs: 12,
    witnessVerified: true,
    signingPubkeyHex: keyPair.publicKeyHex,
    tokensPerSec: 95,
    lastSeenMs: 1_000_000,
    ...overrides,
  };
  return { keyPair, privateKeyPem, publicKeyPem, peer };
}

test('signPeerAdvertisement and verifyPeerAdvertisement round-trip P-256 ECDSA and strip extraneous PII', () => {
  const { privateKeyPem, publicKeyPem, peer, keyPair } = makeSignedFixture('dir-peer-0');
  const dirtyPeer = { ...peer, email: 'secret@example.com', ip: '198.51.100.7' } as unknown as SwarmPeerDescriptor;

  const ad = signPeerAdvertisement(dirtyPeer, privateKeyPem, { issuedAtMs: 1_000_000, ttlMs: 60_000 });
  assert.equal(ad.version, 1);
  assert.equal('email' in (ad.peer as unknown as Record<string, unknown>), false);
  assert.equal('ip' in (ad.peer as unknown as Record<string, unknown>), false);

  const ok = verifyPeerAdvertisement(ad, { nowMs: 1_030_000, allowedPublicKeys: [publicKeyPem] });
  assert.equal(ok.ok, true);
  if (ok.ok) {
    assert.equal(ok.peer.peerId, 'dir-peer-0');
    assert.equal(ok.publicKeyHex, keyPair.publicKeyHex);
  }

  // Also supports pinning by 130-char uncompressed hex key
  const okHex = verifyPeerAdvertisement(ad, { nowMs: 1_030_000, allowedPublicKeys: new Set([keyPair.publicKeyHex]) });
  assert.equal(okHex.ok, true);
});

test('verifyPeerAdvertisement rejects expired, future-skewed, tampered, wrong-key, and untrusted ads', () => {
  const { privateKeyPem, peer } = makeSignedFixture('dir-peer-1');
  const other = makeSignedFixture('dir-peer-other');
  const ad = signPeerAdvertisement(peer, privateKeyPem, { issuedAtMs: 1_000_000, ttlMs: 30_000 });

  // Expired
  const expired = verifyPeerAdvertisement(ad, { nowMs: 1_030_000 });
  assert.equal(expired.ok, false);
  if (!expired.ok) assert.equal(expired.code, 'ExpiredAdvertisement');

  // Future-skewed beyond maxClockSkewMs
  const future = verifyPeerAdvertisement(ad, { nowMs: 900_000, maxClockSkewMs: 30_000 });
  assert.equal(future.ok, false);
  if (!future.ok) assert.equal(future.code, 'FutureSkew');

  // Tampered endpoint / metrics
  const tampered = verifyPeerAdvertisement({ ...ad, peer: { ...ad.peer, endpoint: 'https://evil.example:8443' } }, { nowMs: 1_010_000 });
  assert.equal(tampered.ok, false);
  if (!tampered.ok) assert.equal(tampered.code, 'SignatureInvalid');

  // Tampered expiresAtMs
  const tamperedExp = verifyPeerAdvertisement({ ...ad, expiresAtMs: ad.expiresAtMs + 10_000 }, { nowMs: 1_010_000 });
  assert.equal(tamperedExp.ok, false);
  if (!tamperedExp.ok) assert.equal(tamperedExp.code, 'SignatureInvalid');

  // Untrusted key outside allowedPublicKeys
  const untrusted = verifyPeerAdvertisement(ad, { nowMs: 1_010_000, allowedPublicKeys: [other.publicKeyPem] });
  assert.equal(untrusted.ok, false);
  if (!untrusted.ok) assert.equal(untrusted.code, 'UntrustedKey');

  // Mismatched signing key during signPeerAdvertisement throws InvalidKey
  assert.throws(
    () => signPeerAdvertisement(peer, other.privateKeyPem, { issuedAtMs: 1_000_000 }),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidKey',
  );
});

test('SwarmPeerDirectory enforces maxPeers, TTL expiry, anti-hijack/anti-rollback, and syncToRouter lifecycle', () => {
  let now = 2_000_000;
  const router = new SwarmRouter();

  const f1 = makeSignedFixture('p-alpha', 0);
  const f2 = makeSignedFixture('p-beta', 1);
  const f3 = makeSignedFixture('p-gamma', 2);
  const hijacker = makeSignedFixture('p-alpha', 0);
  const dir = new SwarmPeerDirectory({
    maxPeers: 2,
    allowedPublicKeys: [f1.publicKeyPem, f2.publicKeyPem, f3.publicKeyPem, hijacker.publicKeyPem],
    nowMs: () => now,
  });

  const ad1 = signPeerAdvertisement(f1.peer, f1.privateKeyPem, { issuedAtMs: now, ttlMs: 10_000 });
  const ad2 = signPeerAdvertisement(f2.peer, f2.privateKeyPem, { issuedAtMs: now, ttlMs: 30_000 });
  dir.upsert(ad1);
  dir.upsert(ad2);
  assert.equal(dir.size, 2);

  // Hijacking active peerId with different key fails closed
  const hijackAd = signPeerAdvertisement(hijacker.peer, hijacker.privateKeyPem, { issuedAtMs: now + 100, ttlMs: 10_000 });
  assert.throws(
    () => dir.upsert(hijackAd),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidKey',
  );

  // Rolling back to older issuedAtMs fails closed
  const staleAd = signPeerAdvertisement(f1.peer, f1.privateKeyPem, { issuedAtMs: now - 5_000, ttlMs: 20_000 });
  assert.throws(
    () => dir.upsert(staleAd),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'ExpiredAdvertisement',
  );

  // Exceeding maxPeers=2 fails closed while both peers are unexpired
  const ad3 = signPeerAdvertisement(f3.peer, f3.privateKeyPem, { issuedAtMs: now, ttlMs: 30_000 });
  assert.throws(
    () => dir.upsert(ad3),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'CapacityExceeded',
  );

  // Sync to router registers both active peers
  const sync1 = dir.syncToRouter(router);
  assert.deepEqual(sync1, { registered: 2, removed: 0 });
  assert.ok(router.getPeer('p-alpha') !== undefined);
  assert.ok(router.getPeer('p-beta') !== undefined);

  // Advance clock past p-alpha TTL (10s) -> syncToRouter prunes p-alpha and unregisters it from router!
  now += 15_000;
  const sync2 = dir.syncToRouter(router);
  assert.deepEqual(sync2, { registered: 1, removed: 1 });
  assert.equal(router.getPeer('p-alpha'), undefined);
  assert.ok(router.getPeer('p-beta') !== undefined);

  // Capacity freed -> p-gamma can now be inserted and removed
  const ad3Fresh = signPeerAdvertisement(f3.peer, f3.privateKeyPem, { issuedAtMs: now, ttlMs: 30_000 });
  dir.upsert(ad3Fresh);
  assert.equal(dir.listActive().length, 2);
  assert.equal(dir.remove('p-gamma'), true);
  assert.equal(dir.remove('p-gamma'), false);
});

test('Audit 1 P1-4: peer-directory rejects eternal TTL, NaN/negative timestamps, invalid maxTtlMs, and same-ms replay/rollback', () => {
  const now = 5_000_000;
  const f = makeSignedFixture('p-ttl', 0);

  // 1) Eternal / excessive TTL (> MAX_PEER_AD_TTL_MS = 24h) rejected
  const eternalAd = signPeerAdvertisement(f.peer, f.privateKeyPem, { issuedAtMs: now, ttlMs: MAX_PEER_AD_TTL_MS + 1 });
  const verifyEternal = verifyPeerAdvertisement(eternalAd, { nowMs: now });
  assert.equal(verifyEternal.ok, false);
  if (!verifyEternal.ok) assert.equal(verifyEternal.code, 'InvalidAdvertisement');

  const maxIntAd = signPeerAdvertisement(f.peer, f.privateKeyPem, { issuedAtMs: now, expiresAtMs: Number.MAX_SAFE_INTEGER });
  assert.equal(verifyPeerAdvertisement(maxIntAd, { nowMs: now }).ok, false);

  const dir = new SwarmPeerDirectory({ allowUntrustedAdvertisers: true, nowMs: () => now });
  assert.throws(
    () => dir.upsert(eternalAd),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidAdvertisement',
  );

  // Configurable maxTtlMs enforced and strictly capped at <= 30 days
  const ad12h = signPeerAdvertisement(f.peer, f.privateKeyPem, { issuedAtMs: now, ttlMs: 12 * 60 * 60 * 1000 });
  assert.equal(verifyPeerAdvertisement(ad12h, { nowMs: now, maxTtlMs: 60_000 }).ok, false);
  assert.equal(verifyPeerAdvertisement(ad12h, { nowMs: now, maxTtlMs: 24 * 60 * 60 * 1000 }).ok, true);
  for (const badTtl of [NaN, 0, -1, Infinity, 31 * 24 * 60 * 60 * 1000]) {
    assert.equal(verifyPeerAdvertisement(ad12h, { nowMs: now, maxTtlMs: badTtl }).ok, false);
    assert.throws(
      () => new SwarmPeerDirectory({ allowUntrustedAdvertisers: true, maxTtlMs: badTtl }),
      (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidAdvertisement',
    );
  }

  // 2) NaN / negative / Infinity nowMs or maxClockSkewMs cannot bypass expiry!
  const expiredAd = signPeerAdvertisement(f.peer, f.privateKeyPem, { issuedAtMs: now - 10_000, ttlMs: 5_000 });
  for (const badNow of [NaN, -1, Infinity, -Infinity]) {
    const r = verifyPeerAdvertisement(expiredAd, { nowMs: badNow });
    assert.equal(r.ok, false);
    if (!r.ok) assert.equal(r.code, 'InvalidAdvertisement');
    assert.throws(() => dir.upsert(expiredAd, badNow), (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidAdvertisement');
    assert.throws(() => dir.prune(badNow), (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidAdvertisement');
    assert.throws(() => dir.listActive(badNow), (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidAdvertisement');
  }
  const freshAd = signPeerAdvertisement(f.peer, f.privateKeyPem, { issuedAtMs: now, ttlMs: 60_000 });
  for (const badSkew of [NaN, -1, Infinity]) {
    const r = verifyPeerAdvertisement(freshAd, { nowMs: now, maxClockSkewMs: badSkew });
    assert.equal(r.ok, false);
    if (!r.ok) assert.equal(r.code, 'InvalidAdvertisement');
  }

  // 3) Same-ms rollback/conflict rejected while exact idempotent re-delivery succeeds
  const drainingAd = signPeerAdvertisement(
    { ...f.peer, stageState: 'draining' },
    f.privateKeyPem,
    { issuedAtMs: now, ttlMs: 60_000 },
  );
  dir.upsert(drainingAd, now);
  // Exact same ad (same issuedAtMs & same signatureB64) is idempotent
  dir.upsert(drainingAd, now);
  // Conflicting ad at same issuedAtMs (e.g. rolling back stageState: 'active' with different signatureB64) fails closed!
  const rollbackSameMs = signPeerAdvertisement(
    { ...f.peer, stageState: 'active' },
    f.privateKeyPem,
    { issuedAtMs: now, ttlMs: 60_000 },
  );
  assert.notEqual(rollbackSameMs.signatureB64, drainingAd.signatureB64);
  assert.throws(
    () => dir.upsert(rollbackSameMs, now),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'ExpiredAdvertisement',
  );
  assert.equal(dir.listActive(now)[0]?.stageState, 'draining');
});

test('Opus 1 P2-2: SwarmPeerDirectory fails closed without allowedPublicKeys, strips untrusted self-vouching, derives key peerIds, and blocks post-expiry hijack', () => {
  const now = 3_000_000;

  // 1) Default fail-closed when allowedPublicKeys is omitted or empty without allowUntrustedAdvertisers: true
  assert.throws(
    () => new SwarmPeerDirectory(),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidConfig',
  );
  assert.throws(
    () => new SwarmPeerDirectory({ allowedPublicKeys: [] }),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidConfig',
  );
  assert.throws(
    () => new SwarmPeerDirectory({ allowedPublicKeys: ['   ', ''] }),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidConfig',
  );

  // 2) allowUntrustedAdvertisers: true forces witnessVerified: false and strips self-supplied pins
  const selfVoucher = makeSignedFixture('untrusted-self-vouch', 0, {
    witnessVerified: true,
    expectedWitnessDigestHex: 'a'.repeat(64),
  });
  const selfVouchPeer: SwarmPeerDescriptor = {
    ...selfVoucher.peer,
    witnessPublicKeyPem: selfVoucher.publicKeyPem,
  };
  const selfVouchAd = signPeerAdvertisement(selfVouchPeer, selfVoucher.privateKeyPem, { issuedAtMs: now, ttlMs: 30_000 });

  const openDir = new SwarmPeerDirectory({ allowUntrustedAdvertisers: true, nowMs: () => now });
  const upsertedUntrusted = openDir.upsert(selfVouchAd, now);
  assert.equal(upsertedUntrusted.witnessVerified, false);
  assert.equal(upsertedUntrusted.expectedWitnessDigestHex, undefined);
  assert.equal(upsertedUntrusted.witnessPublicKeyPem, undefined);

  const openRouter = new SwarmRouter();
  openDir.syncToRouter(openRouter, now);
  const syncedUntrusted = openRouter.getPeer('untrusted-self-vouch');
  assert.ok(syncedUntrusted !== undefined);
  assert.equal(syncedUntrusted?.witnessVerified, false);
  assert.equal(syncedUntrusted?.expectedWitnessDigestHex, undefined);
  assert.equal(syncedUntrusted?.witnessPublicKeyPem, undefined);

  // 3) Explicit allowedPublicKeys preserves trusted witnessVerified & pins, and rejects unlisted keys
  const trustedFix = makeSignedFixture('trusted-peer', 0, {
    witnessVerified: true,
    expectedWitnessDigestHex: 'b'.repeat(64),
  });
  const trustedPeer: SwarmPeerDescriptor = {
    ...trustedFix.peer,
    witnessPublicKeyPem: trustedFix.publicKeyPem,
  };
  const trustedAd = signPeerAdvertisement(trustedPeer, trustedFix.privateKeyPem, { issuedAtMs: now, ttlMs: 30_000 });

  const strictDir = new SwarmPeerDirectory({ allowedPublicKeys: [trustedFix.publicKeyPem], nowMs: () => now });
  const strictRouter = new SwarmRouter();
  const upsertedTrusted = strictDir.upsert(trustedAd, now);
  assert.equal(upsertedTrusted.witnessVerified, true);
  assert.equal(upsertedTrusted.expectedWitnessDigestHex, 'b'.repeat(64));
  assert.equal(upsertedTrusted.witnessPublicKeyPem, trustedFix.publicKeyPem);
  strictDir.syncToRouter(strictRouter, now);
  assert.equal(strictRouter.getPeer('trusted-peer')?.witnessVerified, true);
  assert.equal(strictRouter.getPeer('trusted-peer')?.expectedWitnessDigestHex, 'b'.repeat(64));
  assert.equal(strictRouter.getPeer('trusted-peer')?.witnessPublicKeyPem, trustedFix.publicKeyPem);
  assert.throws(
    () => strictDir.upsert(selfVouchAd, now),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'UntrustedKey',
  );

  // Hybrid mode: allowedPublicKeys + allowUntrustedAdvertisers preserves pins ONLY for allowed keys
  const hybridDir = new SwarmPeerDirectory({
    allowedPublicKeys: [trustedFix.keyPair.publicKeyHex],
    allowUntrustedAdvertisers: true,
    nowMs: () => now,
  });
  assert.equal(hybridDir.upsert(trustedAd, now).witnessVerified, true);
  assert.equal(hybridDir.upsert(selfVouchAd, now).witnessVerified, false);
  assert.equal(hybridDir.listActive(now).find((p) => p.peerId === 'untrusted-self-vouch')?.expectedWitnessDigestHex, undefined);

  // 4) derivePeerIdFromPublicKey & requireKeyDerivedPeerId
  const derivedId = derivePeerIdFromPublicKey(trustedFix.publicKeyPem);
  assert.match(derivedId, /^peer-[0-9a-f]{32}$/);
  assert.equal(derivePeerIdFromPublicKey(`\n${trustedFix.publicKeyPem}\n`), derivedId);
  assert.throws(
    () => derivePeerIdFromPublicKey('not-a-valid-pem'),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidKey',
  );

  const keyDerivedDir = new SwarmPeerDirectory({
    allowedPublicKeys: [trustedFix.publicKeyPem],
    requireKeyDerivedPeerId: true,
    nowMs: () => now,
  });
  assert.throws(
    () => keyDerivedDir.upsert(trustedAd, now),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidKey',
  );
  const derivedPeerAd = signPeerAdvertisement(
    { ...trustedPeer, peerId: derivedId },
    trustedFix.privateKeyPem,
    { issuedAtMs: now, ttlMs: 30_000 },
  );
  assert.equal(keyDerivedDir.upsert(derivedPeerAd, now).peerId, derivedId);

  // 5) Anti-hijack persists even AFTER a peerId's advertisement expires and is pruned!
  let clock = now;
  const hijackDir = new SwarmPeerDirectory({ allowUntrustedAdvertisers: true, nowMs: () => clock });
  const owner = makeSignedFixture('sticky-peer', 0);
  const attacker = makeSignedFixture('sticky-peer', 0);
  hijackDir.upsert(signPeerAdvertisement(owner.peer, owner.privateKeyPem, { issuedAtMs: clock, ttlMs: 5_000 }), clock);
  clock += 10_000;
  assert.equal(hijackDir.prune(clock), 1);
  // Attacker with different key STILL cannot hijack previously seen 'sticky-peer'!
  assert.throws(
    () => hijackDir.upsert(signPeerAdvertisement(attacker.peer, attacker.privateKeyPem, { issuedAtMs: clock, ttlMs: 10_000 }), clock),
    (err: unknown) => err instanceof PeerDirectoryError && err.code === 'InvalidKey',
  );
  // Legitimate original owner CAN renew after expiry!
  hijackDir.upsert(signPeerAdvertisement(owner.peer, owner.privateKeyPem, { issuedAtMs: clock, ttlMs: 10_000 }), clock);
  assert.equal(hijackDir.size, 1);
});
