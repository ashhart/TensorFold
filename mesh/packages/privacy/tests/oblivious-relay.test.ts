import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  X25519_LOW_ORDER_POINTS,
  deriveResponseSessionKey,
  generateE2eKeyPair,
  openRequest,
  openResponse,
  sealRequest,
  sealResponse,
} from '@tensorfold/core';
import { randomBytes } from 'node:crypto';
import {
  BoundedNonceCache,
  MAX_ENVELOPE_BYTES,
  NonceCacheError,
  OBLIVIOUS_HEADER_BYTES,
  OBLIVIOUS_RELAY_VERSION,
  ObliviousRelayError,
  createPinnedRelayLookup,
  createPinnedRelayRequestOptions,
  generateRelayKeyPair,
  openHop1Envelope,
  openHop2Envelope,
  openRelayReply,
  sealRelayReply,
  validateRelayTarget,
  wrapTwoHopEnvelope,
} from '../src/oblivious-relay.js';

const MOCK_PUBLIC_LOOKUP = async (host: string) => {
  if (host === 'hop2.mesh.example') return [{ address: '93.184.216.34', family: 4 as const }];
  if (host === 'worker.mesh.example') return [{ address: '1.1.1.1', family: 4 as const }];
  if (host === 'rebind.evil.example') return [{ address: '10.0.0.42', family: 4 as const }];
  throw new Error('NXDOMAIN');
};

describe('2-hop oblivious onion relay', () => {
  it('completes full Buyer -> Hop 1 -> Hop 2 -> E2EE v4 Worker -> encrypted reply round-trip', async () => {
    const hop1 = generateRelayKeyPair();
    const hop2 = generateRelayKeyPair();
    const engine = generateE2eKeyPair();
    const buyerE2e = generateE2eKeyPair();
    const witnessHex = 'a'.repeat(64);
    const promptBytes = Buffer.from('{"messages":[{"role":"user","content":"TOP_SECRET_PROMPT"}]}', 'utf8');
    const nowMs = 1_700_000_000_000;

    assert.equal(OBLIVIOUS_RELAY_VERSION, 2);
    assert.equal(OBLIVIOUS_HEADER_BYTES, 58);

    const reqSeal = sealRequest(
      buyerE2e.privateKey, buyerE2e.publicKey, engine.publicKey,
      '/v1/chat/completions', 'qwen3-32b', witnessHex, promptBytes,
    );

    const hop2Target = 'https://hop2.mesh.example:8443/relay';
    const workerTarget = 'https://worker.mesh.example:8443/v1/chat/completions';

    const wrapped = wrapTwoHopEnvelope({
      hop1Pub: hop1.publicKey,
      hop2Pub: hop2.publicKey,
      hop2Target,
      workerTarget,
      encryptedWorkerPayload: reqSeal.sealed,
      createdAtMs: nowMs,
    });

    assert.equal(Buffer.from(wrapped.envelope).includes(Buffer.from('worker.mesh.example')), false);
    assert.equal(Buffer.from(wrapped.envelope).includes(Buffer.from('TOP_SECRET_PROMPT')), false);

    const hop1Cache = new BoundedNonceCache({ ttlMs: 120_000, maxEntries: 100 });
    const hop1View = await openHop1Envelope(hop1.privateKey, wrapped.envelope, {
      lookupFn: MOCK_PUBLIC_LOOKUP,
      nonceCache: hop1Cache,
      nowMs: nowMs + 500,
    });
    assert.equal(hop1View.hop2Target, hop2Target);
    assert.equal(hop1View.createdAtMs, nowMs);
    assert.deepEqual(hop1View.resolvedAddresses, [{ address: '93.184.216.34', family: 4 }]);
    assert.equal(hop1View.agent, false);
    assert.equal(hop1View.requestOptions.agent, false);
    assert.equal(hop1View.requestOptions.lookup, hop1View.pinnedLookup);
    assert.deepEqual(createPinnedRelayRequestOptions(hop1View), { lookup: hop1View.pinnedLookup, agent: false });
    assert.deepEqual(
      createPinnedRelayRequestOptions({ pinnedLookup: hop1View.pinnedLookup }),
      { lookup: hop1View.pinnedLookup, agent: false },
    );
    assert.equal(Buffer.from(hop1View.innerEnvelope).includes(Buffer.from('worker.mesh.example')), false);
    assert.equal(Buffer.from(hop1View.innerEnvelope).includes(Buffer.from('TOP_SECRET_PROMPT')), false);
    assert.equal(hop1Cache.size, 1);

    await assert.rejects(
      () => openHop2Envelope(hop1.privateKey, hop1View.innerEnvelope, { lookupFn: MOCK_PUBLIC_LOOKUP, nowMs: nowMs + 500 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );

    const hop2Cache = new BoundedNonceCache({ ttlMs: 120_000, maxEntries: 100 });
    const hop2View = await openHop2Envelope(hop2.privateKey, hop1View.innerEnvelope, {
      lookupFn: MOCK_PUBLIC_LOOKUP,
      nonceCache: hop2Cache,
      nowMs: nowMs + 800,
    });
    assert.equal(hop2View.workerTarget, workerTarget);
    assert.equal(hop2View.createdAtMs, nowMs);
    assert.deepEqual(hop2View.resolvedAddresses, [{ address: '1.1.1.1', family: 4 }]);
    assert.equal(hop2View.agent, false);
    assert.equal(hop2View.requestOptions.agent, false);
    assert.equal(hop2View.requestOptions.lookup, hop2View.pinnedLookup);
    assert.deepEqual(createPinnedRelayRequestOptions(hop2View), { lookup: hop2View.pinnedLookup, agent: false });
    assert.throws(
      () => createPinnedRelayRequestOptions({ pinnedLookup: null as never }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'InvalidConfig',
    );
    assert.deepEqual(hop2View.payload, reqSeal.sealed);
    assert.equal(Buffer.from(hop2View.payload).includes(Buffer.from('TOP_SECRET_PROMPT')), false);
    assert.equal(hop2Cache.size, 1);

    const openedReq = openRequest(
      engine.privateKey, engine.publicKey, buyerE2e.publicKey,
      '/v1/chat/completions', 'qwen3-32b', witnessHex, hop2View.payload,
    );
    assert.equal(Buffer.from(openedReq.plaintext).toString('utf8'), promptBytes.toString('utf8'));

    const respSalt = new Uint8Array(randomBytes(16));
    const workerRespKey = deriveResponseSessionKey(openedReq.keys.respKey, respSalt);
    const buyerRespKey = deriveResponseSessionKey(reqSeal.keys.respKey, respSalt);

    const chunk0Plain = Buffer.from('data: {"delta":"Hello "}\n\n', 'utf8');
    const chunk1Plain = Buffer.from('data: {"delta":"world"}\n\n', 'utf8');
    const e2eChunk0 = sealResponse(workerRespKey, 200, 0, false, chunk0Plain);
    const e2eChunk1 = sealResponse(workerRespKey, 200, 1, true, chunk1Plain);

    const relayChunk0 = sealRelayReply(hop2View.replyKey, 0, e2eChunk0, false);
    const relayChunk1 = sealRelayReply(hop2View.replyKey, 1, e2eChunk1, true);

    assert.throws(
      () => openRelayReply(hop1.privateKey, 0, relayChunk0, false),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );

    const unsealedE2e0 = openRelayReply(wrapped.replyKey, 0, relayChunk0, false);
    const unsealedE2e1 = openRelayReply(wrapped.replyKey, 1, relayChunk1, true);
    assert.deepEqual(openResponse(buyerRespKey, 200, 0, false, unsealedE2e0), new Uint8Array(chunk0Plain));
    assert.deepEqual(openResponse(buyerRespKey, 200, 1, true, unsealedE2e1), new Uint8Array(chunk1Plain));

    wrapped.zeroize();
    hop2View.zeroize();
    reqSeal.keys.zeroize();
    openedReq.keys.zeroize();
    hop1.zeroize();
    hop2.zeroize();
    engine.zeroize();
    buyerE2e.zeroize();
    assert.deepEqual(wrapped.replyKey, new Uint8Array(32));
    assert.deepEqual(hop2View.replyKey, new Uint8Array(32));
  });

  it('rejects tampering, cross-hop substitution, replay, and reply seq/end manipulation fail-closed', async () => {
    const hop1 = generateRelayKeyPair();
    const hop2 = generateRelayKeyPair();
    const createdAtMs = 1_700_000_001_000;
    const wrapped = wrapTwoHopEnvelope({
      hop1Pub: hop1.publicKey,
      hop2Pub: hop2.publicKey,
      hop2Target: 'https://93.184.216.34:8443/hop2',
      workerTarget: 'https://1.1.1.1:8443/v1',
      encryptedWorkerPayload: Buffer.from('opaque-e2e-v4-bytes'),
      createdAtMs,
    });

    const hop1Cache = new BoundedNonceCache({ ttlMs: 120_000, maxEntries: 10 });

    const tampered = new Uint8Array(wrapped.envelope);
    tampered[tampered.length - 1]! ^= 0x01;
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, tampered, { nonceCache: hop1Cache, nowMs: createdAtMs }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );
    assert.equal(hop1Cache.size, 0, 'failed auth must not insert into replay cache');

    // Tampered createdAtMs in header MUST fail AEAD AAD check
    const tamperedTs = new Uint8Array(wrapped.envelope);
    new DataView(tamperedTs.buffer).setBigUint64(2, BigInt(createdAtMs + 1000), false);
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, tamperedTs, { nonceCache: hop1Cache, nowMs: createdAtMs + 1000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );
    assert.equal(hop1Cache.size, 0);

    // Cross-hop confusion: outer envelope sent to Hop 2
    await assert.rejects(
      () => openHop2Envelope(hop2.privateKey, wrapped.envelope, { nowMs: createdAtMs }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'WrongHopLayer',
    );

    const opened1 = await openHop1Envelope(hop1.privateKey, wrapped.envelope, { nonceCache: hop1Cache, nowMs: createdAtMs });
    assert.equal(hop1Cache.size, 1);
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nonceCache: hop1Cache, nowMs: createdAtMs + 1 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'ReplayDetected',
    );

    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, opened1.innerEnvelope, { nowMs: createdAtMs }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'WrongHopLayer',
    );

    const sealedReply = sealRelayReply(wrapped.replyKey, 7, Buffer.from('chunk'), false);
    assert.throws(
      () => openRelayReply(wrapped.replyKey, 8, sealedReply, false),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );
    assert.throws(
      () => openRelayReply(wrapped.replyKey, 7, sealedReply, true),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );
    const badReply = new Uint8Array(sealedReply);
    badReply[0]! ^= 0xff;
    assert.throws(
      () => openRelayReply(wrapped.replyKey, 7, badReply, false),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'AuthenticationFailed',
    );
  });

  it('enforces envelope expiry, future skew, TTL > age invariant, post-TTL replay impossibility, and rejects low-order keys', async () => {
    const hop1 = generateRelayKeyPair();
    const hop2 = generateRelayKeyPair();
    const t0 = 1_700_000_000_000;

    const wrapped = wrapTwoHopEnvelope({
      hop1Pub: hop1.publicKey,
      hop2Pub: hop2.publicKey,
      hop2Target: 'https://93.184.216.34:8443/hop2',
      workerTarget: 'https://1.1.1.1:8443/v1',
      encryptedWorkerPayload: Buffer.from('timed-payload'),
      createdAtMs: t0,
    });

    // Reject maxEnvelopeAgeMs >= ttlMs and maxEnvelopeAgeMs + maxFutureSkewMs >= ttlMs
    const shortCache = new BoundedNonceCache({ ttlMs: 60_000, maxEntries: 10 });
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nonceCache: shortCache, nowMs: t0, maxEnvelopeAgeMs: 60_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'InvalidConfig',
    );
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nonceCache: shortCache, nowMs: t0, maxEnvelopeAgeMs: 56_000, maxFutureSkewMs: 5_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'InvalidConfig',
    );
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nowMs: t0, maxEnvelopeAgeMs: 0 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'InvalidConfig',
    );
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nowMs: t0, maxEnvelopeAgeMs: Number.NaN }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'InvalidConfig',
    );

    // Reject expired and too-far-future envelopes
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nowMs: t0 + 10_001, maxEnvelopeAgeMs: 10_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'EnvelopeExpired',
    );
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { nowMs: t0 - 5_001, maxFutureSkewMs: 5_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'EnvelopeExpired',
    );

    // Post-TTL replay MUST remain impossible even after cache entry expires and is pruned
    const cache = new BoundedNonceCache({ ttlMs: 16_000, maxEntries: 10 });
    const openOpts = { nonceCache: cache, maxEnvelopeAgeMs: 10_000, maxFutureSkewMs: 5_000 };
    const opened = await openHop1Envelope(hop1.privateKey, wrapped.envelope, { ...openOpts, nowMs: t0 + 1_000 });
    assert.equal(cache.size, 1);

    // Within window -> ReplayDetected
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { ...openOpts, nowMs: t0 + 5_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'ReplayDetected',
    );

    // Past cache TTL (cache pruned empty!) -> EnvelopeExpired, never accepted!
    cache.prune(t0 + 25_000);
    assert.equal(cache.size, 0);
    await assert.rejects(
      () => openHop1Envelope(hop1.privateKey, wrapped.envelope, { ...openOpts, nowMs: t0 + 25_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'EnvelopeExpired',
    );

    // Same expiry enforcement at Hop 2
    await assert.rejects(
      () => openHop2Envelope(hop2.privateKey, opened.innerEnvelope, { nowMs: t0 + 10_001, maxEnvelopeAgeMs: 10_000 }),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'EnvelopeExpired',
    );

    // Rejects all Curve25519 low-order points
    for (const hex of X25519_LOW_ORDER_POINTS) {
      const lowOrder = new Uint8Array(Buffer.from(hex, 'hex'));
      assert.throws(
        () => wrapTwoHopEnvelope({
          hop1Pub: lowOrder,
          hop2Pub: hop2.publicKey,
          hop2Target: 'https://93.184.216.34:8443/hop2',
          workerTarget: 'https://1.1.1.1:8443/v1',
          encryptedWorkerPayload: Buffer.from('x'),
          createdAtMs: t0,
        }),
        (err: unknown) => err instanceof ObliviousRelayError && err.code === 'IdentityElement',
      );
    }
  });

  it('prevents concurrent duplicate Hop-1 and Hop-2 envelopes from both passing during async lookup', async () => {
    const hop1 = generateRelayKeyPair();
    const hop2 = generateRelayKeyPair();
    const t0 = 1_700_000_000_000;
    const wrapped = wrapTwoHopEnvelope({
      hop1Pub: hop1.publicKey,
      hop2Pub: hop2.publicKey,
      hop2Target: 'https://hop2.mesh.example:8443/relay',
      workerTarget: 'https://worker.mesh.example:8443/v1',
      encryptedWorkerPayload: Buffer.from('race-test'),
      createdAtMs: t0,
    });

    let hop1Lookups = 0;
    let releaseHop1!: () => void;
    const hop1Gate = new Promise<void>((r) => { releaseHop1 = r; });
    const slowHop1Lookup = async () => {
      hop1Lookups++;
      await hop1Gate;
      return [{ address: '93.184.216.34', family: 4 as const }];
    };

    const hop1Cache = new BoundedNonceCache({ ttlMs: 120_000, maxEntries: 10 });
    const p1 = openHop1Envelope(hop1.privateKey, wrapped.envelope, { lookupFn: slowHop1Lookup, nonceCache: hop1Cache, nowMs: t0 });
    const p2 = openHop1Envelope(hop1.privateKey, wrapped.envelope, { lookupFn: slowHop1Lookup, nonceCache: hop1Cache, nowMs: t0 });
    releaseHop1();
    const [r1, r2] = await Promise.allSettled([p1, p2]);
    assert.equal(r1.status, 'fulfilled');
    assert.equal(r2.status, 'rejected');
    assert.ok(r2.reason instanceof ObliviousRelayError && r2.reason.code === 'ReplayDetected');
    assert.equal(hop1Lookups, 1, 'duplicate concurrent Hop-1 envelope must fail synchronously before lookup');

    let hop2Lookups = 0;
    let releaseHop2!: () => void;
    const hop2Gate = new Promise<void>((r) => { releaseHop2 = r; });
    const slowHop2Lookup = async () => {
      hop2Lookups++;
      await hop2Gate;
      return [{ address: '1.1.1.1', family: 4 as const }];
    };
    const hop2Cache = new BoundedNonceCache({ ttlMs: 120_000, maxEntries: 10 });
    const q1 = openHop2Envelope(hop2.privateKey, r1.value.innerEnvelope, { lookupFn: slowHop2Lookup, nonceCache: hop2Cache, nowMs: t0 });
    const q2 = openHop2Envelope(hop2.privateKey, r1.value.innerEnvelope, { lookupFn: slowHop2Lookup, nonceCache: hop2Cache, nowMs: t0 });
    releaseHop2();
    const [s1, s2] = await Promise.allSettled([q1, q2]);
    assert.equal(s1.status, 'fulfilled');
    assert.equal(s2.status, 'rejected');
    assert.ok(s2.reason instanceof ObliviousRelayError && s2.reason.code === 'ReplayDetected');
    assert.equal(hop2Lookups, 1, 'duplicate concurrent Hop-2 envelope must fail synchronously before lookup');
    s1.value.zeroize();
  });

  it('rejects non-finite timestamps in BoundedNonceCache', () => {
    const cache = new BoundedNonceCache({ ttlMs: 10_000, maxEntries: 10 });
    for (const badNow of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      assert.throws(() => cache.has('k', badNow), (err: unknown) => err instanceof NonceCacheError && err.code === 'InvalidInput');
      assert.throws(() => cache.recordIfAbsent('k', badNow), (err: unknown) => err instanceof NonceCacheError && err.code === 'InvalidInput');
      assert.throws(() => cache.prune(badNow), (err: unknown) => err instanceof NonceCacheError && err.code === 'InvalidInput');
    }
    assert.throws(
      () => cache.recordIfAbsent('k', 1000, Number.NaN),
      (err: unknown) => err instanceof NonceCacheError && err.code === 'InvalidInput',
    );
    assert.equal(cache.size, 0);
  });

  it('blocks private/loopback/metadata/DNS-rebind targets by default and resolves localhost/127.0.0.1/[::1] when allowLocalTargets is true', async () => {
    const hop1 = generateRelayKeyPair();
    const hop2 = generateRelayKeyPair();
    const blockedTargets = [
      'http://127.0.0.1:8080/relay',
      'https://10.0.0.1/relay',
      'https://169.254.169.254/latest/meta-data',
      'https://localhost:8443/relay',
      'https://[::1]:8443/relay',
      'https://rebind.evil.example/relay',
    ];

    for (const target of blockedTargets) {
      const env = wrapTwoHopEnvelope({
        hop1Pub: hop1.publicKey,
        hop2Pub: hop2.publicKey,
        hop2Target: target,
        workerTarget: 'https://1.1.1.1:8443/v1',
        encryptedWorkerPayload: Buffer.from('payload'),
      });
      const cache = new BoundedNonceCache();
      await assert.rejects(
        () => openHop1Envelope(hop1.privateKey, env.envelope, { lookupFn: MOCK_PUBLIC_LOOKUP, nonceCache: cache }),
        (err: unknown) => err instanceof ObliviousRelayError && err.code === 'BlockedTarget',
        `expected Hop 1 to block target ${target}`,
      );
      assert.equal(cache.size, 0, 'blocked target must not mutate replay cache');
    }

    // allowLocalTargets: true MUST work for localhost, 127.0.0.1, and [::1] with working pinnedLookup & agent: false
    const localTargets = [
      { url: 'http://localhost:9001/hop2', host: 'localhost', expectedAddr: '127.0.0.1', expectedFamily: 4 },
      { url: 'http://127.0.0.1:9001/hop2', host: '127.0.0.1', expectedAddr: '127.0.0.1', expectedFamily: 4 },
      { url: 'http://[::1]:9001/hop2', host: '[::1]', expectedAddr: '::1', expectedFamily: 6 },
    ];
    for (const entry of localTargets) {
      const validated = await validateRelayTarget(entry.url, { allowLocalTargets: true });
      assert.equal(validated.agent, false);
      const reqOpts = createPinnedRelayRequestOptions(validated);
      assert.equal(reqOpts.agent, false);
      assert.equal(reqOpts.lookup, validated.pinnedLookup);
      assert.ok(validated.resolvedAddresses.length > 0);
      await new Promise<void>((resolve, reject) => {
        validated.pinnedLookup(entry.host, {}, (err, address, family) => {
          try {
            assert.equal(err, null);
            assert.equal(address, entry.expectedAddr);
            assert.equal(family, entry.expectedFamily);
            resolve();
          } catch (e) { reject(e); }
        });
      });
    }

    const localEnv = wrapTwoHopEnvelope({
      hop1Pub: hop1.publicKey,
      hop2Pub: hop2.publicKey,
      hop2Target: 'http://localhost:9001/hop2',
      workerTarget: 'http://[::1]:9002/v1',
      encryptedWorkerPayload: Buffer.from('local-test'),
    });
    const h1 = await openHop1Envelope(hop1.privateKey, localEnv.envelope, { allowLocalTargets: true });
    assert.equal(h1.hop2Target, 'http://localhost:9001/hop2');
    await assert.rejects(
      () => openHop2Envelope(hop2.privateKey, h1.innerEnvelope),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'BlockedTarget',
    );
    const h2 = await openHop2Envelope(hop2.privateKey, h1.innerEnvelope, { allowLocalTargets: true });
    assert.equal(h2.workerTarget, 'http://[::1]:9002/v1');
    h2.zeroize();

    assert.throws(
      () => sealRelayReply(localEnv.replyKey, 0, new Uint8Array(MAX_ENVELOPE_BYTES + 1)),
      (err: unknown) => err instanceof ObliviousRelayError && err.code === 'EnvelopeTooLarge',
    );
    const tinyCache = new BoundedNonceCache({ ttlMs: 1000, maxEntries: 1 });
    assert.equal(tinyCache.recordIfAbsent('k1', 100), true);
    assert.throws(() => tinyCache.recordIfAbsent('k2', 200), (err: unknown) => err instanceof NonceCacheError && err.code === 'CacheFull');
    assert.equal(tinyCache.recordIfAbsent('k2', 1200), true);
  });

  it('pins validated DNS resolution via validateRelayTarget and createPinnedRelayLookup (zero TOCTOU rebinding)', async () => {
    let dnsCalls = 0;
    const rebindingLookup = async () => {
      dnsCalls += 1;
      return dnsCalls === 1
        ? [{ address: '93.184.216.34', family: 4 as const }]
        : [{ address: '127.0.0.1', family: 4 as const }];
    };

    const validated = await validateRelayTarget('https://hop2.mesh.example:8443/relay', {
      lookupFn: rebindingLookup,
    });
    assert.equal(validated.url, 'https://hop2.mesh.example:8443/relay');
    assert.equal(validated.agent, false);
    assert.deepEqual(validated.resolvedAddresses, [{ address: '93.184.216.34', family: 4 }]);
    assert.equal(dnsCalls, 1);

    for (let i = 0; i < 3; i++) {
      await new Promise<void>((resolve, reject) => {
        validated.pinnedLookup('hop2.mesh.example', {}, (err, address, family) => {
          try {
            assert.equal(err, null);
            assert.equal(address, '93.184.216.34');
            assert.equal(family, 4);
            resolve();
          } catch (e) { reject(e); }
        });
      });
    }
    assert.equal(dnsCalls, 1);

    const standalone = createPinnedRelayLookup(validated.resolvedAddresses, 'hop2.mesh.example');
    await new Promise<void>((resolve, reject) => {
      standalone('hop2.mesh.example', { all: true }, (err, addrs) => {
        try {
          assert.equal(err, null);
          assert.ok(Array.isArray(addrs) && addrs.length === 1 && addrs[0]?.address === '93.184.216.34');
          resolve();
        } catch (e) { reject(e); }
      });
    });
    await new Promise<void>((resolve, reject) => {
      standalone('other.example', {}, (err) => {
        try {
          assert.ok(err instanceof ObliviousRelayError && err.code === 'BlockedTarget');
          resolve();
        } catch (e) { reject(e); }
      });
    });
    await new Promise<void>((resolve, reject) => {
      standalone('hop2.mesh.example', { family: 6 }, (err) => {
        try {
          assert.ok(err instanceof ObliviousRelayError && err.code === 'BlockedTarget');
          resolve();
        } catch (e) { reject(e); }
      });
    });
  });
});
