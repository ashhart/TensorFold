import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { BoundedNonceCache } from '../src/nonce-cache.js';
import {
  HASHCASH_POW_DOMAIN,
  HashcashError,
  countLeadingZeroBits,
  issueChallenge,
  solveChallenge,
  verifySolution,
} from '../src/hashcash.js';

describe('Zero-IP Hashcash PoW anti-spam gate', () => {
  const secret = new Uint8Array(randomBytes(32));

  it('counts leading zero bits accurately across byte boundaries', () => {
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x80, 0x00])), 0);
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x40, 0xff])), 1);
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x0f, 0xff])), 4);
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x01, 0xff])), 7);
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x00, 0x80])), 8);
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x00, 0x0f, 0xff])), 12);
    assert.equal(countLeadingZeroBits(Uint8Array.from([0x00, 0x00, 0x00])), 24);
  });

  it('issues, solves, verifies, and rejects replay without any IP state', () => {
    const now = 1_700_000_000_000;
    const spentCache = new BoundedNonceCache({ ttlMs: 60_000, maxEntries: 100 });
    const challenge = issueChallenge({
      resource: 'relay:hop1:submit',
      difficultyBits: 12,
      ttlMs: 30_000,
      secret,
      now,
    });

    const solved = solveChallenge(challenge);
    assert.ok(solved.leadingZeroBits >= 12);
    assert.equal(solved.hashHex.length, 64);

    const verified = verifySolution({
      challenge,
      counter: solved.counter,
      secret,
      spentCache,
      now: now + 1000,
      expectedResource: 'relay:hop1:submit',
      minDifficultyBits: 12,
    });
    assert.equal(verified.valid, true);
    assert.equal(verified.hashHex, solved.hashHex);
    assert.equal(spentCache.size, 1);

    assert.throws(
      () => verifySolution({ challenge, counter: solved.counter, secret, spentCache, now: now + 2000 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'ReplayDetected',
    );
  });

  it('keys replay cache strictly by challenge.nonce so distinct counters for the same challenge fail without consuming cache slots', () => {
    const now = 1_700_000_000_000;
    const spentCache = new BoundedNonceCache({ ttlMs: 60_000, maxEntries: 1 });
    const challenge = issueChallenge({
      resource: 'relay:hop1:submit',
      difficultyBits: 4,
      ttlMs: 30_000,
      secret,
      now,
    });

    const validCounters: number[] = [];
    const prefix = `${HASHCASH_POW_DOMAIN}|${challenge.nonce}|${challenge.resource}|`;
    for (let c = 0; c < 10_000 && validCounters.length < 5; c++) {
      const digest = createHash('sha256').update(`${prefix}${c}`, 'utf8').digest();
      if (countLeadingZeroBits(digest) >= challenge.difficultyBits) {
        validCounters.push(c);
      }
    }
    assert.equal(validCounters.length, 5);

    const first = verifySolution({ challenge, counter: validCounters[0]!, secret, spentCache, now: now + 100 });
    assert.equal(first.valid, true);
    assert.equal(spentCache.size, 1);

    // Every additional valid counter for the SAME challenge.nonce MUST fail with ReplayDetected (never CacheFull!)
    for (const altCounter of validCounters.slice(1)) {
      assert.throws(
        () => verifySolution({ challenge, counter: altCounter, secret, spentCache, now: now + 200 }),
        (err: unknown) => err instanceof HashcashError && err.code === 'ReplayDetected',
      );
      assert.equal(spentCache.size, 1);
    }
  });

  it('rejects tampered MAC, expired challenge, insufficient work/difficulty, and resource mismatch BEFORE mutating cache', () => {
    const now = 1_700_000_000_000;
    const spentCache = new BoundedNonceCache({ ttlMs: 60_000, maxEntries: 100 });
    const challenge = issueChallenge({
      resource: 'inference:anonymous',
      difficultyBits: 10,
      ttlMs: 10_000,
      secret,
      now,
    });
    const solved = solveChallenge(challenge);

    const badMac = (challenge.mac[0] === 'a' ? 'b' : 'a') + challenge.mac.slice(1);
    assert.throws(
      () => verifySolution({ challenge: { ...challenge, mac: badMac }, counter: solved.counter, secret, spentCache, now: now + 500 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'InvalidMac',
    );
    assert.throws(
      () => verifySolution({ challenge: { ...challenge, difficultyBits: 1 }, counter: solved.counter, secret, spentCache, now: now + 500 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'InvalidMac',
    );
    const otherSecret = new Uint8Array(randomBytes(32));
    assert.throws(
      () => verifySolution({ challenge, counter: solved.counter, secret: otherSecret, spentCache, now: now + 500 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'InvalidMac',
    );
    assert.throws(
      () => verifySolution({ challenge, counter: solved.counter, secret, spentCache, now: now + 10_000 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'ChallengeExpired',
    );
    assert.throws(
      () => verifySolution({ challenge, counter: solved.counter, secret, spentCache, now: now + 500, minDifficultyBits: 16 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'InsufficientDifficulty',
    );
    assert.throws(
      () => verifySolution({ challenge, counter: solved.counter, secret, spentCache, now: now + 500, expectedResource: 'other:resource' }),
      (err: unknown) => err instanceof HashcashError && err.code === 'ResourceMismatch',
    );

    let badCounter = solved.counter + 1;
    while (badCounter < solved.counter + 1000) {
      try {
        verifySolution({ challenge, counter: badCounter, secret, spentCache, now: now + 500 });
        assert.fail('unexpected second solution');
      } catch (err) {
        if (err instanceof HashcashError && err.code === 'InsufficientWork') break;
        throw err;
      }
    }

    assert.equal(spentCache.size, 0);
    assert.throws(
      () => issueChallenge({ resource: 'a|b', difficultyBits: 8, ttlMs: 5000, secret }),
      (err: unknown) => err instanceof HashcashError && err.code === 'InvalidChallenge',
    );

    const ok = verifySolution({ challenge, counter: solved.counter, secret, spentCache, now: now + 500 });
    assert.equal(ok.valid, true);
    assert.equal(spentCache.size, 1);

    const hard = issueChallenge({ resource: 'hard:op', difficultyBits: 28, ttlMs: 5000, secret, now });
    assert.throws(
      () => solveChallenge(hard, 5),
      (err: unknown) => err instanceof HashcashError && err.code === 'MaxIterationsExceeded',
    );
  });

  it('fails closed with CacheTtlTooShort when challenge lifetime exceeds spentCache.ttlMs', () => {
    const now = 1_700_000_000_000;
    const shortCache = new BoundedNonceCache({ ttlMs: 10_000, maxEntries: 100 });
    const longChallenge = issueChallenge({
      resource: 'inference:anonymous',
      difficultyBits: 8,
      ttlMs: 30_000,
      secret,
      now,
    });
    const solved = solveChallenge(longChallenge);

    assert.throws(
      () => verifySolution({ challenge: longChallenge, counter: solved.counter, secret, spentCache: shortCache, now: now + 1000 }),
      (err: unknown) => err instanceof HashcashError && err.code === 'CacheTtlTooShort',
    );
    assert.equal(shortCache.size, 0);

    const ok = verifySolution({ challenge: longChallenge, counter: solved.counter, secret, spentCache: shortCache, now: now + 20_000 });
    assert.equal(ok.valid, true);
    assert.equal(shortCache.size, 1);
  });

  it('rejects NaN and out-of-range minDifficultyBits fail-closed without mutating spentCache', () => {
    const now = 1_700_000_000_000;
    const spentCache = new BoundedNonceCache({ ttlMs: 60_000, maxEntries: 100 });
    const challenge = issueChallenge({
      resource: 'inference:anonymous',
      difficultyBits: 4,
      ttlMs: 30_000,
      secret,
      now,
    });
    const solved = solveChallenge(challenge);

    for (const badMin of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0, -1, 33, 4.5]) {
      assert.throws(
        () => verifySolution({
          challenge,
          counter: solved.counter,
          secret,
          spentCache,
          now: now + 100,
          minDifficultyBits: badMin,
        }),
        (err: unknown) => err instanceof HashcashError && err.code === 'InvalidConfig',
        `expected minDifficultyBits=${String(badMin)} to be rejected`,
      );
    }
    assert.equal(spentCache.size, 0);

    const ok = verifySolution({
      challenge, counter: solved.counter, secret, spentCache, now: now + 100, minDifficultyBits: 4,
    });
    assert.equal(ok.valid, true);
    assert.equal(spentCache.size, 1);
  });
});
