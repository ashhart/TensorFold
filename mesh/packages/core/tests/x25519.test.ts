import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  X25519Error,
  X25519_KEY_BYTES,
  X25519_LOW_ORDER_POINTS,
  computeX25519SharedSecret,
  generateRawX25519KeyPair,
  importRawX25519PrivateKey,
  importRawX25519PublicKey,
  isLowOrderX25519PublicKey,
} from '../src/index.js';

describe('shared X25519 raw key helpers', () => {
  it('agrees on shared secrets between generated keypairs and zeroizes private keys', () => {
    assert.equal(X25519_KEY_BYTES, 32);
    assert.equal(X25519_LOW_ORDER_POINTS.size, 12);

    const alice = generateRawX25519KeyPair();
    const bob = generateRawX25519KeyPair();
    assert.equal(isLowOrderX25519PublicKey(alice.publicKey), false);
    assert.equal(isLowOrderX25519PublicKey(bob.publicKey), false);

    assert.equal(importRawX25519PublicKey(alice.publicKey).asymmetricKeyType, 'x25519');
    assert.equal(importRawX25519PrivateKey(alice.privateKey).asymmetricKeyType, 'x25519');

    const s1 = computeX25519SharedSecret(alice.privateKey, bob.publicKey);
    const s2 = computeX25519SharedSecret(bob.privateKey, alice.publicKey);
    assert.equal(s1.byteLength, 32);
    assert.deepEqual(s1, s2);

    alice.zeroize();
    bob.zeroize();
    assert.ok(alice.privateKey.every((b) => b === 0));
    assert.ok(bob.privateKey.every((b) => b === 0));
  });

  it('rejects all 12 RFC 7748 low-order points, bit-255 equivalents, and invalid lengths', () => {
    const alice = generateRawX25519KeyPair();
    try {
      for (const hex of X25519_LOW_ORDER_POINTS) {
        const pt = new Uint8Array(Buffer.from(hex, 'hex'));
        assert.equal(isLowOrderX25519PublicKey(pt), true, `expected low-order point: ${hex}`);
        assert.throws(
          () => importRawX25519PublicKey(pt),
          (e: unknown) => e instanceof X25519Error && e.code === 'LowOrderPoint',
        );
        assert.throws(
          () => computeX25519SharedSecret(alice.privateKey, pt),
          (e: unknown) => e instanceof X25519Error && e.code === 'LowOrderPoint',
        );
      }

      // Bit-255 set variants of low-order points (masked by RFC 7748)
      for (const hex of [
        '0000000000000000000000000000000000000000000000000000000000000080',
        '0100000000000000000000000000000000000000000000000000000000000080',
        'ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
      ]) {
        const pt = new Uint8Array(Buffer.from(hex, 'hex'));
        assert.equal(isLowOrderX25519PublicKey(pt), true);
        assert.throws(
          () => computeX25519SharedSecret(alice.privateKey, pt),
          (e: unknown) => e instanceof X25519Error && e.code === 'LowOrderPoint',
        );
      }

      assert.throws(
        () => importRawX25519PublicKey(new Uint8Array(31)),
        (e: unknown) => e instanceof X25519Error && e.code === 'InvalidKeyLength',
      );
      assert.throws(
        () => importRawX25519PrivateKey(new Uint8Array(33)),
        (e: unknown) => e instanceof X25519Error && e.code === 'InvalidKeyLength',
      );
    } finally {
      alice.zeroize();
    }
  });
});
