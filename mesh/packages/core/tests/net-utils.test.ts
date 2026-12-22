import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  createPinnedLookup,
  extractHostHeaderHostname,
  hasDuplicateHostHeader,
  isLoopbackHost,
  isLoopbackLocalAddr,
  normalizeHost,
  stripHostBrackets,
} from '../src/index.js';

describe('net-utils shared network helpers', () => {
  it('strips host brackets, normalizes hostnames, and identifies loopback hosts and local addrs', () => {
    assert.equal(stripHostBrackets('[::1]'), '::1');
    assert.equal(stripHostBrackets('127.0.0.1'), '127.0.0.1');
    assert.equal(normalizeHost('  [2001:DB8::1]  '), '2001:db8::1');
    assert.equal(normalizeHost('LOCALHOST.'), 'localhost');

    for (const h of [
      '127.0.0.1', '127.0.0.0', '127.1.2.3', '127.255.255.254',
      '::1', '[::1]', '0:0:0:0:0:0:0:1',
      '::ffff:127.0.0.1', '::ffff:127.255.0.1', '[::ffff:127.0.0.1]', '::ffff:7f00:0001',
      'localhost', 'LOCALHOST.', '  localhost  ',
    ]) {
      assert.equal(isLoopbackHost(h), true, `expected loopback host: ${h}`);
    }

    for (const h of [
      undefined, '', '0.0.0.0', '128.0.0.1', '127.1', '0177.0.0.1',
      '::2', '::ffff:10.0.0.1', '10.0.0.1', 'example.com', 'localhost..', '127.0.0.1 bad',
    ]) {
      assert.equal(isLoopbackHost(h), false, `expected non-loopback host: ${String(h)}`);
    }

    for (const a of [undefined, '', '127.0.0.1', '127.42.0.1', '::1', '::ffff:127.0.0.1', '::ffff:127.0.1.1']) {
      assert.equal(isLoopbackLocalAddr(a), true, `expected loopback local addr: ${String(a)}`);
    }
    for (const a of ['0.0.0.0', '192.168.1.1', '203.0.113.1', '2606:4700::1', 'localhost']) {
      assert.equal(isLoopbackLocalAddr(a), false, `expected non-loopback local addr: ${a}`);
    }
  });

  it('extracts Host header hostnames strictly and rejects malformed/control/userinfo inputs', () => {
    assert.equal(extractHostHeaderHostname('127.0.0.1:8080'), '127.0.0.1');
    assert.equal(extractHostHeaderHostname('[::1]:8080'), '::1');
    assert.equal(extractHostHeaderHostname('[2606:4700:4700::1111]'), '2606:4700:4700::1111');
    assert.equal(extractHostHeaderHostname('API.TensorFold.Example.:443'), 'api.tensorfold.example');
    assert.equal(extractHostHeaderHostname('localhost'), 'localhost');

    for (const bad of [
      undefined, '', '   ', '127.0.0.1\r\nX-Inject: 1', '127.0.0.1\x00', 'a\tb',
      'user@127.0.0.1', '127.0.0.1/path', '127.0.0.1\\path', '127.0.0.1?q=1',
      '127.0.0.1:0', '127.0.0.1:65536', '127.0.0.1:080', '127.0.0.1:abc',
      '::1:8080', '[not-ipv6]:8080', '[::1]:99999', 'a b.com', ':8080',
    ]) {
      assert.equal(extractHostHeaderHostname(bad), null, `expected null for Host: ${JSON.stringify(bad)}`);
    }
  });

  it('detects duplicate Host headers across headers.host arrays and rawHeaders even indices', () => {
    assert.equal(hasDuplicateHostHeader({}), false);
    assert.equal(hasDuplicateHostHeader({ headers: { host: '127.0.0.1:8080' } }), false);
    assert.equal(
      hasDuplicateHostHeader({
        headers: { host: '127.0.0.1:8080' },
        rawHeaders: ['Host', '127.0.0.1:8080', 'Accept', '*/*'],
      }),
      false,
    );
    // Odd-index header value equal to 'host' must NOT trigger false positive
    assert.equal(
      hasDuplicateHostHeader({
        headers: { host: 'localhost' },
        rawHeaders: ['X-Custom', 'host', 'Host', 'localhost', 'X-Other', 'HOST'],
      }),
      false,
    );

    assert.equal(hasDuplicateHostHeader({ headers: { host: ['127.0.0.1', 'evil.example'] } }), true);
    assert.equal(hasDuplicateHostHeader({ headers: { host: ['127.0.0.1'] } }), true);
    assert.equal(
      hasDuplicateHostHeader({
        headers: { host: '127.0.0.1' },
        rawHeaders: ['Host', '127.0.0.1', 'host', 'evil.example'],
      }),
      true,
    );
    assert.equal(
      hasDuplicateHostHeader({
        rawHeaders: ['HOST', '127.0.0.1', 'Accept', 'application/json', 'hOsT', '127.0.0.1'],
      }),
      true,
    );
  });

  it('pins DNS lookup to expected host and supports single and { all: true } callbacks', async () => {
    const pinned = createPinnedLookup('Inference.Example.COM.', [
      { address: '93.184.216.34', family: 4 },
      { address: '2606:2800:220:1:248:1893:25c8:1946', family: 6 },
    ]);

    await new Promise<void>((resolve, reject) => {
      pinned('inference.example.com', { all: true }, (err, addrs) => {
        try {
          assert.equal(err, null);
          assert.ok(Array.isArray(addrs) && addrs.length === 2);
          assert.equal(addrs[0]?.address, '93.184.216.34');
          assert.equal(addrs[1]?.family, 6);
          resolve();
        } catch (e) { reject(e); }
      });
    });

    await new Promise<void>((resolve, reject) => {
      pinned('inference.example.com', { family: 6 }, (err, addr, fam) => {
        try {
          assert.equal(err, null);
          assert.equal(addr, '2606:2800:220:1:248:1893:25c8:1946');
          assert.equal(fam, 6);
          resolve();
        } catch (e) { reject(e); }
      });
    });

    await new Promise<void>((resolve, reject) => {
      pinned('evil.example.com', {}, (err) => {
        try {
          assert.ok(err instanceof Error);
          resolve();
        } catch (e) { reject(e); }
      });
    });
  });
});
