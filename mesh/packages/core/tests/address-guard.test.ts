import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  BlockedAddressError,
  assertPublicAddress,
  createGuardedLookup,
  isBlockedHost,
  isForbiddenIp,
  type LookupFn,
} from '../src/address-guard.js';

describe('SSRF address guard', () => {
  it('blocks all private, loopback, CGNAT, link-local, multicast, and reserved IPv4 addresses', () => {
    const forbidden = [
      '0.0.0.0', '0.1.2.3',
      '10.0.0.1', '10.255.255.254',
      '100.64.0.1', '100.127.255.254',
      '127.0.0.1', '127.255.255.254',
      '169.254.0.1', '169.254.169.254',
      '172.16.0.1', '172.31.255.254',
      '192.0.0.1', '192.0.2.1',
      '192.88.99.0', '192.88.99.1', '192.88.99.255',
      '192.168.0.1', '192.168.255.254',
      '198.18.0.1', '198.19.255.254', '198.51.100.1', '203.0.113.1',
      '224.0.0.1', '239.255.255.255',
      '240.0.0.1', '255.255.255.255',
      // Malformed / obfuscated fail closed
      '0177.0.0.1', '127.1', '0x7f000001', '2130706433', '', '999.1.1.1',
    ];
    for (const ip of forbidden) {
      assert.equal(isForbiddenIp(ip), true, `expected IPv4 ${ip} to be forbidden`);
    }

    const allowed = [
      '1.1.1.1', '8.8.8.8', '93.184.216.34',
      '100.63.255.255', '100.128.0.1', '172.15.255.255', '172.32.0.1',
      '192.88.98.255', '192.88.100.0',
    ];
    for (const ip of allowed) {
      assert.equal(isForbiddenIp(ip), false, `expected IPv4 ${ip} to be allowed`);
    }
  });

  it('blocks IPv6 loopback, ULA, link/site-local, multicast, mapped/compat/translated, NAT64 private, and entire RFC 8215', () => {
    const forbidden = [
      '::', '::1',
      'fc00::1', 'fd12:3456:789a::1',
      'fe80::1', 'fe80::1%en0', 'febf::1',
      'fec0::1', 'feff::1',
      'ff00::1', 'ff02::1',
      // IPv4-mapped, IPv4-compat, IPv4-translated
      '::ffff:127.0.0.1', '::ffff:10.0.0.1', '::ffff:169.254.169.254', '::ffff:8.8.8.8',
      '::127.0.0.1', '::10.0.0.1',
      '::ffff:0:127.0.0.1', '::ffff:0:10.0.0.1',
      // NAT64 64:ff9b::/96 with embedded private/reserved IPv4
      '64:ff9b::127.0.0.1', '64:ff9b::10.0.0.1', '64:ff9b::169.254.169.254',
      '64:ff9b::100.64.0.1', '64:ff9b::7f00:1', '64:ff9b::a00:1',
      // Entire RFC 8215 local-use NAT64 64:ff9b:1::/48 (even with public IPv4 suffix!)
      '64:ff9b:1::8.8.8.8', '64:ff9b:1::1.1.1.1', '64:ff9b:1:ffff::1',
      // Documentation (2001:db8::/32 & RFC 9637 3fff::/20), RFC 9602 SRv6 (5f00::/16), discard, Teredo, ORCHID, 6to4
      '2001:db8::1', '3fff::1', '3fff:0fff:ffff::1', '5f00::1', '5f00:ffff::1',
      '100::1', '2001:0:4136:e378:8000:63bf:3fff:fdd2', '2002:7f00:0001::1',
      '2001:10::1', '2001:1f:ffff::1', '2001:20::1', '2001:2f:ffff::1',
    ];
    for (const ip of forbidden) {
      assert.equal(isForbiddenIp(ip), true, `expected IPv6 ${ip} to be forbidden`);
    }

    const allowed = [
      '2606:4700:4700::1111',
      '2001:4860:4860::8888',
      '2001:30::1',
      '3fff:1000::1',
      '5f01::1',
      '64:ff9b::8.8.8.8',
      '64:ff9b::1.1.1.1',
    ];
    for (const ip of allowed) {
      assert.equal(isForbiddenIp(ip), false, `expected IPv6 ${ip} to be allowed`);
    }
  });

  it('blocks local hostnames and obfuscated numeric hosts', () => {
    const blockedHosts = [
      'localhost', 'LOCALHOST.', 'api.localhost', 'node.local', 'db.internal',
      'metadata.google.internal', 'redis', '0177.0.0.1', '2130706433', '0x7f000001', '127.1',
      '[::1]', '[64:ff9b:1::8.8.8.8]', '', 'bad host.com',
    ];
    for (const h of blockedHosts) {
      assert.equal(isBlockedHost(h), true, `expected host ${h} to be blocked`);
    }
    assert.equal(isBlockedHost('inference.tensorfold.example'), false);
    assert.equal(isBlockedHost('1.1.1.1'), false);
    assert.equal(isBlockedHost('[2606:4700:4700::1111]'), false);
  });

  it('blocks DNS rebinding and mixed public/private A/AAAA records in assertPublicAddress and createGuardedLookup', async () => {
    // Mixed dual-stack record: one public + one private -> MUST block
    const mixedLookup: LookupFn = async () => [
      { address: '93.184.216.34', family: 4 },
      { address: 'fd00::1', family: 6 },
    ];
    await assert.rejects(() => assertPublicAddress('dual.example.com', mixedLookup), BlockedAddressError);

    // DNS rebinding: first call public, second call loopback
    let calls = 0;
    const rebindLookup: LookupFn = async () => {
      calls += 1;
      return calls === 1
        ? [{ address: '93.184.216.34', family: 4 }]
        : [{ address: '127.0.0.1', family: 4 }];
    };
    const first = await assertPublicAddress('rebind.example.com', rebindLookup);
    assert.equal(first[0]?.address, '93.184.216.34');

    const guarded = createGuardedLookup(rebindLookup);
    await new Promise<void>((resolve, reject) => {
      guarded('rebind.example.com', {}, (err) => {
        try {
          assert.ok(err instanceof BlockedAddressError);
          resolve();
        } catch (e) {
          reject(e);
        }
      });
    });

    // Guarded lookup succeeds for valid public resolution with { all: true }
    const pubLookup: LookupFn = async () => [{ address: '1.1.1.1', family: 4 }];
    const guardedPub = createGuardedLookup(pubLookup);
    await new Promise<void>((resolve, reject) => {
      guardedPub('public.example.com', { all: true }, (err, addrs) => {
        try {
          assert.equal(err, null);
          assert.ok(Array.isArray(addrs) && addrs[0]?.address === '1.1.1.1');
          resolve();
        } catch (e) {
          reject(e);
        }
      });
    });
  });
});
