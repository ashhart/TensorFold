import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  PII_CATEGORIES,
  PiiVaultError,
  PiiVaultSession,
  isValidIban,
  isValidLuhn,
} from '../src/pii-vault.js';

describe('PiiVaultSession', () => {
  it('redacts all 11 PII categories deterministically with randomized session tags and rehydrates accurately', () => {
    const pemKey = [
      '-----BEGIN PRIVATE KEY-----',
      'MC4CAQAwBQYDK2VwBCIEINTuctv5E1hK1bbY8fdp+K06/nwoy/2HH techniques',
      '-----END PRIVATE KEY-----',
    ].join('\n');
    const jwt = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkFsaWNlIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c';
    const secrets = {
      email: 'alice.smith+dev@example.org',
      phone: '+1-415-555-0199',
      ssn: '123-45-6789',
      card: '4532-0151-1283-0366',
      iban: 'DE89 3704 0044 0532 0130 00',
      skKey: 'sk-proj-supersecret9876543210',
      ghpKey: 'ghp_1234567890abcdef1234',
      awsKey: 'AKIAIOSFODNN7EXAMPLE',
      bearerTok: 'opaque_token_xyz_99887766',
      jwt,
      pemKey,
      ipv4: '203.0.113.42',
      ipv6: '2001:db8::8a2e:370:7334',
      macPath: '/Users/alice/projects/secret.env',
      linuxPath: '/home/bob/.ssh/config',
      winPath: 'C:\\Users\\carol\\Documents\\tax.pdf',
    };

    const prompt = [
      `Contact ${secrets.email} or ${secrets.phone}, SSN ${secrets.ssn}.`,
      `Card ${secrets.card}, IBAN ${secrets.iban}.`,
      `Keys: ${secrets.skKey}, ${secrets.ghpKey}, ${secrets.awsKey}, Authorization: Bearer ${secrets.bearerTok}.`,
      `JWT: ${secrets.jwt}`,
      `PEM:\n${secrets.pemKey}`,
      `Hosts: ${secrets.ipv4} and ${secrets.ipv6}.`,
      `Files: ${secrets.macPath}, ${secrets.linuxPath}, ${secrets.winPath}.`,
      `Repeat email: ${secrets.email} and key: ${secrets.skKey}.`,
    ].join('\n');

    const vault = new PiiVaultSession();
    const tag = vault.placeholderTag;
    assert.match(tag, /^[0-9a-f]{6}$/);

    const { redacted, count } = vault.redactText(prompt);

    assert.equal(PII_CATEGORIES.length, 11);
    assert.equal(count, 18);
    assert.equal(vault.entryCount, 16);

    for (const [label, secret] of Object.entries(secrets)) {
      assert.ok(!redacted.includes(secret), `redacted text leaked ${label}`);
    }

    assert.ok(redacted.includes(`[EMAIL_${tag}_1]`));
    assert.ok(redacted.includes(`[PHONE_${tag}_1]`));
    assert.ok(redacted.includes(`[SSN_${tag}_1]`));
    assert.ok(redacted.includes(`[CARD_${tag}_1]`));
    assert.ok(redacted.includes(`[IBAN_${tag}_1]`));
    assert.ok(redacted.includes(`[API_KEY_${tag}_1]`));
    assert.ok(redacted.includes(`[JWT_${tag}_1]`));
    assert.ok(redacted.includes(`[PRIVATE_KEY_${tag}_1]`));
    assert.ok(redacted.includes(`[IPV4_${tag}_1]`));
    assert.ok(redacted.includes(`[IPV6_${tag}_1]`));
    assert.ok(redacted.includes(`[LOCAL_PATH_${tag}_1]`));
    assert.ok(redacted.includes(`[LOCAL_PATH_${tag}_2]`));
    assert.ok(redacted.includes(`[LOCAL_PATH_${tag}_3]`));
    assert.ok(redacted.includes(`Repeat email: [EMAIL_${tag}_1] and key: [API_KEY_${tag}_1].`));

    const stream = vault.createRehydrationStream();
    const rehydrated = stream.push(redacted) + stream.flush();
    assert.equal(rehydrated, prompt);
    vault.destroy();
  });

  it('prevents literal [EMAIL_1] collision/exfiltration and validates custom placeholderTag', () => {
    const v1 = new PiiVaultSession();
    const v2 = new PiiVaultSession();
    assert.notEqual(v1.placeholderTag, v2.placeholderTag);

    v1.redactText('topsecret@example.com');
    const stream = v1.createRehydrationStream();
    // Untrusted/literal [EMAIL_1] or forged foreign tag MUST NOT exfiltrate the vaulted email!
    const output = stream.push(`Literal [EMAIL_1] and forged [EMAIL_${v2.placeholderTag}_1] stay untouched.`) + stream.flush();
    assert.equal(output, `Literal [EMAIL_1] and forged [EMAIL_${v2.placeholderTag}_1] stay untouched.`);
    assert.equal(output.includes('topsecret@example.com'), false);

    // Custom placeholderTag validation
    const custom = new PiiVaultSession({ placeholderTag: 'Sess42AB' });
    assert.equal(custom.redactText('ops@example.com').redacted, '[EMAIL_Sess42AB_1]');
    for (const badTag of ['', 'abc', 'a'.repeat(17), 'bad_tag', 'tag-1', 'a.*b']) {
      assert.throws(
        () => new PiiVaultSession({ placeholderTag: badTag }),
        (err: unknown) => err instanceof PiiVaultError && err.code === 'InvalidConfig',
      );
    }

    v1.destroy();
    v2.destroy();
    custom.destroy();
  });

  it('redacts chat message arrays without mutating originals and shares session mapping', () => {
    const vault = new PiiVaultSession();
    const tag = vault.placeholderTag;
    const input = [
      { role: 'system', content: 'Owner email is ops@tensorfold.dev at /Users/ops/config.toml.' },
      { role: 'user', content: 'Reply to ops@tensorfold.dev and admin@tensorfold.dev.' },
    ];
    const snapshot = structuredClone(input);

    const { messages, count } = vault.redactMessages(input);
    assert.deepEqual(input, snapshot);
    assert.equal(count, 4);
    assert.equal(messages[0]!.content, `Owner email is [EMAIL_${tag}_1] at [LOCAL_PATH_${tag}_1].`);
    assert.equal(messages[1]!.content, `Reply to [EMAIL_${tag}_1] and [EMAIL_${tag}_2].`);
    vault.destroy();
  });

  it('rehydrates split SSE chunks across arbitrary and 1-char boundaries and cleans up activeBuffers on flush()', () => {
    const vault = new PiiVaultSession();
    const tag = vault.placeholderTag;
    const { redacted } = vault.redactText('Send to alice@example.com from /Users/alice/app.ts using sk-live-abcdef123456.');
    assert.equal(redacted, `Send to [EMAIL_${tag}_1] from [LOCAL_PATH_${tag}_1] using [API_KEY_${tag}_1].`);

    const s1 = vault.createRehydrationStream();
    assert.equal(vault.activeStreamCount, 1);
    const p1 = s1.push('Hello [EMA');
    assert.equal(p1, 'Hello ');
    const p2 = s1.push(`IL_${tag}_1] path [LOCAL_`);
    assert.equal(p2, 'alice@example.com path ');
    const p3 = s1.push(`PATH_${tag}_1] key [API_KEY_${tag}_1]!`);
    assert.equal(p3, '/Users/alice/app.ts key sk-live-abcdef123456!');
    assert.equal(s1.flush(), '');
    assert.equal(vault.activeStreamCount, 0, 'flushed stream must be removed from activeBuffers');

    const tricky = `prefix [not_pii] [EMAIL_1] [[EMAIL_${tag}_1] [EMAIL_[EMAIL_${tag}_1] [EMAIL_${tag}_99] [EMA`;
    const s2 = vault.createRehydrationStream();
    let out = '';
    for (const ch of tricky) out += s2.push(ch);
    out += s2.flush();
    assert.equal(out, `prefix [not_pii] [EMAIL_1] [alice@example.com [EMAIL_alice@example.com [EMAIL_${tag}_99] [EMA`);
    assert.equal(vault.activeStreamCount, 0);

    // Repeated stream creation & flush must not leak activeBuffers
    for (let i = 0; i < 200; i++) {
      const s = vault.createRehydrationStream();
      s.push('chunk [EMA');
      s.flush();
    }
    assert.equal(vault.activeStreamCount, 0);

    assert.throws(
      () => new PiiVaultSession({ maxPendingBuffer: 24 }),
      (err: unknown) => err instanceof PiiVaultError && err.code === 'InvalidConfig',
    );
    const bounded = new PiiVaultSession({ maxPendingBuffer: 25 });
    bounded.redactText('bob@example.com');
    const s3 = bounded.createRehydrationStream();
    const longFake = `[PRIVATE_KEY_${bounded.placeholderTag}_` + '1'.repeat(60);
    const flushedImmediately = s3.push(longFake);
    assert.ok(flushedImmediately.length > 0, 'buffer must flush once maxPendingBuffer is exceeded');
    assert.equal(flushedImmediately + s3.flush(), longFake);
    assert.equal(bounded.activeStreamCount, 0);

    vault.destroy();
    bounded.destroy();
  });

  it('budgets full counter digits in minBuffer and streams 16-char tags with entry #100+ without truncation', () => {
    const tag16 = '0123456789abcdef';
    // With 16-char tag and maxEntries=150 (3 digits), [PRIVATE_KEY_<16-char>_150] is 34 bytes
    assert.throws(
      () => new PiiVaultSession({ placeholderTag: tag16, maxEntries: 150, maxPendingBuffer: 33 }),
      (err: unknown) => err instanceof PiiVaultError && err.code === 'InvalidConfig',
    );
    // With 16-char tag and default maxEntries=4096 (4 digits), [PRIVATE_KEY_<16-char>_4096] is 35 bytes
    assert.throws(
      () => new PiiVaultSession({ placeholderTag: tag16, maxPendingBuffer: 34 }),
      (err: unknown) => err instanceof PiiVaultError && err.code === 'InvalidConfig',
    );

    const exactMin = new PiiVaultSession({ placeholderTag: tag16, maxEntries: 150, maxPendingBuffer: 34 });
    const defaultBuf = new PiiVaultSession({ placeholderTag: tag16, maxEntries: 4096 });
    const hugeCap = new PiiVaultSession({ placeholderTag: tag16, maxEntries: Number.MAX_SAFE_INTEGER });
    try {
      const secrets: string[] = [];
      let lastRedactedMin = '';
      let lastRedactedDefault = '';
      for (let i = 1; i <= 105; i++) {
        const pem = `-----BEGIN PRIVATE KEY-----\nKEY_MATERIAL_NUMBER_${String(i).padStart(4, '0')}\n-----END PRIVATE KEY-----`;
        secrets.push(pem);
        lastRedactedMin = exactMin.redactText(`Entry ${i}: ${pem}`).redacted;
        lastRedactedDefault = defaultBuf.redactText(`Entry ${i}: ${pem}`).redacted;
      }
      assert.equal(lastRedactedMin, `Entry 105: [PRIVATE_KEY_${tag16}_105]`);
      assert.equal(lastRedactedDefault, `Entry 105: [PRIVATE_KEY_${tag16}_105]`);

      const payload = `Item 100=[PRIVATE_KEY_${tag16}_100] and Item 105=[PRIVATE_KEY_${tag16}_105]!`;
      const expected = `Item 100=${secrets[99]!} and Item 105=${secrets[104]!}!`;

      for (const session of [exactMin, defaultBuf]) {
        const stream = session.createRehydrationStream();
        let rehydrated = '';
        for (const ch of payload) rehydrated += stream.push(ch);
        rehydrated += stream.flush();
        assert.equal(rehydrated, expected);
      }

      const hugeRes = hugeCap.redactText('ops@example.com');
      const hs = hugeCap.createRehydrationStream();
      assert.equal(hs.push(hugeRes.redacted) + hs.flush(), 'ops@example.com');
    } finally {
      exactMin.destroy();
      defaultBuf.destroy();
      hugeCap.destroy();
    }
  });

  it('redacts IPv6 addresses with %zone and %25zone identifiers cleanly and rejects false positives', () => {
    assert.equal(isValidLuhn('4532-0151-1283-0366'), true);
    assert.equal(isValidLuhn('4532-0151-1283-0367'), false);
    assert.equal(isValidLuhn('0000-0000-0000-0000'), false);
    assert.equal(isValidIban('DE89 3704 0044 0532 0130 00'), true);
    assert.equal(isValidIban('DE00 3704 0044 0532 0130 00'), false);

    const benign = [
      'Order ID 4532-0151-1283-0367 and 0000-0000-0000-0000.',
      'Bad IBAN DE00 3704 0044 0532 0130 00.',
      'Time is 12:34:56, date is 2026-12-19, version v1.2.3.4.',
      'C++ std::vector<int> and invalid SSN 000-12-3456 or 666-12-3456.',
      'URL https://example.com/Users/profile should not match local path.',
    ].join(' ');

    const vault = new PiiVaultSession();
    const tag = vault.placeholderTag;
    const { redacted, count } = vault.redactText(benign);
    assert.equal(count, 0);
    assert.equal(redacted, benign);

    const edgeInput = 'Ping 198.51.100.7. Loopback ::1, mapped ::ffff:192.0.2.1, zoned fe80::1%en0, uri-zoned [fe80::1%25en0]:8080, vlan fe80::a:b%eth0.100.';
    const edge = vault.redactText(edgeInput);
    assert.equal(edge.count, 6);
    assert.equal(
      edge.redacted,
      `Ping [IPV4_${tag}_1]. Loopback [IPV6_${tag}_1], mapped [IPV6_${tag}_2], zoned [IPV6_${tag}_3], uri-zoned [[IPV6_${tag}_4]]:8080, vlan [IPV6_${tag}_5].`,
    );
    assert.equal(edge.redacted.includes('%en0'), false);
    assert.equal(edge.redacted.includes('%25en0'), false);
    assert.equal(edge.redacted.includes('%eth0.100'), false);

    const s = vault.createRehydrationStream();
    assert.equal(s.push(edge.redacted) + s.flush(), edgeInput);
    vault.destroy();
  });

  it('wipes all internal state and fails closed after destroy()', () => {
    const vault = new PiiVaultSession();
    vault.redactText('secret@example.com');
    const stream = vault.createRehydrationStream();
    assert.equal(stream.push('[EMA'), '');
    assert.equal(vault.entryCount, 1);
    assert.equal(vault.activeStreamCount, 1);
    assert.equal(vault.isDestroyed, false);

    vault.destroy();
    assert.equal(vault.isDestroyed, true);
    assert.equal(vault.entryCount, 0);
    assert.equal(vault.activeStreamCount, 0);

    vault.destroy();
    assert.throws(() => vault.redactText('a@b.co'), (err: unknown) => err instanceof PiiVaultError && err.code === 'VaultDestroyed');
    assert.throws(() => vault.redactMessages([{ role: 'user', content: 'hi' }]), (err: unknown) => err instanceof PiiVaultError && err.code === 'VaultDestroyed');
    assert.throws(() => vault.createRehydrationStream(), (err: unknown) => err instanceof PiiVaultError && err.code === 'VaultDestroyed');
    assert.throws(() => stream.push('IL_1]'), (err: unknown) => err instanceof PiiVaultError && err.code === 'VaultDestroyed');
    assert.throws(() => stream.flush(), (err: unknown) => err instanceof PiiVaultError && err.code === 'VaultDestroyed');
  });
});
