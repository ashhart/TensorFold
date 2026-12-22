import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import { CapabilitiesError, parseCapabilities } from '../src/capabilities.js';
import {
  FORBIDDEN_LOG_KEYS,
  ZeroLogLogger,
  ZeroLogViolationError,
  isForbiddenLogKey,
  safeHeaders,
  sanitizeChildEnv,
  sanitizeErrorMessage,
  secureZero,
  zeroize,
} from '../src/index.js';

describe('Zero-log privacy, env sanitization, headers, and capabilities safety', () => {
  it('redacts sensitive keys and masks error echoes so prompts/IPs/tokens never leak', () => {
    const lines: string[] = [];
    const logger = new ZeroLogLogger({ service: 'mesh-test', sink: (l) => lines.push(l) });

    logger.error('inference_failed', {
      status: 500,
      backend: 'mlx_tf',
      prompt: 'TOP_SECRET_USER_PROMPT',
      messages: [{ role: 'user', content: 'PRIVATE_CHAT_BODY' }],
      content: 'SECRET_COMPLETION',
      authorization: 'Bearer sk-live-supersecret12345',
      apiKey: 'tf_secret_9876543210',
      ip: '203.0.113.42',
      remoteAddress: '198.51.100.7',
      hostname: 'worker-01.example.local',
      serial: 'C02XYZ123456',
      hardwareUuid: '123e4567-e89b-12d3-a456-426614174000',
      errorBody: 'upstream echoed "TOP_SECRET_USER_PROMPT"',
      err: new Error('upstream 400 from 10.0.0.5 with Bearer tok1234567890: bad prompt "SENSITIVE_ECHO"'),
    });

    assert.equal(lines.length, 1);
    const raw = lines[0]!;
    for (const secret of [
      'TOP_SECRET_USER_PROMPT',
      'PRIVATE_CHAT_BODY',
      'SECRET_COMPLETION',
      'sk-live-supersecret12345',
      'tf_secret_9876543210',
      '203.0.113.42',
      '198.51.100.7',
      'worker-01.example.local',
      'C02XYZ123456',
      '123e4567-e89b-12d3-a456-426614174000',
      '10.0.0.5',
      'tok1234567890',
      'SENSITIVE_ECHO',
    ]) {
      assert.ok(!raw.includes(secret), `log leaked sensitive value: ${secret}`);
    }
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    assert.equal(parsed.status, 500);
    assert.equal(parsed.backend, 'mlx_tf');
    assert.equal(parsed.prompt, '[REDACTED]');

    // Drop policy removes forbidden keys altogether
    const dropped: string[] = [];
    const dropLogger = new ZeroLogLogger({ onForbiddenKey: 'drop', sink: (l) => dropped.push(l) });
    dropLogger.info('req', { prompt: 'never', latencyMs: 14 });
    const dropParsed = JSON.parse(dropped[0]!) as Record<string, unknown>;
    assert.equal(dropParsed.prompt, undefined);
    assert.equal(dropParsed.latencyMs, 14);

    // Throw policy fails closed on forbidden keys
    const strictLogger = new ZeroLogLogger({ onForbiddenKey: 'throw', sink: () => {} });
    assert.throws(() => strictLogger.info('req', { apiKey: 'x' }), ZeroLogViolationError);

    // Truncates long error echoes
    const longMsg = sanitizeErrorMessage(new Error('bad '.repeat(100)), 64);
    assert.ok(longMsg.length <= 64);
    assert.ok(longMsg.endsWith('...'));

    // New forbidden keys (voucher/pow/clientAddress/peerAddress) are redacted
    const extraLines: string[] = [];
    const extraLogger = new ZeroLogLogger({ service: 'mesh-test', sink: (l) => extraLines.push(l) });
    extraLogger.info('auth_event', {
      voucher: 'v1.secret.voucher',
      blindVoucher: 'bv_secret',
      'x-tensorfold-voucher': 'hdr_voucher_secret',
      hashcash: 'hc_solution_123',
      'x-pow': 'pow_secret',
      'x-tensorfold-pow': 'tf_pow_secret',
      clientAddress: '198.51.100.9',
      peerAddress: '2001:db8::9',
      note: 'peers ::1 [::1]:8080 2001:db8:: 2001:db8:85a3::8a2e:370:7334 fe80::1 at 2026-12-19T00:00:00Z 12:34:56',
    });
    const extraRaw = extraLines[0]!;
    for (const leaked of [
      'v1.secret.voucher', 'bv_secret', 'hdr_voucher_secret', 'hc_solution_123',
      'pow_secret', 'tf_pow_secret', '198.51.100.9', '::1', '2001:db8::',
      '2001:db8:85a3::8a2e:370:7334', 'fe80::1',
    ]) {
      assert.ok(!extraRaw.includes(leaked), `log leaked value: ${leaked}`);
    }
    const extraParsed = JSON.parse(extraRaw) as Record<string, unknown>;
    assert.equal(extraParsed.note, 'peers [REDACTED_IP] [REDACTED_IP]:8080 [REDACTED_IP] [REDACTED_IP] [REDACTED_IP] at 2026-12-19T00:00:00Z 12:34:56');

    // sanitizeErrorMessage scrubs all IPv6 forms without mangling ISO timestamps or HH:MM:SS
    const errScrubbed = sanitizeErrorMessage(
      new Error('fail ::1 [::1]:8080 2001:db8:: 2001:db8:85a3::8a2e:370:7334 fe80::1 at 2026-12-19T00:00:00Z 12:34:56'),
      256,
    );
    assert.equal(
      errScrubbed,
      'Error: fail [REDACTED_IP] [REDACTED_IP]:8080 [REDACTED_IP] [REDACTED_IP] [REDACTED_IP] at 2026-12-19T00:00:00Z 12:34:56',
    );

    // sanitizeErrorMessage scrubs err.name AND err.code (IPs, tokens, emails, CRLF)
    const dirtyErr = new Error('boom from alice@example.com');
    dirtyErr.name = 'BadErr\r\n192.168.1.9 Bearer tokSecret9999';
    (dirtyErr as { code?: string }).code = '10.0.0.4\nbob@corp.io';
    const cleanDirty = sanitizeErrorMessage(dirtyErr, 256);
    for (const leaked of ['192.168.1.9', 'tokSecret9999', '10.0.0.4', 'bob@corp.io', 'alice@example.com', '\r', '\n']) {
      assert.ok(!cleanDirty.includes(leaked), `sanitizeErrorMessage leaked ${JSON.stringify(leaked)} in ${cleanDirty}`);
    }

    // All canonical 90 FORBIDDEN_LOG_KEYS are recognized, redacted, and thrown
    assert.equal(FORBIDDEN_LOG_KEYS.size, 90);
    for (const key of FORBIDDEN_LOG_KEYS) {
      assert.equal(isForbiddenLogKey(key), true, `expected ${key} forbidden`);
      const out: string[] = [];
      new ZeroLogLogger({ onForbiddenKey: 'redact', sink: (l) => out.push(l) }).info('k', { [key]: 'SECRET_VAL' });
      assert.ok(!out[0]!.includes('SECRET_VAL'), `key ${key} was not redacted`);
      assert.throws(() => strictLogger.info('k', { [key]: 'x' }), ZeroLogViolationError);
    }
  });

  it('strips secrets and host/home-identifying vars in sanitizeChildEnv', () => {
    const clean = sanitizeChildEnv(
      {
        PATH: '/usr/bin:/bin',
        LANG: 'en_US.UTF-8',
        CUDA_VISIBLE_DEVICES: '0,1',
        TF_MAX_PARALLEL: '4',
        TF_ZERO_LOG: '1',
        TENSORFOLD_IPC_MODE: 'unix',
        TENSORFOLD_BIND_HOST: '127.0.0.1',
        TENSORFOLD_E2EE_PASSTHROUGH: '1',
        TENSORFOLD_BACKEND: 'mlx_tf',
        TENSORFOLD_MODEL: 'qwen3-8b',
        TENSORFOLD_SHA256: 'deadbeef',
        TF_VAR_secret: 'terraform-secret',
        TF_VAR_db_host: 'db.internal',
        TF_DB_PASS: 'db-pass-123',
        TENSORFOLD_REDIS_PASS: 'redis-pass-456',
        TF_RPC_URL: 'https://rpc.example.invalid/secret-key',
        TENSORFOLD_RPC_ENDPOINT: 'https://mainnet.example.invalid/v2/secret',
        TENSORFOLD_API_KEY: 'secret-api-key',
        TENSORFOLD_API_KEYS: 'k1,k2',
        TENSORFOLD_HMAC_KEY: 'hmac-secret',
        TENSORFOLD_BEARER_TOKENS: 't1,t2',
        TENSORFOLD_PRIVATE_KEY_PEM: '-----BEGIN PRIVATE KEY-----',
        TENSORFOLD_VOUCHER_SECRET: 'voucher-secret',
        TF_SIGNING_KEY: 'secret-signing-key',
        TF_MASTER_KEY: 'master-key-secret',
        TF_MNEMONIC: 'twelve secret words',
        TENSORFOLD_ENCRYPTION_KEY: 'enc-key',
        TF_JWT: 'eyJhbGciOiJIUzI1NiJ9',
        TF_PASSWD: 'pw123',
        TF_SEED: 'seed123',
        TF_WALLET: '0xabc',
        TF_CERT_PEM: 'cert-pem',
        TENSORFOLD_KEY_FILE: '/etc/secret.key',
        HOME: '/Users/alice',
        USER: 'alice',
        HOSTNAME: 'alice-laptop',
        SSH_AUTH_SOCK: '/tmp/ssh.sock',
        AWS_SECRET_ACCESS_KEY: 'aws-secret',
        OPENAI_API_KEY: 'sk-openai-123',
        GITHUB_TOKEN: 'ghp_123456',
        CUSTOM_FLAG: 'enabled',
      },
      ['CUSTOM_FLAG', 'TF_VAR_secret', 'TF_DB_PASS', 'TF_RPC_URL'],
    );

    assert.equal(clean.PATH, '/usr/bin:/bin');
    assert.equal(clean.CUDA_VISIBLE_DEVICES, '0,1');
    assert.equal(clean.TF_MAX_PARALLEL, '4');
    assert.equal(clean.TF_ZERO_LOG, '1');
    assert.equal(clean.TENSORFOLD_IPC_MODE, 'unix');
    assert.equal(clean.TENSORFOLD_BIND_HOST, '127.0.0.1');
    assert.equal(clean.TENSORFOLD_E2EE_PASSTHROUGH, '1');
    assert.equal(clean.TENSORFOLD_BACKEND, 'mlx_tf');
    assert.equal(clean.TENSORFOLD_MODEL, 'qwen3-8b');
    assert.equal(clean.TENSORFOLD_SHA256, 'deadbeef');
    assert.equal(clean.CUSTOM_FLAG, 'enabled');

    for (const stripped of [
      'TF_VAR_secret', 'TF_VAR_db_host', 'TF_DB_PASS', 'TENSORFOLD_REDIS_PASS',
      'TF_RPC_URL', 'TENSORFOLD_RPC_ENDPOINT',
      'TENSORFOLD_API_KEY', 'TENSORFOLD_API_KEYS', 'TENSORFOLD_HMAC_KEY', 'TENSORFOLD_BEARER_TOKENS',
      'TENSORFOLD_PRIVATE_KEY_PEM', 'TENSORFOLD_VOUCHER_SECRET', 'TF_SIGNING_KEY', 'TF_MASTER_KEY',
      'TF_MNEMONIC', 'TENSORFOLD_ENCRYPTION_KEY', 'TF_JWT', 'TF_PASSWD', 'TF_SEED', 'TF_WALLET',
      'TF_CERT_PEM', 'TENSORFOLD_KEY_FILE', 'HOME', 'USER',
      'HOSTNAME', 'SSH_AUTH_SOCK', 'AWS_SECRET_ACCESS_KEY', 'OPENAI_API_KEY', 'GITHUB_TOKEN',
    ]) {
      assert.equal(clean[stripped], undefined, `expected ${stripped} to be stripped`);
    }
  });

  it('creates null-prototype safeHeaders, rejects CRLF/proto injection, zeroizes buffers, and validates capabilities', () => {
    const hdrs = safeHeaders({ 'Content-Type': 'application/json', 'X-Trace': 'ok' });
    assert.equal(Object.getPrototypeOf(hdrs), null);
    assert.equal(hdrs['content-type'], 'application/json');
    assert.throws(() => safeHeaders({ 'X-Evil': 'a\r\nSet-Cookie: bad' }));
    assert.throws(() => safeHeaders({ 'X-Evil': 'a\x00b' }));
    assert.throws(() => safeHeaders({ 'X-Evil': 'a\x01b' }));
    assert.throws(() => safeHeaders({ 'X-Evil': 'a\tb' }));
    assert.throws(() => safeHeaders({ 'X-Evil': 'a\x1fb' }));
    assert.throws(() => safeHeaders({ 'X-Evil': 'a\x7fb' }));
    assert.throws(() => safeHeaders(JSON.parse('{"__proto__":"polluted"}') as Record<string, string>));
    assert.throws(() => safeHeaders([['__proto__', 'polluted']]));

    const secret = new Uint8Array([1, 2, 3, 4, 5]);
    const slice = secret.subarray(1, 4);
    zeroize(slice);
    assert.deepEqual(secret, new Uint8Array([1, 0, 0, 0, 5]));
    const f32 = new Float32Array([1.5, -2.25, 3.75]);
    secureZero(f32);
    assert.deepEqual(f32, new Float32Array([0, 0, 0]));
    const dvBuf = new Uint8Array([9, 8, 7, 6]);
    secureZero(new DataView(dvBuf.buffer, 1, 2));
    assert.deepEqual(dvBuf, new Uint8Array([9, 0, 0, 6]));

    // Capabilities parser is prototype-safe and fail-closed
    const capsJson = JSON.stringify({
      backend: 'cuda',
      max_parallel: 8,
      context_tokens: 65536,
      thinking_supported: true,
      session_kv_cache: true,
      confidential: true,
      execution_witness: true,
      e2e_v4: true,
      e2e_v4_key_exchange: true,
      tf_act_v1: true,
      tf_act_v1_codec: true,
      free_mem_mib: 24576,
      device: 'RTX 4090',
      version: '0.9.0',
    });
    const parsed = parseCapabilities(capsJson);
    assert.equal(parsed.backend, 'cuda');
    assert.throws(() => parseCapabilities('{"backend":"rocm"}'), CapabilitiesError);
    assert.throws(() => parseCapabilities(JSON.parse('{"__proto__":{"backend":"cuda"}}')), CapabilitiesError);
  });
});
