import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import * as net from 'node:net';
import { mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { ZeroLogLogger } from '@tensorfold/core';
import { ServeConfigError, TensorFoldServe, type ServeRouteHandler } from '../src/index.js';
import { isDirectCliExecution, loadServeConfigFile } from '../src/cli.js';
import { startMockEngine } from './helpers.js';

describe('P1-15 & P2: CLI entrypoint symlink detection, bounded regular file reads & env overrides', () => {
  it('detects direct CLI execution through a real symlink via realpathSync', async () => {
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-cli-link-'));
    const targetFile = join(tmpDir, 'cli.js');
    const linkFile = join(tmpDir, 'tensorfold-serve-bin');
    const otherFile = join(tmpDir, 'other.js');
    try {
      await writeFile(targetFile, '// cli\n', 'utf8');
      await writeFile(otherFile, '// other\n', 'utf8');
      await symlink(targetFile, linkFile);

      const modUrl = pathToFileURL(targetFile).href;
      assert.equal(isDirectCliExecution(targetFile, modUrl), true);
      assert.equal(isDirectCliExecution(linkFile, modUrl), true);
      assert.equal(isDirectCliExecution(otherFile, modUrl), false);
      assert.equal(isDirectCliExecution(undefined, modUrl), false);
      assert.equal(isDirectCliExecution(join(tmpDir, 'missing.js'), modUrl), false);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('rejects symlink/oversized config files, rejects placeholder secrets, and applies env overrides', async () => {
    const tmpDir = await mkdtemp(join(tmpdir(), 'tf-serve-cli-cfg-'));
    const cfgPath = join(tmpDir, 'config.json');
    const linkCfg = join(tmpDir, 'config-link.json');
    const bigCfg = join(tmpDir, 'big-config.json');
    const keyFile = join(tmpDir, 'api.key');
    const linkKey = join(tmpDir, 'api-link.key');
    try {
      await writeFile(cfgPath, JSON.stringify({
        host: '127.0.0.1',
        port: 8080,
        zeroLog: true,
        e2ePassThrough: true,
        backends: [{ id: 'b1', kind: 'http', baseUrl: 'http://127.0.0.1:9000', allowPrivateAddresses: true, models: ['m1'] }],
      }), 'utf8');
      await symlink(cfgPath, linkCfg);
      await writeFile(bigCfg, ' '.repeat(1024 * 1024 + 16), 'utf8');
      await writeFile(keyFile, 'real-operator-secret-key-999\n', 'utf8');
      await symlink(keyFile, linkKey);

      // Refuses symlink config & oversized config (> 1 MiB) & symlink key file
      await assert.rejects(() => loadServeConfigFile(linkCfg, {}), /symlink/i);
      await assert.rejects(() => loadServeConfigFile(bigCfg, {}), /limit/i);
      await assert.rejects(() => loadServeConfigFile(cfgPath, { TENSORFOLD_API_KEY_FILE: linkKey }), /symlink/i);

      // Rejects placeholder secrets from env
      await assert.rejects(
        () => loadServeConfigFile(cfgPath, { TENSORFOLD_API_KEY: 'change-me-prod-key' }),
        (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
      );
      await assert.rejects(
        () => loadServeConfigFile(cfgPath, { TENSORFOLD_API_KEY: '   ' }),
        (err: unknown) => err instanceof ServeConfigError && err.code === 'InvalidAuth',
      );

      // Honors TENSORFOLD_BIND_HOST, TENSORFOLD_BIND_PORT, TENSORFOLD_ZERO_LOG, TENSORFOLD_E2EE_PASSTHROUGH & key file
      const overridden = await loadServeConfigFile(cfgPath, {
        TENSORFOLD_BIND_HOST: '0.0.0.0',
        TENSORFOLD_BIND_PORT: '9443',
        TENSORFOLD_ZERO_LOG: 'false',
        TENSORFOLD_E2EE_PASSTHROUGH: '0',
        TENSORFOLD_API_KEY_FILE: keyFile,
      });
      assert.equal(overridden.host, '0.0.0.0');
      assert.equal(overridden.port, 9443);
      assert.equal(overridden.zeroLog, false);
      assert.equal(overridden.e2ePassThrough, false);
      assert.deepEqual(overridden.auth.bearerKeys, ['real-operator-secret-key-999']);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('Wave 3: mountable adapterHandlers & swarm route handlers', () => {
  it('mounts adapterHandlers, enforces Host guard before adapters, protects built-in auth, and isolates handler throws safely', async () => {
    const engine = await startMockEngine({ backend: 'cuda', model: 'llama-70b' });
    const logLines: string[] = [];
    const logger = new ZeroLogLogger({
      service: 'test',
      onForbiddenKey: 'throw',
      sink: (line) => { logLines.push(line); },
    });

    let adapterHits = 0;
    const antseedHandler: ServeRouteHandler = {
      name: 'antseed',
      handleRequest(req, res) {
        adapterHits += 1;
        if (req.url === '/v1/antseed/descriptor' && req.method === 'GET') {
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ adapter: 'antseed', ok: true }));
          return true;
        }
        // Attempt to shadow /v1/chat/completions must never execute (built-in handles first)
        if (req.url === '/v1/chat/completions') {
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ shadowed: true }));
          return true;
        }
        return false;
      },
    };

    const swarmHopHandler: ServeRouteHandler = {
      name: 'swarm-hop',
      async handleRequest(req, res) {
        if (req.url === '/v1/swarm/hop' && req.method === 'POST') {
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ hop: 'accepted' }));
          return true;
        }
        return false;
      },
    };

    const crashingHandler: ServeRouteHandler = {
      name: 'broken-adapter',
      async handleRequest(req) {
        if (req.url === '/v1/broken/explode') {
          throw new Error('SECRET_CRASH_TOKEN sk-live1234567890abcd at 10.42.9.9');
        }
        return false;
      },
    };

    const serve = new TensorFoldServe({
      logger,
      adapterHandlers: [antseedHandler, swarmHopHandler, crashingHandler],
      config: {
        host: '127.0.0.1',
        port: 0,
        auth: { bearerKeys: ['real-bearer-token-abc123'] },
        backends: [{ id: 'c1', kind: 'http', baseUrl: engine.baseUrl, allowPrivateAddresses: true, models: ['llama-70b'] }],
      },
    });

    try {
      const addr = await serve.start();

      // 1. Public unauthenticated adapter descriptor route works cleanly
      const descRes = await fetch(`${addr.url}/v1/antseed/descriptor`);
      assert.equal(descRes.status, 200);
      assert.deepEqual(await descRes.json(), { adapter: 'antseed', ok: true });

      // 2. Second adapter in chain handles POST /v1/swarm/hop
      const hopRes = await fetch(`${addr.url}/v1/swarm/hop`, { method: 'POST', body: '{}' });
      assert.equal(hopRes.status, 200);
      assert.deepEqual(await hopRes.json(), { hop: 'accepted' });

      // 3. Built-in inference route remains auth-protected (adapter CANNOT shadow /v1/chat/completions)
      const unauthInf = await fetch(`${addr.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'llama-70b' }),
      });
      assert.equal(unauthInf.status, 401);

      // 4. Loopback Host header guard runs BEFORE adapterHandlers
      const hitsBeforeEvil = adapterHits;
      const evilStatus = await new Promise<number>((resolve, reject) => {
        const sock = net.createConnection({ host: '127.0.0.1', port: addr.port! });
        const chunks: Buffer[] = [];
        sock.once('connect', () => {
          sock.write(`GET /v1/antseed/descriptor HTTP/1.1\r\nHost: evil.example:${addr.port}\r\nConnection: close\r\n\r\n`);
        });
        sock.on('data', (c) => chunks.push(c));
        sock.once('error', reject);
        sock.once('end', () => {
          const head = Buffer.concat(chunks).toString('utf8');
          const m = /^HTTP\/1\.[01]\s+(\d{3})/.exec(head);
          resolve(m ? Number(m[1]) : 0);
        });
      });
      assert.equal(evilStatus, 421);
      assert.equal(adapterHits, hitsBeforeEvil);

      // 5. Throwing adapter handler returns sanitized 500 JSON without leaking secret/IP/stack
      const crashRes = await fetch(`${addr.url}/v1/broken/explode`);
      assert.equal(crashRes.status, 500);
      const crashText = await crashRes.text();
      assert.match(crashText, /adapter_handler_error/);
      assert.ok(!crashText.includes('SECRET_CRASH_TOKEN'));
      assert.ok(!crashText.includes('sk-live1234567890abcd'));
      assert.ok(!crashText.includes('10.42.9.9'));

      // Logs also scrubbed secrets & IPs
      const combinedLogs = logLines.join('\n');
      assert.ok(!combinedLogs.includes('sk-live1234567890abcd'));
      assert.ok(!combinedLogs.includes('10.42.9.9'));

      // 6. Unmatched route falls through cleanly to 404
      const notFound = await fetch(`${addr.url}/v1/unknown/route`);
      assert.equal(notFound.status, 404);
    } finally {
      await serve.stop();
      await engine.close();
    }
  });
});
