import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import * as net from 'node:net';
import {
  chmod,
  lstat,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rename,
  rm,
  symlink,
  unlink,
  writeFile,
} from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  UnixSocketError,
  bindPrivateUnixSocket,
  removeStaleSocket,
} from '../src/index.js';

describe('unix-socket private binding and cleanup', () => {
  it('binds an atomic 0600 Unix socket in a 0700 dir, replaces stale sockets, and cleans up safely', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-sock-'));
    await chmod(dir, 0o700);
    const sockPath = join(dir, 'svc.sock');

    const server1 = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"ok":true}');
    });
    const server2 = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"ok":2}');
    });
    try {
      await bindPrivateUnixSocket(server1, sockPath);
      const st = await lstat(sockPath);
      assert.equal(st.isSocket(), true);
      assert.equal(st.mode & 0o777, 0o600);
      assert.deepEqual(await readdir(dir), ['svc.sock']);

      const body1 = await new Promise<string>((resolve, reject) => {
        const req = http.request({ socketPath: sockPath, path: '/', agent: false }, (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        });
        req.on('error', reject);
        req.end();
      });
      assert.equal(body1, '{"ok":true}');

      // Live listening socket MUST NOT be unlinked by bindPrivateUnixSocket or removeStaleSocket
      await assert.rejects(
        () => bindPrivateUnixSocket(server2, sockPath),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket' && /active listening/i.test(e.message),
      );
      await assert.rejects(
        () => removeStaleSocket(sockPath),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket' && /active listening/i.test(e.message),
      );
      const stillAlive = await new Promise<string>((resolve, reject) => {
        const req = http.request({ socketPath: sockPath, path: '/', agent: false }, (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        });
        req.on('error', reject);
        req.end();
      });
      assert.equal(stillAlive, '{"ok":true}');

      // Closing server1 automatically unlinks its bound socketPath
      await new Promise<void>((resolve) => server1.close(() => resolve()));
      await assert.rejects(
        () => lstat(sockPath),
        (e: unknown) => (e as NodeJS.ErrnoException)?.code === 'ENOENT',
      );
      assert.deepEqual(await readdir(dir), []);

      // Simulate an orphaned stale socket left behind after a crash, then verify bindPrivateUnixSocket replaces it
      const createStaleSocket = async (targetPath: string): Promise<void> => {
        const tempPath = join(dir, `stale-${Math.random().toString(16).slice(2)}.sock`);
        const raw = net.createServer();
        await new Promise<void>((resolve, reject) => {
          raw.once('error', reject);
          raw.listen(tempPath, () => {
            raw.removeListener('error', reject);
            resolve();
          });
        });
        await rename(tempPath, targetPath);
        await new Promise<void>((resolve) => raw.close(() => resolve()));
      };

      await createStaleSocket(sockPath);
      await bindPrivateUnixSocket(server2, sockPath);
      const st2 = await lstat(sockPath);
      assert.equal(st2.isSocket(), true);
      assert.equal(st2.mode & 0o777, 0o600);

      await new Promise<void>((resolve) => server2.close(() => resolve()));
      await assert.rejects(
        () => lstat(sockPath),
        (e: unknown) => (e as NodeJS.ErrnoException)?.code === 'ENOENT',
      );

      // Fail closed when stale probe receives a non-ECONNREFUSED/ENOENT error (e.g. EACCES on 0000 socket)
      await createStaleSocket(sockPath);
      if (typeof process.getuid === 'function' && process.getuid() !== 0) {
        await chmod(sockPath, 0o000);
        await assert.rejects(
          () => removeStaleSocket(sockPath),
          (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket',
        );
        await chmod(sockPath, 0o600);
      }
      await removeStaleSocket(sockPath);
      await removeStaleSocket(sockPath); // ENOENT is a no-op
    } finally {
      if (server1.listening) await new Promise<void>((resolve) => server1.close(() => resolve()));
      if (server2.listening) await new Promise<void>((resolve) => server2.close(() => resolve()));
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('only unlinks the exact bound socket inode on close and never unlinks replacement files or sibling sockets', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'tf-sock-ino-'));
    await chmod(dir, 0o700);
    const sockPathFile = join(dir, 'replaced-file.sock');
    const sockPathSibling = join(dir, 'replaced-sibling.sock');

    const serverA = http.createServer((_req, res) => {
      res.writeHead(200);
      res.end('serverA');
    });
    const serverB = http.createServer((_req, res) => {
      res.writeHead(200);
      res.end('serverB');
    });
    const serverC = http.createServer((_req, res) => {
      res.writeHead(200);
      res.end('serverC');
    });

    try {
      // Case 1: socket path replaced by a regular file while serverA is open
      await bindPrivateUnixSocket(serverA, sockPathFile);
      await unlink(sockPathFile);
      await writeFile(sockPathFile, 'do-not-delete', { mode: 0o600 });
      await new Promise<void>((resolve) => serverA.close(() => resolve()));
      const fileStat = await lstat(sockPathFile);
      assert.equal(fileStat.isFile(), true);
      assert.equal(await readFile(sockPathFile, 'utf8'), 'do-not-delete');

      // Case 2: socket path replaced by a live sibling socket while serverB is open
      await bindPrivateUnixSocket(serverB, sockPathSibling);
      await unlink(sockPathSibling);
      await bindPrivateUnixSocket(serverC, sockPathSibling);
      const siblingStatBefore = await lstat(sockPathSibling, { bigint: true });

      await new Promise<void>((resolve) => serverB.close(() => resolve()));
      const siblingStatAfter = await lstat(sockPathSibling, { bigint: true });
      assert.equal(siblingStatAfter.isSocket(), true);
      assert.equal(siblingStatAfter.dev, siblingStatBefore.dev);
      assert.equal(siblingStatAfter.ino, siblingStatBefore.ino);

      const siblingBody = await new Promise<string>((resolve, reject) => {
        const req = http.request({ socketPath: sockPathSibling, path: '/', agent: false }, (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        });
        req.on('error', reject);
        req.end();
      });
      assert.equal(siblingBody, 'serverC');

      // Closing serverC unlinks its own exact socket inode cleanly
      await new Promise<void>((resolve) => serverC.close(() => resolve()));
      await assert.rejects(
        () => lstat(sockPathSibling),
        (e: unknown) => (e as NodeJS.ErrnoException)?.code === 'ENOENT',
      );
    } finally {
      if (serverA.listening) await new Promise<void>((resolve) => serverA.close(() => resolve()));
      if (serverB.listening) await new Promise<void>((resolve) => serverB.close(() => resolve()));
      if (serverC.listening) await new Promise<void>((resolve) => serverC.close(() => resolve()));
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('rejects symlink parents, non-0700 parents, missing parents, and refuses to overwrite non-sockets', async () => {
    const base = await mkdtemp(join(tmpdir(), 'tf-sock-bad-'));
    const realDir = join(base, 'real');
    const linkDir = join(base, 'link');
    const wideDir = join(base, 'wide');
    const privateDir = join(base, 'priv');
    await mkdir(realDir, { mode: 0o700 });
    await chmod(realDir, 0o700);
    await symlink(realDir, linkDir);
    await mkdir(wideDir, { mode: 0o755 });
    await chmod(wideDir, 0o755);
    await mkdir(privateDir, { mode: 0o700 });
    await chmod(privateDir, 0o700);
    const regularFile = join(privateDir, 'file.txt');
    await writeFile(regularFile, 'preserve-me', { mode: 0o600 });

    const server = http.createServer();
    try {
      await assert.rejects(
        () => bindPrivateUnixSocket(server, ''),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'InvalidConfig',
      );
      await assert.rejects(
        () => bindPrivateUnixSocket(server, join(base, 'missing', 's.sock')),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'InvalidConfig',
      );
      await assert.rejects(
        () => bindPrivateUnixSocket(server, join(linkDir, 's.sock')),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket',
      );
      await assert.rejects(
        () => removeStaleSocket(join(linkDir, 's.sock')),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket',
      );
      await assert.rejects(
        () => bindPrivateUnixSocket(server, join(wideDir, 's.sock')),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket',
      );
      await assert.rejects(
        () => bindPrivateUnixSocket(server, regularFile),
        (e: unknown) => e instanceof UnixSocketError && e.code === 'UnsafeSocket',
      );
      // Regular file MUST remain untouched after both bindPrivateUnixSocket failure and removeStaleSocket
      await removeStaleSocket(regularFile);
      const stillThere = await lstat(regularFile);
      assert.equal(stillThere.isFile(), true);
    } finally {
      if (server.listening) await new Promise<void>((resolve) => server.close(() => resolve()));
      await rm(base, { recursive: true, force: true });
    }
  });
});
