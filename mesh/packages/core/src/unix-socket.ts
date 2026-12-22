import { lstatSync, unlinkSync } from 'node:fs';
import { chmod, lstat, mkdtemp, rename, rm, unlink } from 'node:fs/promises';
import type * as http from 'node:http';
import * as net from 'node:net';
import { dirname, join } from 'node:path';

export type UnixSocketErrorCode = 'InvalidConfig' | 'UnsafeSocket';

const SOCKET_PROBE_TIMEOUT_MS = 250;

export class UnixSocketError extends Error {
  readonly code: UnixSocketErrorCode;
  constructor(code: UnixSocketErrorCode, message: string) {
    super(message);
    this.name = 'UnixSocketError';
    this.code = code;
  }
}

function assertSocketNotLive(socketPath: string): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let settled = false;
    let sock: net.Socket | undefined;
    const finish = (err?: Error): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      sock?.destroy();
      if (err) reject(err);
      else resolve();
    };
    const timer = setTimeout(() => {
      finish(new UnixSocketError('UnsafeSocket', 'Timed out probing existing Unix socket'));
    }, SOCKET_PROBE_TIMEOUT_MS);
    timer.unref?.();
    try {
      sock = net.createConnection({ path: socketPath });
    } catch {
      finish(new UnixSocketError('UnsafeSocket', 'Unable to probe existing Unix socket'));
      return;
    }
    sock.once('connect', () => {
      finish(new UnixSocketError('UnsafeSocket', 'Refusing to unlink active listening Unix socket'));
    });
    sock.on('error', (err: NodeJS.ErrnoException) => {
      if (err.code === 'ECONNREFUSED' || err.code === 'ENOENT') {
        finish();
        return;
      }
      finish(new UnixSocketError('UnsafeSocket', `Unable to verify Unix socket is stale (${err.code ?? 'error'})`));
    });
    sock.once('close', () => {
      finish(new UnixSocketError('UnsafeSocket', 'Unix socket probe closed unexpectedly'));
    });
  });
}

export async function removeStaleSocket(socketPath: string): Promise<void> {
  try {
    const parentStat = await lstat(dirname(socketPath));
    if (parentStat.isSymbolicLink() || !parentStat.isDirectory()) {
      throw new UnixSocketError('UnsafeSocket', 'Unix socket parent must be a real directory (symlinks forbidden)');
    }
    const st = await lstat(socketPath);
    if (!st.isSocket()) return;
    if (typeof process.getuid === 'function' && st.uid !== process.getuid()) return;
    await assertSocketNotLive(socketPath);
    await unlink(socketPath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err;
  }
}

function listenUnixSocket(server: http.Server, socketPath: string): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(socketPath, () => {
      server.removeListener('error', reject);
      resolve();
    });
  });
}

async function closeServerQuietly(server: http.Server): Promise<void> {
  if (!server.listening) return;
  await new Promise<void>((resolve) => server.close(() => resolve()));
}

function cleanupBoundSocket(
  parentDir: string,
  socketPath: string,
  boundDev: bigint,
  boundIno: bigint,
): void {
  try {
    const parentStat = lstatSync(parentDir);
    if (parentStat.isSymbolicLink() || !parentStat.isDirectory()) return;
    const curStat = lstatSync(socketPath, { bigint: true });
    if (!curStat.isSocket() || curStat.dev !== boundDev || curStat.ino !== boundIno) return;
    unlinkSync(socketPath);
  } catch {
    // Best-effort cleanup on close (e.g. already unlinked)
  }
}

export async function bindPrivateUnixSocket(server: http.Server, socketPath: string): Promise<void> {
  if (typeof socketPath !== 'string' || socketPath.length === 0 || socketPath.includes('\0')) {
    throw new UnixSocketError('InvalidConfig', 'Unix socket path must be a non-empty string without NUL bytes');
  }
  const parentDir = dirname(socketPath);
  let parentStat;
  try {
    parentStat = await lstat(parentDir);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') {
      throw new UnixSocketError('InvalidConfig', 'Unix socket parent directory does not exist');
    }
    throw err;
  }
  if (parentStat.isSymbolicLink()) {
    throw new UnixSocketError('UnsafeSocket', 'Unix socket parent must be a real directory (symlinks forbidden)');
  }
  if (!parentStat.isDirectory()) {
    throw new UnixSocketError('InvalidConfig', 'Unix socket parent must be a directory');
  }
  const uid = typeof process.getuid === 'function' ? process.getuid() : undefined;
  if ((parentStat.mode & 0o077) !== 0 || (uid !== undefined && parentStat.uid !== uid)) {
    throw new UnixSocketError('UnsafeSocket', 'Unix socket parent directory must be owner-only (0700)');
  }

  try {
    const existing = await lstat(socketPath);
    if (!existing.isSocket()) {
      throw new UnixSocketError('UnsafeSocket', 'Refusing to overwrite non-socket path');
    }
    if (uid !== undefined && existing.uid !== uid) {
      throw new UnixSocketError('UnsafeSocket', 'Refusing to replace Unix socket owned by another user');
    }
    await assertSocketNotLive(socketPath);
    await unlink(socketPath);
  } catch (err) {
    if (err instanceof UnixSocketError) throw err;
    if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err;
  }

  const stageDir = await mkdtemp(join(parentDir, '.t-'));
  const tempSock = join(stageDir, 's');
  let placedAtTarget = false;
  let stagedIdentity: { dev: bigint; ino: bigint } | undefined;
  try {
    await chmod(stageDir, 0o700);
    await listenUnixSocket(server, tempSock);
    await chmod(tempSock, 0o600);
    const stagedStat = await lstat(tempSock, { bigint: true });
    stagedIdentity = { dev: stagedStat.dev, ino: stagedStat.ino };
    await rename(tempSock, socketPath);
    placedAtTarget = true;

    const sockStat = await lstat(socketPath, { bigint: true });
    if (
      !sockStat.isSocket() ||
      sockStat.dev !== stagedStat.dev ||
      sockStat.ino !== stagedStat.ino ||
      (sockStat.mode & 0o777n) !== 0o600n ||
      (uid !== undefined && sockStat.uid !== BigInt(uid))
    ) {
      throw new UnixSocketError('UnsafeSocket', 'Unix socket failed owner-only 0600 verification');
    }
    const { dev: boundDev, ino: boundIno } = sockStat;
    if (server.listening) {
      server.once('close', () => {
        cleanupBoundSocket(parentDir, socketPath, boundDev, boundIno);
      });
    } else {
      cleanupBoundSocket(parentDir, socketPath, boundDev, boundIno);
    }
  } catch (err) {
    await closeServerQuietly(server);
    if (placedAtTarget && stagedIdentity) {
      cleanupBoundSocket(parentDir, socketPath, stagedIdentity.dev, stagedIdentity.ino);
    }
    throw err;
  } finally {
    await rm(stageDir, { recursive: true, force: true }).catch(() => {});
  }
}
