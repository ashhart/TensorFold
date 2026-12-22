#!/usr/bin/env node
import { constants as fsConstants, realpathSync } from 'node:fs';
import { lstat, open } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { ZeroLogLogger, sanitizeErrorMessage, zeroize } from '@tensorfold/core';
import { ServeConfigError, parseJsonStrict, parseServeConfig, type ServeConfig } from './config.js';
import { formatOperatorPreflightNotice } from './preflight.js';
import { TensorFoldServe } from './server.js';

export interface ParsedCliArgs {
  readonly configPath?: string;
  readonly quiet: boolean;
  readonly help: boolean;
}

const MAX_CONFIG_BYTES = 1024 * 1024;
const MAX_KEY_FILE_BYTES = 64 * 1024;
const NOFOLLOW_FLAG = typeof fsConstants.O_NOFOLLOW === 'number' ? fsConstants.O_NOFOLLOW : 0;

export function isDirectCliExecution(
  argv1: string | undefined = process.argv[1],
  moduleUrl: string = import.meta.url,
): boolean {
  if (!argv1) return false;
  try {
    return realpathSync(argv1) === realpathSync(fileURLToPath(moduleUrl));
  } catch {
    return false;
  }
}

async function readBoundedRegularFile(filePath: string, maxBytes: number, label: string): Promise<Buffer> {
  const lst = await lstat(filePath);
  if (lst.isSymbolicLink() || !lst.isFile()) {
    throw new ServeConfigError('InvalidConfig', `${label} must be a regular file (symlinks forbidden)`);
  }
  const fh = await open(filePath, fsConstants.O_RDONLY | NOFOLLOW_FLAG);
  const chunks: Buffer[] = [];
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new ServeConfigError('InvalidConfig', `${label} must be a regular file`);
    }
    if (st.size === 0 || st.size > maxBytes) {
      throw new ServeConfigError('InvalidConfig', `${label} is empty or exceeds ${maxBytes} byte limit`);
    }
    let total = 0;
    const scratch = Buffer.alloc(Math.min(65_536, maxBytes + 1));
    try {
      while (true) {
        const remaining = maxBytes + 1 - total;
        const { bytesRead } = await fh.read(scratch, 0, Math.min(scratch.byteLength, remaining), null);
        if (bytesRead === 0) break;
        total += bytesRead;
        if (total > maxBytes) {
          throw new ServeConfigError('InvalidConfig', `${label} exceeds ${maxBytes} byte limit`);
        }
        chunks.push(Buffer.from(scratch.subarray(0, bytesRead)));
      }
    } finally {
      zeroize(scratch);
    }
    if (total === 0) throw new ServeConfigError('InvalidConfig', `${label} is empty`);
    const out = Buffer.concat(chunks, total);
    for (const c of chunks) zeroize(c);
    return out;
  } catch (err) {
    for (const c of chunks) zeroize(c);
    throw err;
  } finally {
    await fh.close().catch(() => {});
  }
}

function parseEnvBool(raw: string, name: string): boolean {
  const norm = raw.trim().toLowerCase();
  if (norm === '1' || norm === 'true' || norm === 'yes' || norm === 'on') return true;
  if (norm === '0' || norm === 'false' || norm === 'no' || norm === 'off') return false;
  throw new ServeConfigError('InvalidConfig', `Invalid boolean value for ${name}`, name);
}

export function parseCliArgs(argv: readonly string[], env: NodeJS.ProcessEnv = process.env): ParsedCliArgs {
  let configPath = env.TENSORFOLD_SERVE_CONFIG;
  let quiet = false;
  let help = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--help' || arg === '-h') {
      help = true;
    } else if (arg === '--quiet' || arg === '-q') {
      quiet = true;
    } else if (arg === '--config' || arg === '-c') {
      const next = argv[++i];
      if (!next) throw new Error('--config requires a file path');
      configPath = next;
    } else if (arg.startsWith('--config=')) {
      configPath = arg.slice('--config='.length);
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }
  return { configPath, quiet, help };
}

export async function loadServeConfigFile(
  configPath: string,
  env: NodeJS.ProcessEnv = process.env,
): Promise<ServeConfig> {
  const buf = await readBoundedRegularFile(configPath, MAX_CONFIG_BYTES, 'Configuration file');
  let parsed: unknown;
  try {
    parsed = parseJsonStrict(buf.toString('utf8'), 'serve config file');
  } finally {
    zeroize(buf);
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new ServeConfigError('InvalidConfig', 'Configuration file must contain a JSON object');
  }
  const obj: Record<string, unknown> = { ...(parsed as Record<string, unknown>) };
  if (typeof env.TENSORFOLD_BIND_HOST === 'string' && env.TENSORFOLD_BIND_HOST.trim().length > 0) {
    obj.host = env.TENSORFOLD_BIND_HOST.trim();
  }
  if (typeof env.TENSORFOLD_BIND_PORT === 'string' && env.TENSORFOLD_BIND_PORT.trim().length > 0) {
    const portStr = env.TENSORFOLD_BIND_PORT.trim();
    if (!/^\d+$/.test(portStr)) {
      throw new ServeConfigError('InvalidBind', 'TENSORFOLD_BIND_PORT must be an integer', 'port');
    }
    obj.port = Number(portStr);
  }
  if (typeof env.TENSORFOLD_ZERO_LOG === 'string' && env.TENSORFOLD_ZERO_LOG.trim().length > 0) {
    obj.zeroLog = parseEnvBool(env.TENSORFOLD_ZERO_LOG, 'TENSORFOLD_ZERO_LOG');
  }
  if (typeof env.TENSORFOLD_E2EE_PASSTHROUGH === 'string' && env.TENSORFOLD_E2EE_PASSTHROUGH.trim().length > 0) {
    obj.e2ePassThrough = parseEnvBool(env.TENSORFOLD_E2EE_PASSTHROUGH, 'TENSORFOLD_E2EE_PASSTHROUGH');
  }
  const envKeys: string[] = [];
  if (typeof env.TENSORFOLD_API_KEY === 'string' && env.TENSORFOLD_API_KEY.length > 0) {
    envKeys.push(env.TENSORFOLD_API_KEY.trim());
  }
  if (typeof env.TENSORFOLD_API_KEY_FILE === 'string' && env.TENSORFOLD_API_KEY_FILE.trim().length > 0) {
    const keyBuf = await readBoundedRegularFile(env.TENSORFOLD_API_KEY_FILE.trim(), MAX_KEY_FILE_BYTES, 'API key file');
    try {
      envKeys.push(keyBuf.toString('utf8').trim());
    } finally {
      zeroize(keyBuf);
    }
  }
  if (envKeys.length > 0) {
    const existingAuth =
      obj.auth !== null && typeof obj.auth === 'object' && !Array.isArray(obj.auth)
        ? { ...(obj.auth as Record<string, unknown>) }
        : {};
    const existingKeys = Array.isArray(existingAuth.bearerKeys) ? existingAuth.bearerKeys : [];
    existingAuth.bearerKeys = [...existingKeys, ...envKeys];
    obj.auth = existingAuth;
  }
  return parseServeConfig(obj);
}

function usage(): string {
  return [
    'Usage: tensorfold-serve --config <path> [--quiet] [--help]',
    'Environment: TENSORFOLD_SERVE_CONFIG, TENSORFOLD_BIND_HOST, TENSORFOLD_BIND_PORT, TENSORFOLD_ZERO_LOG, TENSORFOLD_E2EE_PASSTHROUGH, TENSORFOLD_API_KEY, TENSORFOLD_API_KEY_FILE',
  ].join('\n');
}

export async function runCli(
  argv: readonly string[] = process.argv.slice(2),
  env: NodeJS.ProcessEnv = process.env,
): Promise<TensorFoldServe | null> {
  const args = parseCliArgs(argv, env);
  if (args.help) {
    process.stderr.write(`${usage()}\n`);
    return null;
  }
  if (!args.configPath) {
    throw new Error('Missing --config <path> or TENSORFOLD_SERVE_CONFIG');
  }
  const config = await loadServeConfigFile(args.configPath, env);
  if (!args.quiet) {
    process.stderr.write(`${formatOperatorPreflightNotice(config)}\n`);
  }
  const logger = new ZeroLogLogger({ service: 'tensorfold-serve', onForbiddenKey: 'redact' });
  const serve = new TensorFoldServe({ config, logger });
  await serve.start();

  let stopping = false;
  const shutdown = (signalName: string): void => {
    if (stopping) return;
    stopping = true;
    logger.info('signal_received', { signal: signalName });
    void serve.stop().then(
      () => process.exit(0),
      () => process.exit(1),
    );
  };
  process.once('SIGINT', () => shutdown('SIGINT'));
  process.once('SIGTERM', () => shutdown('SIGTERM'));
  return serve;
}

if (isDirectCliExecution()) {
  runCli().catch((err) => {
    process.stderr.write(`tensorfold-serve: FATAL: ${sanitizeErrorMessage(err, 160)}\n`);
    process.exit(1);
  });
}
