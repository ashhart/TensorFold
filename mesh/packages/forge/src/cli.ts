#!/usr/bin/env node
import { realpathSync } from 'node:fs';
import { arch, platform, totalmem } from 'node:os';
import { fileURLToPath } from 'node:url';
import {
  isForbiddenLogKey,
  sanitizeChildEnv,
  sanitizeErrorMessage,
} from '@tensorfold/core';
import { runServeCoordinatorCli, runServeRelayCli, runWorkerCli } from './cli-daemons.js';
import { inspectArtifactFile, loadBoundedJsonConfig, validateServeCoordinatorConfig, type ServeCoordinatorConfig } from './cli-io.js';
import { parseForgeMagnet } from './manifest.js';
import { FORGE_BACKENDS, ForgeError } from './types.js';

export { loadBoundedJsonConfig, validateServeCoordinatorConfig, type ServeCoordinatorConfig };

export interface ForgePreflightCheck {
  readonly id: string;
  readonly status: 'ok' | 'advisory' | 'warning';
  readonly detail: string;
}

export interface ForgePreflightReport {
  readonly cli: 'antseed-forge';
  readonly schemaVersion: 1;
  readonly platform: string;
  readonly arch: string;
  readonly totalMemMib: number;
  readonly supportedBackends: readonly string[];
  readonly sanitizedEnvKeys: readonly string[];
  readonly privacyBoundary: string;
  readonly checks: readonly ForgePreflightCheck[];
}

export interface ForgeCliResult {
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
}

export interface ForgeCliRunOptions {
  readonly signal?: AbortSignal;
  readonly onReady?: (descriptor: Record<string, unknown>) => void;
}

const PRIVACY_BOUNDARY =
  'Software zero-log flags, RAM tmpfs, RLIMIT_CORE=0, 0600 Unix sockets, and 2-hop oblivious relays protect disk and network metadata; only hardware Confidential Computing TEEs (NVIDIA CC-On with SEV-SNP/TDX) encrypt active host/GPU memory against a privileged host.';

const CLI_SENSITIVE_ENV_RE =
  /^(?:TF_VAR_|TF_CLI_|TF_DATA_DIR|TF_PLUGIN_|TF_TOKEN_)|(?:WALLET|MNEMONIC|SEED|RPC|PRIVATE|SECRET|KEY|TOKEN|AUTH|PASS|CRED|COOKIE|SIGN|PAYOUT|ADDRESS|ACCOUNT|VAULT)/i;

const ANSI_ESCAPE_RE = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g;

function sanitizeCliToken(raw: string, maxLen = 64): string {
  return raw.replace(ANSI_ESCAPE_RE, '').replace(/[\x00-\x1f\x7f-\x9f]/g, '').slice(0, maxLen);
}

function assertZeroForbiddenKeys(obj: unknown): void {
  if (obj === null || typeof obj !== 'object') return;
  if (Array.isArray(obj)) {
    for (const item of obj) assertZeroForbiddenKeys(item);
    return;
  }
  for (const [k, v] of Object.entries(obj)) {
    if (isForbiddenLogKey(k)) {
      throw new ForgeError('InvalidInput', `CLI output attempted to emit forbidden key: ${k}`);
    }
    assertZeroForbiddenKeys(v);
  }
}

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

export function buildForgePreflightChecklist(
  env: NodeJS.ProcessEnv | Record<string, string | undefined> = process.env,
): ForgePreflightReport {
  const rawSafeEnv = sanitizeChildEnv(env, [
    'RLIMIT_CORE', 'HF_HUB_DISABLE_TELEMETRY', 'DO_NOT_TRACK', 'CUDA_CACHE_DISABLE', 'MESA_SHADER_CACHE_DISABLE',
  ]);
  const safeEnv = Object.create(null) as Record<string, string>;
  for (const [k, v] of Object.entries(rawSafeEnv)) {
    if (!CLI_SENSITIVE_ENV_RE.test(k)) safeEnv[k] = v;
  }
  const rlimitCoreZero = safeEnv.RLIMIT_CORE === '0';
  const zeroLogOn = safeEnv.TF_ZERO_LOG === '1' || safeEnv.TENSORFOLD_ZERO_LOG === '1';
  const telemetryDisabled = safeEnv.HF_HUB_DISABLE_TELEMETRY === '1' && safeEnv.DO_NOT_TRACK === '1';
  const mesaDisabled = safeEnv.MESA_SHADER_CACHE_DISABLE === '1' || safeEnv.MESA_SHADER_CACHE_DISABLE === 'true';
  const gpuCacheDisabled = safeEnv.CUDA_CACHE_DISABLE === '1' || mesaDisabled;

  const checks: ForgePreflightCheck[] = [
    {
      id: 'rlimit_core_zero',
      status: rlimitCoreZero ? 'ok' : 'warning',
      detail: rlimitCoreZero
        ? 'RLIMIT_CORE=0 env marker is set (advisory only: Node.js cannot verify kernel rlimits from env—confirm shell `ulimit -c 0` or container `ulimits.core: 0`).'
        : 'RLIMIT_CORE=0 env marker is unset; enforce shell `ulimit -c 0` and container `ulimits.core: 0` (Node.js cannot verify kernel rlimits from env alone).',
    },
    {
      id: 'zero_log_env',
      status: zeroLogOn ? 'ok' : 'advisory',
      detail: zeroLogOn
        ? 'Zero-log environment flag is active (`TF_ZERO_LOG=1` / `TENSORFOLD_ZERO_LOG=1`).'
        : 'Set `TF_ZERO_LOG=1` and launch TensorFold with `--no-request-log --no-journal --no-saved-conversations --no-vision-urls`.',
    },
    {
      id: 'telemetry_and_caches',
      status: telemetryDisabled && gpuCacheDisabled ? 'ok' : 'advisory',
      detail: 'Set `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, `CUDA_CACHE_DISABLE=1`, and `MESA_SHADER_CACHE_DISABLE=1` (or `true`) to suppress disk writes.',
    },
    {
      id: 'ipc_socket_permissions',
      status: 'advisory',
      detail: 'Use owner-only `0600` Unix domain sockets inside a `0700` RAM-backed directory (`umask 077`) for local engine IPC.',
    },
    {
      id: 'oblivious_relay_and_sybil',
      status: 'advisory',
      detail: 'Route remote coordinator traffic through a 2-hop oblivious relay and authenticate with Hashcash PoW or RSA-2048 blind vouchers instead of IP allowlists.',
    },
  ];
  const report: ForgePreflightReport = {
    cli: 'antseed-forge',
    schemaVersion: 1,
    platform: platform(),
    arch: arch(),
    totalMemMib: Math.floor(totalmem() / (1024 * 1024)),
    supportedBackends: [...FORGE_BACKENDS],
    sanitizedEnvKeys: Object.keys(safeEnv).sort(),
    privacyBoundary: PRIVACY_BOUNDARY,
    checks,
  };
  assertZeroForbiddenKeys(report);
  return report;
}

function usage(): string {
  return [
    'Usage: antseed-forge <command> [args]',
    'Commands:',
    '  preflight                               Print anonymous hardware/security readiness checklist JSON',
    '  verify-magnet <uri>                     Parse and validate an antseed://forge/<hash> magnet URI',
    '  inspect-artifact <file> [--show-payout] Unpack and verify a TF-FORGE/v1 binary artifact file',
    '  serve-coordinator [options]             Run the Forge coordinator HTTP/Unix server daemon',
    '  serve-relay --hop <1|2> [options]       Run an ephemeral X25519 Hop-1 or Hop-2 oblivious relay',
    '  run-worker [options]                    Run a Forge worker daemon against a coordinator',
    '    (relay options: --hop1-url, --hop1-pubkey, --hop2-pubkey, --hop2-target-url)',
  ].join('\n');
}

export async function runForgeCli(
  argv: readonly string[] = process.argv.slice(2),
  env: NodeJS.ProcessEnv | Record<string, string | undefined> = process.env,
  options: ForgeCliRunOptions = {},
): Promise<ForgeCliResult> {
  const cmd = argv[0];
  if (!cmd || cmd === '--help' || cmd === '-h') return { exitCode: 0, stdout: `${usage()}\n`, stderr: '' };
  try {
    if (cmd === 'preflight') {
      return { exitCode: 0, stdout: `${JSON.stringify(buildForgePreflightChecklist(env), null, 2)}\n`, stderr: '' };
    }
    if (cmd === 'verify-magnet') {
      const uri = argv[1];
      if (!uri) return { exitCode: 1, stdout: '', stderr: 'antseed-forge: missing <uri>\n' };
      const out = { valid: true, ...parseForgeMagnet(uri) };
      assertZeroForbiddenKeys(out);
      return { exitCode: 0, stdout: `${JSON.stringify(out, null, 2)}\n`, stderr: '' };
    }
    if (cmd === 'inspect-artifact') {
      let filePath: string | undefined;
      let showPayout = false;
      for (let i = 1; i < argv.length; i++) {
        const arg = argv[i]!;
        if (arg === '--show-payout') showPayout = true;
        else if (arg.startsWith('-')) return { exitCode: 1, stdout: '', stderr: `antseed-forge: unknown option ${sanitizeCliToken(arg)}\n` };
        else if (filePath === undefined) filePath = arg;
        else return { exitCode: 1, stdout: '', stderr: 'antseed-forge: unexpected extra argument\n' };
      }
      if (!filePath) return { exitCode: 1, stdout: '', stderr: 'antseed-forge: missing <file>\n' };
      const summary = await inspectArtifactFile(filePath, showPayout, assertZeroForbiddenKeys);
      return { exitCode: 0, stdout: `${JSON.stringify(summary, null, 2)}\n`, stderr: '' };
    }
    const daemonOpts = { signal: options.signal, onReady: options.onReady, assertSafeOutput: assertZeroForbiddenKeys };
    if (cmd === 'serve-coordinator') {
      const desc = await runServeCoordinatorCli(argv.slice(1), daemonOpts);
      return { exitCode: 0, stdout: options.onReady ? '' : `${JSON.stringify(desc, null, 2)}\n`, stderr: '' };
    }
    if (cmd === 'serve-relay') {
      const desc = await runServeRelayCli(argv.slice(1), daemonOpts);
      return { exitCode: 0, stdout: options.onReady ? '' : `${JSON.stringify(desc, null, 2)}\n`, stderr: '' };
    }
    if (cmd === 'run-worker') {
      const desc = await runWorkerCli(argv.slice(1), daemonOpts);
      return { exitCode: 0, stdout: options.onReady ? '' : `${JSON.stringify(desc, null, 2)}\n`, stderr: '' };
    }
    return { exitCode: 1, stdout: '', stderr: `antseed-forge: unknown command\n${usage()}\n` };
  } catch (err) {
    return { exitCode: 1, stdout: '', stderr: `antseed-forge: ${sanitizeErrorMessage(err, 160)}\n` };
  }
}

if (isDirectCliExecution()) {
  const ac = new AbortController();
  process.once('SIGINT', () => ac.abort());
  process.once('SIGTERM', () => ac.abort());
  const isDaemonCmd = process.argv[2] === 'serve-coordinator' || process.argv[2] === 'serve-relay';
  void runForgeCli(process.argv.slice(2), process.env, {
    signal: ac.signal,
    ...(isDaemonCmd ? { onReady: (d) => { process.stdout.write(`${JSON.stringify(d)}\n`); } } : {}),
  }).then((res) => {
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
    process.exit(res.exitCode);
  });
}
