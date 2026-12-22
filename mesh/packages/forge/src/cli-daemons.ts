import { randomBytes } from 'node:crypto';
import { isLoopbackHost, isLowerHex, zeroize } from '@tensorfold/core';
import { generateRelayKeyPair, type RelayKeyPair } from '@tensorfold/privacy';
import {
  loadBoundedJsonConfig,
  parseCsvHosts,
  parseFlagInt,
  readNextArg,
  validateServeCoordinatorConfig,
  waitForSignalAbort,
  type ServeCoordinatorConfig,
} from './cli-io.js';
import { ForgeCoordinator, ForgeCoordinatorError } from './coordinator.js';
import { ForgeHttpClient, ForgeHttpServer, createForgeObliviousRelayServer } from './http-transport.js';
import { createNativeTensorFoldExecutor } from './native-executor.js';
import { ForgePreemptionGate } from './preemption.js';
import { SqliteForgeReceiptStore } from './sqlite-receipt-store.js';
import { ForgeError, isForgeBackendKind, isNonZeroEvmAddress } from './types.js';
import { ForgeWorkerDaemon } from './worker.js';

export interface ForgeCliDaemonOptions {
  readonly signal?: AbortSignal;
  readonly onReady?: (descriptor: Record<string, unknown>) => void;
  readonly assertSafeOutput: (obj: unknown) => void;
}

export async function runServeCoordinatorCli(
  argv: readonly string[],
  options: ForgeCliDaemonOptions,
): Promise<Record<string, unknown>> {
  let configPath: string | undefined;
  let allowUnauthenticated = false;
  const overrides: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--config' || arg === '-c') configPath = readNextArg(argv, ++i, arg);
    else if (arg === '--host') overrides.host = readNextArg(argv, ++i, arg);
    else if (arg === '--port') overrides.port = parseFlagInt(readNextArg(argv, ++i, arg), '--port', 0, 65_535);
    else if (arg === '--unix-socket') overrides.unixSocketPath = readNextArg(argv, ++i, arg);
    else if (arg === '--receipt-db') overrides.receiptDbPath = readNextArg(argv, ++i, arg);
    else if (arg === '--enable-relay') overrides.enableRelay = true;
    else if (arg === '--allow-local-relay-targets') overrides.allowLocalRelayTargets = true;
    else if (arg === '--allow-scheduling-only') overrides.allowSchedulingOnlyMode = true;
    else if (arg === '--allow-unauthenticated') allowUnauthenticated = true;
    else if (arg === '--pow-bits') overrides.powDifficultyBits = parseFlagInt(readNextArg(argv, ++i, arg), '--pow-bits', 1, 32);
    else if (arg === '--allowed-hosts') overrides.allowedHosts = parseCsvHosts(readNextArg(argv, ++i, arg));
    else if (arg === '--max-lease-ms') overrides.maxHttpLeaseMs = parseFlagInt(readNextArg(argv, ++i, arg), '--max-lease-ms', 1, 86_400_000);
    else throw new ForgeError('InvalidInput', `Unknown serve-coordinator option: ${arg}`);
  }
  const fileCfg = configPath !== undefined
    ? validateServeCoordinatorConfig(await loadBoundedJsonConfig(configPath))
    : ({} as ServeCoordinatorConfig);
  const cfg: ServeCoordinatorConfig = { ...fileCfg, ...(overrides as ServeCoordinatorConfig) };
  const unixSocketPath = cfg.unixSocketPath;
  const hasExplicitHost = cfg.host !== undefined;
  const hasExplicitPort = cfg.port !== undefined;
  const enableTcp = !unixSocketPath || hasExplicitHost || hasExplicitPort;
  const host = hasExplicitHost ? cfg.host : (enableTcp ? '127.0.0.1' : undefined);
  const port = hasExplicitPort ? cfg.port : (enableTcp ? 0 : undefined);
  const allowedHosts = cfg.allowedHosts;
  const powBits = cfg.powDifficultyBits;
  const powSecretHex = cfg.powSecretHex;
  const voucherScopedKeys = cfg.voucherScopedKeys;
  if (host !== undefined && !isLoopbackHost(host)) {
    if (!allowedHosts || allowedHosts.length === 0) {
      throw new ForgeCoordinatorError('InvalidConfig', 'Non-loopback TCP coordinator bind requires explicit allowedHosts');
    }
    const hasPowAuth = powBits !== undefined && powSecretHex !== undefined;
    const hasVoucherAuth = voucherScopedKeys !== undefined && voucherScopedKeys.length > 0;
    if (!hasPowAuth && !hasVoucherAuth && !allowUnauthenticated) {
      throw new ForgeCoordinatorError(
        'InvalidConfig',
        'Non-loopback TCP coordinator bind requires PoW (powDifficultyBits + powSecretHex) or voucherScopedKeys (or --allow-unauthenticated)',
      );
    }
  }
  let receiptStore: SqliteForgeReceiptStore | undefined;
  let powSecret: Uint8Array | undefined;
  let relayKeyPair: RelayKeyPair | undefined;
  let coordinator: ForgeCoordinator | undefined;
  let server: ForgeHttpServer | undefined;
  try {
    receiptStore = cfg.receiptDbPath ? new SqliteForgeReceiptStore({ path: cfg.receiptDbPath }) : undefined;
    powSecret = powSecretHex !== undefined
      ? new Uint8Array(Buffer.from(powSecretHex, 'hex'))
      : powBits !== undefined ? randomBytes(32) : undefined;
    relayKeyPair = cfg.enableRelay === true ? generateRelayKeyPair() : undefined;
    coordinator = new ForgeCoordinator({
      ...(receiptStore ? { receiptStore } : {}),
      ...(powSecret ? { powSecret, ...(powBits !== undefined ? { powDifficultyBits: powBits } : {}) } : {}),
      ...(voucherScopedKeys ? { voucherScopedKeys } : {}),
      ...(cfg.allowSchedulingOnlyMode === true ? { allowSchedulingOnlyMode: true } : {}),
    });
    server = new ForgeHttpServer({
      coordinator,
      ...(host !== undefined ? { host } : {}),
      ...(port !== undefined ? { port } : {}),
      ...(unixSocketPath !== undefined ? { unixSocketPath } : {}),
      ...(relayKeyPair ? { relayKeyPair } : {}),
      ...(cfg.allowLocalRelayTargets === true ? { allowLocalRelayTargets: true } : {}),
      ...(allowedHosts ? { allowedHosts } : {}),
      ...(cfg.maxHttpLeaseMs !== undefined ? { maxHttpLeaseMs: cfg.maxHttpLeaseMs } : {}),
    });
    await server.start();
    const descriptor: Record<string, unknown> = {
      cli: 'antseed-forge',
      command: 'serve-coordinator',
      listenMode: unixSocketPath ? (server.baseUrl ? 'dual' : 'unix') : 'tcp',
      ...(server.baseUrl ? { url: server.baseUrl } : {}),
      ...(unixSocketPath ? { socketPath: unixSocketPath } : {}),
      ...(server.relayPubKeyHex ? { relayPubKeyHex: server.relayPubKeyHex } : {}),
      receiptDbEnabled: receiptStore !== undefined,
      powEnabled: coordinator.hasPowEnabled,
      voucherEnabled: coordinator.hasVoucherEnabled,
    };
    options.assertSafeOutput(descriptor);
    options.onReady?.(descriptor);
    await waitForSignalAbort(options.signal);
    return descriptor;
  } finally {
    await server?.stop().catch(() => {});
    coordinator?.destroy();
    relayKeyPair?.zeroize();
    if (powSecret) zeroize(powSecret);
    receiptStore?.close();
  }
}

export async function runServeRelayCli(
  argv: readonly string[],
  options: ForgeCliDaemonOptions,
): Promise<Record<string, unknown>> {
  let hop: 1 | 2 = 1;
  let host = '127.0.0.1';
  let port = 0;
  let allowLocalTargets = false;
  let timeoutMs: number | undefined;
  let allowedHosts: string[] | undefined;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--hop') hop = parseFlagInt(readNextArg(argv, ++i, arg), '--hop', 1, 2) as 1 | 2;
    else if (arg === '--host') host = readNextArg(argv, ++i, arg);
    else if (arg === '--port') port = parseFlagInt(readNextArg(argv, ++i, arg), '--port', 0, 65_535);
    else if (arg === '--allow-local-targets') allowLocalTargets = true;
    else if (arg === '--timeout-ms') timeoutMs = parseFlagInt(readNextArg(argv, ++i, arg), '--timeout-ms', 100, 600_000);
    else if (arg === '--allowed-hosts') allowedHosts = parseCsvHosts(readNextArg(argv, ++i, arg));
    else throw new ForgeError('InvalidInput', `Unknown serve-relay option: ${arg}`);
  }
  if (!isLoopbackHost(host) && (!allowedHosts || allowedHosts.length === 0)) {
    throw new ForgeError('InvalidInput', 'Non-loopback TCP relay bind requires explicit --allowed-hosts');
  }
  const relay = createForgeObliviousRelayServer({
    hop, host, port, allowLocalTargets,
    ...(timeoutMs !== undefined ? { timeoutMs } : {}),
    ...(allowedHosts !== undefined ? { allowedHosts } : {}),
  });
  try {
    await relay.start();
    const descriptor: Record<string, unknown> = {
      cli: 'antseed-forge',
      command: 'serve-relay',
      hop: relay.hop,
      listenMode: 'tcp',
      url: relay.url,
      publicKeyHex: relay.publicKeyHex,
    };
    options.assertSafeOutput(descriptor);
    options.onReady?.(descriptor);
    await waitForSignalAbort(options.signal);
    return descriptor;
  } finally {
    await relay.stop().catch(() => {});
  }
}

export async function runWorkerCli(
  argv: readonly string[],
  options: ForgeCliDaemonOptions,
): Promise<Record<string, unknown>> {
  let backend: string | undefined;
  let payoutAddress: string | undefined;
  let coordinatorUrl: string | undefined;
  let coordinatorSocket: string | undefined;
  let allowPrivateCoordinator = false;
  let engineSocket: string | undefined;
  let allowSimulated = false;
  let pauseFilePath: string | undefined;
  let targetJobHash: string | undefined;
  let maxRounds: number | undefined;
  let freeMemMib: number | undefined;
  let idleBackoffMs: number | undefined;
  let pollIntervalMs: number | undefined;
  let hop1Url: string | undefined;
  let hop1PubKeyHex: string | undefined;
  let hop2PubKeyHex: string | undefined;
  let hop2TargetUrl: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--backend') backend = readNextArg(argv, ++i, arg);
    else if (arg === '--payout') payoutAddress = readNextArg(argv, ++i, arg);
    else if (arg === '--coordinator-url') coordinatorUrl = readNextArg(argv, ++i, arg);
    else if (arg === '--coordinator-socket') coordinatorSocket = readNextArg(argv, ++i, arg);
    else if (arg === '--allow-private-coordinator') allowPrivateCoordinator = true;
    else if (arg === '--engine-socket') engineSocket = readNextArg(argv, ++i, arg);
    else if (arg === '--allow-simulated') allowSimulated = true;
    else if (arg === '--pause-file') pauseFilePath = readNextArg(argv, ++i, arg);
    else if (arg === '--job-hash') targetJobHash = readNextArg(argv, ++i, arg);
    else if (arg === '--once') maxRounds = 1;
    else if (arg === '--max-rounds') maxRounds = parseFlagInt(readNextArg(argv, ++i, arg), '--max-rounds', 1, 1_000_000);
    else if (arg === '--free-mem-mib') freeMemMib = parseFlagInt(readNextArg(argv, ++i, arg), '--free-mem-mib', 1, 16_777_216);
    else if (arg === '--idle-backoff-ms') idleBackoffMs = parseFlagInt(readNextArg(argv, ++i, arg), '--idle-backoff-ms', 1, 600_000);
    else if (arg === '--poll-interval-ms') pollIntervalMs = parseFlagInt(readNextArg(argv, ++i, arg), '--poll-interval-ms', 10, 10_000);
    else if (arg === '--hop1-url' || arg === '--relay-hop1-url') hop1Url = readNextArg(argv, ++i, arg);
    else if (arg === '--hop1-pubkey' || arg === '--relay-hop1-pubkey') hop1PubKeyHex = readNextArg(argv, ++i, arg);
    else if (arg === '--hop2-pubkey' || arg === '--relay-hop2-pubkey') hop2PubKeyHex = readNextArg(argv, ++i, arg);
    else if (arg === '--hop2-target-url') hop2TargetUrl = readNextArg(argv, ++i, arg);
    else throw new ForgeError('InvalidInput', `Unknown run-worker option: ${arg}`);
  }
  if (!isForgeBackendKind(backend)) throw new ForgeError('InvalidInput', 'Valid --backend (mlx_tf|cuda|vulkan_tf) is required');
  if (!isNonZeroEvmAddress(payoutAddress)) throw new ForgeError('InvalidInput', 'Valid non-zero --payout EVM address is required');
  if (!coordinatorUrl && !coordinatorSocket) throw new ForgeError('InvalidInput', 'Specify --coordinator-url or --coordinator-socket');
  if (!engineSocket && !allowSimulated) {
    throw new ForgeError('InvalidInput', 'Specify --engine-socket <path> (or --allow-simulated for local simulation)');
  }
  if (targetJobHash !== undefined && !isLowerHex(targetJobHash, 64)) {
    throw new ForgeError('InvalidInput', '--job-hash must be 64-char lowercase hex');
  }
  const obliviousRelay = hop1Url || hop1PubKeyHex || hop2PubKeyHex || hop2TargetUrl
    ? {
        hop1Url: hop1Url ?? '',
        hop1PubKeyHex: hop1PubKeyHex ?? '',
        hop2PubKeyHex: hop2PubKeyHex ?? '',
        ...(hop2TargetUrl !== undefined ? { hop2TargetUrl } : {}),
      }
    : undefined;
  const client = new ForgeHttpClient({
    ...(coordinatorUrl ? { baseUrl: coordinatorUrl } : {}),
    ...(coordinatorSocket ? { unixSocketPath: coordinatorSocket } : {}),
    allowPrivateAddresses: allowPrivateCoordinator,
    ...(obliviousRelay ? { obliviousRelay } : {}),
  });
  const executor = engineSocket ? createNativeTensorFoldExecutor({ socketPath: engineSocket, backend }) : undefined;
  const worker = new ForgeWorkerDaemon({
    backend, payoutAddress, client,
    preemptionGate: new ForgePreemptionGate({ ...(pauseFilePath ? { pauseFilePath } : {}) }),
    ...(executor ? { executor } : { allowSimulatedExecutor: true }),
    ...(freeMemMib !== undefined ? { freeMemMib } : {}),
    ...(idleBackoffMs !== undefined ? { idleBackoffMs } : {}),
    ...(pollIntervalMs !== undefined ? { pollIntervalMs } : {}),
  });
  const onAbort = (): void => worker.stop();
  options.signal?.addEventListener('abort', onAbort, { once: true });
  let cyclesCompleted = 0;
  let lastStatus = 'idle';
  try {
    if (maxRounds !== undefined) {
      for (let i = 0; i < maxRounds && !options.signal?.aborted; i++) {
        const res = await worker.runOnce(targetJobHash);
        cyclesCompleted++;
        lastStatus = res.status;
      }
    } else if (!options.signal?.aborted) {
      await worker.start(targetJobHash, (res) => {
        cyclesCompleted++;
        lastStatus = res.status;
      });
    }
    const summary: Record<string, unknown> = {
      cli: 'antseed-forge',
      command: 'run-worker',
      backend,
      workerAnonId: worker.workerAnonId,
      executorMode: engineSocket ? 'native' : 'simulated',
      cyclesCompleted,
      lastStatus,
    };
    options.assertSafeOutput(summary);
    options.onReady?.(summary);
    return summary;
  } finally {
    options.signal?.removeEventListener('abort', onAbort);
    worker.stop();
  }
}
