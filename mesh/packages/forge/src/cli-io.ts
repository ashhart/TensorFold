import { constants as fsConstants } from 'node:fs';
import { lstat, open } from 'node:fs/promises';
import { zeroize } from '@tensorfold/core';
import { assertDistinctScopedKeys, type ScopedVoucherKey } from '@tensorfold/privacy';
import { unpackForgeArtifact } from './artifact-format.js';
import { ForgeCoordinatorError } from './coordinator-types.js';
import { FORGE_MAX_FRAME_BYTES, ForgeError, parseJsonStrict, secureZero } from './types.js';

export interface ServeCoordinatorConfig {
  readonly host?: string;
  readonly port?: number;
  readonly unixSocketPath?: string;
  readonly receiptDbPath?: string;
  readonly enableRelay?: boolean;
  readonly allowLocalRelayTargets?: boolean;
  readonly allowSchedulingOnlyMode?: boolean;
  readonly powDifficultyBits?: number;
  readonly powSecretHex?: string;
  readonly voucherScopedKeys?: readonly ScopedVoucherKey[];
  readonly allowedHosts?: readonly string[];
  readonly maxHttpLeaseMs?: number;
}

const MAX_CONFIG_BYTES = 1024 * 1024;
const NOFOLLOW_FLAG = typeof fsConstants.O_NOFOLLOW === 'number' ? fsConstants.O_NOFOLLOW : 0;
const NONBLOCK_FLAG = typeof fsConstants.O_NONBLOCK === 'number' ? fsConstants.O_NONBLOCK : 0;
const POW_SECRET_HEX_RE = /^[0-9a-fA-F]{32,128}$/;
const POS_DEC_BIGINT_RE = /^[1-9]\d*$/;
const POS_HEX_BIGINT_RE = /^0x[0-9a-fA-F]+$/;
const COORD_CFG_KEYS = new Set([
  'host', 'port', 'unixSocketPath', 'receiptDbPath', 'enableRelay',
  'allowLocalRelayTargets', 'allowSchedulingOnlyMode', 'powDifficultyBits',
  'powSecretHex', 'voucherScopedKeys', 'allowedHosts', 'maxHttpLeaseMs',
]);
const SCOPED_KEY_FIELDS = new Set(['tierId', 'epoch', 'publicKey']);
const PUBKEY_FIELDS = new Set(['n', 'e', 'keyBits']);

export function parseFlagInt(raw: string, label: string, min: number, max: number): number {
  if (!/^\d+$/.test(raw)) throw new ForgeError('InvalidInput', `${label} must be an integer`);
  const n = Number(raw);
  if (!Number.isSafeInteger(n) || n < min || n > max) {
    throw new ForgeError('InvalidInput', `${label} must be in ${min}..${max}`);
  }
  return n;
}

export function parseCsvHosts(raw: string): string[] {
  const list = raw.split(',').map((s) => s.trim()).filter((s) => s.length > 0);
  if (list.length === 0) throw new ForgeError('InvalidInput', 'allowed-hosts must contain at least one host');
  return list;
}

export function readNextArg(argv: readonly string[], idx: number, flag: string): string {
  const val = argv[idx];
  if (val === undefined || val.length === 0 || val.startsWith('-')) {
    throw new ForgeError('InvalidInput', `${flag} requires a value`);
  }
  return val;
}

function parseConfigBigInt(raw: unknown, field: string): bigint {
  if (typeof raw === 'bigint' && raw > 0n) return raw;
  if (typeof raw === 'string' && (POS_DEC_BIGINT_RE.test(raw) || POS_HEX_BIGINT_RE.test(raw))) {
    const val = BigInt(raw);
    if (val > 0n) return val;
  }
  throw new ForgeCoordinatorError('InvalidConfig', `${field} must be a positive integer string`);
}

function parseVoucherScopedKeysConfig(raw: unknown): readonly ScopedVoucherKey[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new ForgeCoordinatorError('InvalidConfig', 'voucherScopedKeys must be a non-empty array');
  }
  const entries: ScopedVoucherKey[] = raw.map((item, idx) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new ForgeCoordinatorError('InvalidConfig', `voucherScopedKeys[${idx}] must be an object`);
    }
    const rec = item as Record<string, unknown>;
    for (const k of Object.keys(rec)) {
      if (!SCOPED_KEY_FIELDS.has(k)) {
        throw new ForgeCoordinatorError('InvalidConfig', `Unknown voucherScopedKeys[${idx}] key: ${k}`);
      }
    }
    if (typeof rec.tierId !== 'string' || rec.tierId.length === 0 || /[\x00-\x1f\x7f]/.test(rec.tierId)) {
      throw new ForgeCoordinatorError('InvalidConfig', `voucherScopedKeys[${idx}].tierId must be a non-empty string`);
    }
    if (typeof rec.epoch !== 'number' || !Number.isSafeInteger(rec.epoch) || rec.epoch < 0) {
      throw new ForgeCoordinatorError('InvalidConfig', `voucherScopedKeys[${idx}].epoch must be a non-negative integer`);
    }
    if (!rec.publicKey || typeof rec.publicKey !== 'object' || Array.isArray(rec.publicKey)) {
      throw new ForgeCoordinatorError('InvalidConfig', `voucherScopedKeys[${idx}].publicKey must be an object`);
    }
    const pub = rec.publicKey as Record<string, unknown>;
    for (const k of Object.keys(pub)) {
      if (!PUBKEY_FIELDS.has(k)) {
        throw new ForgeCoordinatorError('InvalidConfig', `Unknown voucherScopedKeys[${idx}].publicKey key: ${k}`);
      }
    }
    const n = parseConfigBigInt(pub.n, `voucherScopedKeys[${idx}].publicKey.n`);
    const e = parseConfigBigInt(pub.e, `voucherScopedKeys[${idx}].publicKey.e`);
    if (typeof pub.keyBits !== 'number' || !Number.isSafeInteger(pub.keyBits) || pub.keyBits < 2048 || pub.keyBits > 4096) {
      throw new ForgeCoordinatorError('InvalidConfig', `voucherScopedKeys[${idx}].publicKey.keyBits must be an integer in 2048..4096`);
    }
    return { tierId: rec.tierId, epoch: rec.epoch, publicKey: { n, e, keyBits: pub.keyBits } };
  });
  try {
    assertDistinctScopedKeys(entries);
  } catch (err) {
    throw new ForgeCoordinatorError(
      'InvalidConfig',
      err instanceof Error ? err.message : 'Invalid voucherScopedKeys RSA configuration',
    );
  }
  return entries;
}

export function validateServeCoordinatorConfig(raw: Record<string, unknown>): ServeCoordinatorConfig {
  const out: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  const reqStr = (v: unknown, field: string): string => {
    if (typeof v !== 'string' || v.length === 0 || /[\x00-\x1f\x7f]/.test(v)) {
      throw new ForgeCoordinatorError('InvalidConfig', `${field} must be a non-empty string`);
    }
    return v;
  };
  const reqBool = (v: unknown, field: string): boolean => {
    if (typeof v !== 'boolean') throw new ForgeCoordinatorError('InvalidConfig', `${field} must be a boolean`);
    return v;
  };
  const reqInt = (v: unknown, field: string, min: number, max: number): number => {
    if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < min || v > max) {
      throw new ForgeCoordinatorError('InvalidConfig', `${field} must be an integer in ${min}..${max}`);
    }
    return v;
  };
  for (const [k, v] of Object.entries(raw)) {
    if (!COORD_CFG_KEYS.has(k)) {
      throw new ForgeCoordinatorError('InvalidConfig', `Unknown serve-coordinator config key: ${k}`);
    }
    if (k === 'host' || k === 'unixSocketPath' || k === 'receiptDbPath') out[k] = reqStr(v, k);
    else if (k === 'port') out[k] = reqInt(v, k, 0, 65_535);
    else if (k === 'enableRelay' || k === 'allowLocalRelayTargets' || k === 'allowSchedulingOnlyMode') out[k] = reqBool(v, k);
    else if (k === 'powDifficultyBits') out[k] = reqInt(v, k, 1, 32);
    else if (k === 'maxHttpLeaseMs') out[k] = reqInt(v, k, 1, 86_400_000);
    else if (k === 'powSecretHex') {
      if (typeof v !== 'string' || v.length % 2 !== 0 || !POW_SECRET_HEX_RE.test(v)) {
        throw new ForgeCoordinatorError('InvalidConfig', 'powSecretHex must be 32..128 even-length hex chars');
      }
      out[k] = v;
    } else if (k === 'allowedHosts') {
      if (!Array.isArray(v) || v.length === 0) {
        throw new ForgeCoordinatorError('InvalidConfig', 'allowedHosts must be a non-empty string array');
      }
      out[k] = v.map((h, i) => reqStr(h, `allowedHosts[${i}]`));
    } else if (k === 'voucherScopedKeys') {
      out[k] = parseVoucherScopedKeysConfig(v);
    }
  }
  return out as ServeCoordinatorConfig;
}

export function waitForSignalAbort(signal?: AbortSignal): Promise<void> {
  if (!signal || signal.aborted) return Promise.resolve();
  return new Promise<void>((resolve) => { signal.addEventListener('abort', () => resolve(), { once: true }); });
}

export async function loadBoundedJsonConfig(filePath: string): Promise<Record<string, unknown>> {
  const lst = await lstat(filePath);
  if (lst.isSymbolicLink() || !lst.isFile()) {
    throw new ForgeError('InvalidInput', 'Config path must be a regular file (symlinks forbidden)');
  }
  const fh = await open(filePath, fsConstants.O_RDONLY | NOFOLLOW_FLAG | NONBLOCK_FLAG);
  let buf: Uint8Array | null = null;
  try {
    const st = await fh.stat();
    if (!st.isFile()) throw new ForgeError('InvalidInput', 'Config path must be a regular file');
    if (st.size < 1 || st.size > MAX_CONFIG_BYTES) {
      throw new ForgeError('InvalidInput', `Config file size must be in 1..${MAX_CONFIG_BYTES} bytes`);
    }
    buf = new Uint8Array(Math.min(st.size, MAX_CONFIG_BYTES) + 1);
    let total = 0;
    while (total < buf.byteLength) {
      const { bytesRead } = await fh.read(buf, total, buf.byteLength - total, null);
      if (bytesRead === 0) break;
      total += bytesRead;
    }
    if (total < 1 || total > MAX_CONFIG_BYTES) {
      throw new ForgeError('InvalidInput', `Config file size must be in 1..${MAX_CONFIG_BYTES} bytes`);
    }
    const parsed = parseJsonStrict(Buffer.from(buf.subarray(0, total)).toString('utf8'));
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new ForgeError('InvalidInput', 'Config file must contain a JSON object');
    }
    return parsed as Record<string, unknown>;
  } finally {
    if (buf) zeroize(buf);
    await fh.close().catch(() => {});
  }
}

export async function inspectArtifactFile(
  filePath: string,
  showPayout: boolean,
  assertSafeOutput: (obj: unknown) => void,
): Promise<Record<string, unknown>> {
  const fh = await open(filePath, fsConstants.O_RDONLY | NOFOLLOW_FLAG | NONBLOCK_FLAG);
  let buf: Uint8Array | null = null;
  try {
    const info = await fh.stat();
    if (!info.isFile()) throw new ForgeError('InvalidInput', 'Artifact path must be a regular file');
    if (info.size < 1 || info.size > FORGE_MAX_FRAME_BYTES) {
      throw new ForgeError('FrameTooLarge', `Artifact file size must be in 1..${FORGE_MAX_FRAME_BYTES} bytes`);
    }
    buf = new Uint8Array(Math.min(info.size, FORGE_MAX_FRAME_BYTES) + 1);
    let total = 0;
    while (total < buf.byteLength) {
      const { bytesRead } = await fh.read(buf, total, buf.byteLength - total, null);
      if (bytesRead === 0) break;
      total += bytesRead;
    }
    if (total < 1 || total > FORGE_MAX_FRAME_BYTES) {
      throw new ForgeError('FrameTooLarge', `Artifact file size must be in 1..${FORGE_MAX_FRAME_BYTES} bytes`);
    }
    const unpacked = unpackForgeArtifact(buf.subarray(0, total));
    try {
      const h = unpacked.header;
      const summary: Record<string, unknown> = {
        valid: true,
        jobHash: h.jobHash,
        slotIndex: h.slotIndex,
        roundIndex: h.roundIndex,
        workloadKind: h.workloadKind,
        backend: h.backend,
        workerAnonId: h.workerAnonId,
        witnessPath: h.witnessPath,
        witnessDigestHex: h.witnessDigestHex,
        witnessEpoch: h.witnessEpoch,
        promptTokens: h.promptTokens,
        completionTokens: h.completionTokens,
        topkLogitSha256: h.topkLogitSha256,
        ...(h.teeMeasurementSha256 !== undefined ? { teeMeasurementSha256: h.teeMeasurementSha256 } : {}),
        tensorCount: unpacked.tensors.length,
        tensorMetadata: unpacked.tensors.map((t) => ({
          name: t.name,
          dtype: t.dtype,
          shape: t.shape,
          byteOffset: t.offset,
          byteLength: t.byteLength,
          sha256: t.sha256,
        })),
        ...(h.metrics ? { metrics: h.metrics } : {}),
        artifactSha256Hex: Buffer.from(unpacked.artifactSha256).toString('hex'),
      };
      assertSafeOutput(summary);
      return showPayout ? { ...summary, workerPayoutAddress: h.workerPayoutAddress } : summary;
    } finally {
      for (const t of unpacked.tensors) secureZero(t.data);
    }
  } finally {
    if (buf) secureZero(buf);
    await fh.close().catch(() => {});
  }
}
