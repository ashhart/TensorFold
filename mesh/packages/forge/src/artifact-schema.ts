import {
  isLowerHex,
  parseP256PublicKey,
  validateCanonicalWitnessPath,
} from '@tensorfold/core';
import {
  FORGE_MAX_FRAME_BYTES,
  ForgeError,
  forgeDtypeByteSize,
  isForbiddenKey,
  isForgeBackendKind,
  isForgeWorkloadKind,
  isNonZeroEvmAddress,
  type ForgeBackendKind,
  type ForgeDtype,
  type ForgeWorkloadKind,
} from './types.js';

export const TF_FORGE_MAX_TENSORS = 64;
export const TF_FORGE_MAX_METRICS = 64;

const ANON_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const METRIC_KEY_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
export const TENSOR_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$/;

export const HEADER_KEYS = new Set([
  'jobHash', 'slotIndex', 'roundIndex', 'workloadKind', 'workerAnonId',
  'workerPayoutAddress', 'backend', 'nonceHex', 'timestampMs', 'witnessPath',
  'witnessDigestHex', 'witnessSigningPubKeyHex', 'witnessReceiptSigHex',
  'witnessInstanceHex', 'witnessEpoch', 'promptTokens', 'completionTokens',
  'topkLogitSha256', 'teeMeasurementSha256', 'tensors', 'metrics',
]);
export const TENSOR_META_KEYS = new Set(['name', 'dtype', 'shape', 'offset', 'byteLength', 'sha256']);

export interface ForgeArtifactTensorMeta {
  readonly name: string;
  readonly dtype: ForgeDtype;
  readonly shape: readonly number[];
  readonly offset: number;
  readonly byteLength: number;
  readonly sha256: string;
}

export interface ForgeArtifactTensorInput {
  readonly name: string;
  readonly dtype: ForgeDtype;
  readonly shape: readonly number[];
  readonly data: Uint8Array;
}

export interface ForgeArtifactHeader {
  readonly jobHash: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly workloadKind: ForgeWorkloadKind;
  readonly workerAnonId: string;
  readonly workerPayoutAddress: string;
  readonly backend: ForgeBackendKind;
  readonly nonceHex: string;
  readonly timestampMs: number;
  readonly witnessPath: string;
  readonly witnessDigestHex: string;
  readonly witnessSigningPubKeyHex: string;
  readonly witnessReceiptSigHex: string;
  readonly witnessInstanceHex: string;
  readonly witnessEpoch: number;
  readonly promptTokens: number;
  readonly completionTokens: number;
  readonly topkLogitSha256: string;
  readonly teeMeasurementSha256?: string;
  readonly tensors: readonly ForgeArtifactTensorMeta[];
  readonly metrics?: Readonly<Record<string, number>>;
}

export interface PackForgeArtifactInput extends Omit<ForgeArtifactHeader, 'tensors'> {
  readonly tensors: readonly ForgeArtifactTensorInput[];
}

export interface ForgeUnpackedTensor extends ForgeArtifactTensorMeta {
  readonly data: Uint8Array;
}

export interface UnpackedForgeArtifact {
  readonly header: ForgeArtifactHeader;
  readonly tensors: readonly ForgeUnpackedTensor[];
  readonly artifactSha256: Uint8Array;
}

export function assertArtifactInt(val: unknown, min: number, max: number, field: string): number {
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < min || val > max) {
    throw new ForgeError('InvalidHeader', `${field} must be an integer in [${min}, ${max}]`);
  }
  return val;
}

export function assertArtifactObjectKeys(
  val: unknown,
  allowed: ReadonlySet<string>,
  label: string,
): Record<string, unknown> {
  if (val === null || typeof val !== 'object' || Array.isArray(val)) {
    throw new ForgeError('InvalidHeader', `${label} must be an object`);
  }
  const proto = Object.getPrototypeOf(val);
  if (proto !== Object.prototype && proto !== null) {
    throw new ForgeError('InvalidHeader', `${label} must be a plain object`);
  }
  const rec = val as Record<string, unknown>;
  for (const k of Object.keys(rec)) {
    if (isForbiddenKey(k)) throw new ForgeError('PrototypePollution', `Forbidden key in ${label}: ${k}`);
    if (!allowed.has(k)) throw new ForgeError('InvalidHeader', `Unexpected field in ${label}: ${k}`);
  }
  return rec;
}

export function computeTensorByteLength(dtype: ForgeDtype, shape: readonly number[]): number {
  if (!Array.isArray(shape) || shape.length < 1 || shape.length > 8) {
    throw new ForgeError('InvalidTensorLayout', 'Tensor shape must have 1..8 dimensions');
  }
  let elements = 1n;
  for (const dim of shape) {
    if (typeof dim !== 'number' || !Number.isSafeInteger(dim) || dim < 1) {
      throw new ForgeError('InvalidTensorLayout', 'Tensor dimensions must be positive integers');
    }
    elements *= BigInt(dim);
    if (elements > BigInt(FORGE_MAX_FRAME_BYTES)) {
      throw new ForgeError('FrameTooLarge', 'Tensor element count exceeds 16 MiB ceiling');
    }
  }
  const bytes = elements * BigInt(forgeDtypeByteSize(dtype));
  if (bytes > BigInt(FORGE_MAX_FRAME_BYTES)) {
    throw new ForgeError('FrameTooLarge', 'Tensor byteLength exceeds 16 MiB ceiling');
  }
  return Number(bytes);
}

function validateMetrics(raw: unknown): Record<string, number> | undefined {
  if (raw === undefined) return undefined;
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ForgeError('InvalidMetrics', 'metrics must be a plain object');
  }
  const proto = Object.getPrototypeOf(raw);
  if (proto !== Object.prototype && proto !== null) {
    throw new ForgeError('InvalidMetrics', 'metrics must be a plain object');
  }
  const rec = raw as Record<string, unknown>;
  const keys = Object.keys(rec);
  if (keys.length > TF_FORGE_MAX_METRICS) {
    throw new ForgeError('InvalidMetrics', `metrics exceeds max ${TF_FORGE_MAX_METRICS} keys`);
  }
  const clean = Object.create(null) as Record<string, number>;
  for (const k of keys) {
    if (isForbiddenKey(k)) throw new ForgeError('PrototypePollution', `Forbidden metric key: ${k}`);
    if (!METRIC_KEY_RE.test(k)) throw new ForgeError('InvalidMetrics', `Invalid metric key: ${k}`);
    const v = rec[k];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      throw new ForgeError('InvalidMetrics', `Metric ${k} must be a finite number`);
    }
    clean[k] = Object.is(v, -0) ? 0 : v;
  }
  return clean;
}

export function validateBaseHeaderFields(raw: Record<string, unknown>): Omit<ForgeArtifactHeader, 'tensors'> {
  if (typeof raw.jobHash !== 'string' || !isLowerHex(raw.jobHash, 64)) {
    throw new ForgeError('InvalidHeader', 'jobHash must be 64-char lowercase hex');
  }
  const slotIndex = assertArtifactInt(raw.slotIndex, 0, 65_535, 'slotIndex');
  const roundIndex = assertArtifactInt(raw.roundIndex, 0, 1_000_000, 'roundIndex');
  if (!isForgeWorkloadKind(raw.workloadKind)) throw new ForgeError('InvalidHeader', 'Invalid workloadKind');
  if (typeof raw.workerAnonId !== 'string' || !ANON_ID_RE.test(raw.workerAnonId) || raw.workerAnonId.includes('..')) {
    throw new ForgeError('InvalidHeader', 'Invalid workerAnonId');
  }
  if (!isNonZeroEvmAddress(raw.workerPayoutAddress)) throw new ForgeError('InvalidHeader', 'Invalid workerPayoutAddress');
  if (!isForgeBackendKind(raw.backend)) throw new ForgeError('InvalidHeader', 'Invalid backend');
  if (typeof raw.nonceHex !== 'string' || !isLowerHex(raw.nonceHex) || raw.nonceHex.length < 16 || raw.nonceHex.length > 64 || raw.nonceHex.length % 2 !== 0) {
    throw new ForgeError('InvalidHeader', 'nonceHex must be 16..64 even-length lowercase hex');
  }
  const timestampMs = assertArtifactInt(raw.timestampMs, 0, Number.MAX_SAFE_INTEGER, 'timestampMs');
  if (typeof raw.witnessPath !== 'string') throw new ForgeError('InvalidWitness', 'Missing witnessPath');
  const parsedPath = validateCanonicalWitnessPath(raw.witnessPath);
  if (!parsedPath.valid) throw new ForgeError('InvalidWitness', parsedPath.reason);
  if (parsedPath.parts.backend !== raw.backend) throw new ForgeError('InvalidWitness', 'witnessPath backend mismatch');
  if (typeof raw.witnessDigestHex !== 'string' || !isLowerHex(raw.witnessDigestHex, 64)) {
    throw new ForgeError('InvalidWitness', 'witnessDigestHex must be 64-char lowercase hex');
  }
  if (typeof raw.witnessSigningPubKeyHex !== 'string') throw new ForgeError('InvalidWitness', 'Missing witnessSigningPubKeyHex');
  try { parseP256PublicKey(raw.witnessSigningPubKeyHex); } catch { throw new ForgeError('InvalidWitness', 'Invalid P-256 witnessSigningPubKeyHex'); }
  if (typeof raw.witnessReceiptSigHex !== 'string' || !isLowerHex(raw.witnessReceiptSigHex, 128)) {
    throw new ForgeError('InvalidWitness', 'witnessReceiptSigHex must be 128-char lowercase hex');
  }
  if (typeof raw.witnessInstanceHex !== 'string' || !isLowerHex(raw.witnessInstanceHex, 32)) {
    throw new ForgeError('InvalidWitness', 'witnessInstanceHex must be 32-char lowercase hex');
  }
  const witnessEpoch = assertArtifactInt(raw.witnessEpoch, 0, Number.MAX_SAFE_INTEGER, 'witnessEpoch');
  const promptTokens = assertArtifactInt(raw.promptTokens, 0, Number.MAX_SAFE_INTEGER, 'promptTokens');
  const completionTokens = assertArtifactInt(raw.completionTokens, 0, Number.MAX_SAFE_INTEGER, 'completionTokens');
  if (typeof raw.topkLogitSha256 !== 'string' || !isLowerHex(raw.topkLogitSha256, 64)) {
    throw new ForgeError('InvalidWitness', 'topkLogitSha256 must be 64-char lowercase hex');
  }
  let teeMeasurementSha256: string | undefined;
  if (raw.teeMeasurementSha256 !== undefined) {
    if (typeof raw.teeMeasurementSha256 !== 'string' || !isLowerHex(raw.teeMeasurementSha256, 64)) {
      throw new ForgeError('InvalidWitness', 'teeMeasurementSha256 must be 64-char lowercase hex');
    }
    teeMeasurementSha256 = raw.teeMeasurementSha256;
  }
  const metrics = validateMetrics(raw.metrics);
  return {
    jobHash: raw.jobHash, slotIndex, roundIndex, workloadKind: raw.workloadKind,
    workerAnonId: raw.workerAnonId, workerPayoutAddress: raw.workerPayoutAddress,
    backend: raw.backend, nonceHex: raw.nonceHex, timestampMs,
    witnessPath: raw.witnessPath, witnessDigestHex: raw.witnessDigestHex,
    witnessSigningPubKeyHex: raw.witnessSigningPubKeyHex, witnessReceiptSigHex: raw.witnessReceiptSigHex,
    witnessInstanceHex: raw.witnessInstanceHex, witnessEpoch, promptTokens,
    completionTokens, topkLogitSha256: raw.topkLogitSha256,
    ...(teeMeasurementSha256 !== undefined ? { teeMeasurementSha256 } : {}),
    ...(metrics !== undefined ? { metrics } : {}),
  };
}
