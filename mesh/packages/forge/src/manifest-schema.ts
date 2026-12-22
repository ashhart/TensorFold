import { isLowerHex, parseP256PublicKey } from '@tensorfold/core';
import {
  FORGE_MAX_CHECKPOINT_PARAMS,
  FORGE_MAX_FRAME_BYTES,
  FORGE_MAX_VERIFIERS,
  ForgeError,
  isForbiddenKey,
  isForgeBackendKind,
  isForgeWorkloadKind,
  isNonZeroEvmAddress,
  type ForgeBackendKind,
  type ForgeWorkloadKind,
} from './types.js';
import {
  FORGE_MAX_TEE_MEASUREMENTS,
  isForgePrivacyTier,
  type ForgePrivacyTier,
} from './privacy-tier.js';
import type {
  CalibStatsSlotSpec,
  DisaggTrainSlotSpec,
  ForgeJobManifest,
  ForgeSlotSpec,
  ForgeVerificationPolicy,
  QuantSliceSlotSpec,
  SyntheticBatchSlotSpec,
} from './manifest-types.js';

export {
  FORGE_MAX_VERIFIERS,
  type CalibStatsSlotSpec,
  type DisaggTrainSlotSpec,
  type ForgeJobManifest,
  type ForgeSlotSpec,
  type ForgeVerificationPolicy,
  type QuantSliceSlotSpec,
  type SyntheticBatchSlotSpec,
};

export const FORGE_MANIFEST_VERSION = 1 as const;
export const FORGE_MAX_SLOTS = 65_536;
export const FORGE_MAX_BOUNTY_USDC = 1_000_000_000_000_000n;
export const FORGE_MANIFEST_WIRE_OVERHEAD_BYTES = 4096;

const JOB_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/;
const ESCROW_SALT_RE = /^0x[0-9a-f]{64}$/;
const MAX_LEASE_MS = 7 * 24 * 60 * 60 * 1000;

export const MANIFEST_KEYS = new Set([
  'version', 'jobId', 'modelId', 'modelCommitSha', 'weightsMerkleRoot', 'workloadKind',
  'slotCount', 'slotSpec', 'bountyPerSlotUsdc', 'escrowContract', 'escrowSponsorAddress',
  'escrowSaltHex', 'chainId', 'maxLeaseMs',
  'verificationPolicy', 'allowedBackends', 'minFreeMemMib', 'requiredPrivacyTier',
  'requiredTeeMeasurements', 'sponsorPubKeyHex', 'createdAtUnix', 'expiresAtUnix', 'signatureHex',
]);
const POLICY_KEYS = new Set([
  'maxProxyErr', 'maxPlainErr', 'maxHeldoutErr', 'maxGradL2Norm', 'minGradL2Norm',
  'requireHeldoutChallenge', 'requireWitness', 'requireConfidential', 'minQuorumVerifiers',
]);
const QUANT_SLOT_KEYS = new Set(['kind', 'layerStart', 'layerEnd', 'expertsPerLayer', 'targetBitWidths']);
const CALIB_SLOT_KEYS = new Set(['kind', 'shardCount', 'hiddenDim', 'sampleCount']);
const DISAGG_SLOT_KEYS = new Set([
  'kind', 'totalParams', 'innerSteps', 'targetQuorum', 'overcommitExtra',
  'outerLr', 'outerMomentum', 'maxRounds', 'byzantineMode', 'maxByzantineFraction',
]);
const SYNTHETIC_SLOT_KEYS = new Set(['kind', 'batchCount', 'promptsPerBatch', 'maxTokensPerPrompt', 'seedPrefixHex']);

export function effectiveRequiredPrivacyTier(
  manifest: Pick<ForgeJobManifest, 'requiredPrivacyTier' | 'verificationPolicy'>,
): ForgePrivacyTier {
  return manifest.requiredPrivacyTier ?? (manifest.verificationPolicy.requireConfidential ? 'zero_log_ephemeral' : 'public_open');
}

export function assertPlainRecord(val: unknown, allowedKeys: ReadonlySet<string>, label: string): Record<string, unknown> {
  if (val === null || typeof val !== 'object' || Array.isArray(val)) {
    throw new ForgeError('InvalidManifest', `${label} must be an object`);
  }
  const proto = Object.getPrototypeOf(val);
  if (proto !== Object.prototype && proto !== null) {
    throw new ForgeError('InvalidManifest', `${label} must be a plain object`);
  }
  const rec = val as Record<string, unknown>;
  for (const k of Object.keys(rec)) {
    if (isForbiddenKey(k)) throw new ForgeError('PrototypePollution', `Forbidden key in ${label}: ${k}`);
    if (!allowedKeys.has(k)) throw new ForgeError('InvalidManifest', `Unexpected field in ${label}: ${k}`);
  }
  return rec;
}

function assertInt(val: unknown, min: number, max: number, field: string): number {
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < min || val > max) {
    throw new ForgeError('InvalidManifest', `${field} must be an integer in [${min}, ${max}]`);
  }
  return val;
}

function assertFiniteRange(val: unknown, min: number, max: number, field: string, minStrict = false, maxStrict = false): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new ForgeError('NonFiniteNumber', `${field} must be a finite number`);
  }
  if ((minStrict ? val <= min : val < min) || (maxStrict ? val >= max : val > max)) {
    throw new ForgeError('InvalidManifest', `${field} out of valid range`);
  }
  return val;
}

function assertBool(val: unknown, field: string): boolean {
  if (typeof val !== 'boolean') throw new ForgeError('InvalidManifest', `${field} must be a boolean`);
  return val;
}

function validatePolicy(raw: unknown): ForgeVerificationPolicy {
  const p = assertPlainRecord(raw, POLICY_KEYS, 'verificationPolicy');
  const opt = (k: string): number | undefined =>
    p[k] === undefined ? undefined : assertFiniteRange(p[k], 0, Number.MAX_VALUE, `verificationPolicy.${k}`);
  const maxProxyErr = opt('maxProxyErr');
  const maxPlainErr = opt('maxPlainErr');
  const maxHeldoutErr = opt('maxHeldoutErr');
  const maxGradL2Norm = opt('maxGradL2Norm');
  const minGradL2Norm = opt('minGradL2Norm');
  if (minGradL2Norm !== undefined && maxGradL2Norm !== undefined && minGradL2Norm > maxGradL2Norm) {
    throw new ForgeError('InvalidManifest', 'minGradL2Norm cannot exceed maxGradL2Norm');
  }
  return {
    ...(maxProxyErr !== undefined ? { maxProxyErr } : {}),
    ...(maxPlainErr !== undefined ? { maxPlainErr } : {}),
    ...(maxHeldoutErr !== undefined ? { maxHeldoutErr } : {}),
    ...(maxGradL2Norm !== undefined ? { maxGradL2Norm } : {}),
    ...(minGradL2Norm !== undefined ? { minGradL2Norm } : {}),
    requireHeldoutChallenge: assertBool(p.requireHeldoutChallenge, 'verificationPolicy.requireHeldoutChallenge'),
    requireWitness: assertBool(p.requireWitness, 'verificationPolicy.requireWitness'),
    requireConfidential: assertBool(p.requireConfidential, 'verificationPolicy.requireConfidential'),
    minQuorumVerifiers: assertInt(p.minQuorumVerifiers, 1, FORGE_MAX_VERIFIERS, 'verificationPolicy.minQuorumVerifiers'),
  };
}

function validateSlotSpec(kind: ForgeWorkloadKind, raw: unknown): ForgeSlotSpec {
  const allowedKeys =
    kind === 'quant_slice' ? QUANT_SLOT_KEYS
      : kind === 'calib_stats' ? CALIB_SLOT_KEYS
        : kind === 'disagg_train' ? DISAGG_SLOT_KEYS
          : SYNTHETIC_SLOT_KEYS;
  const s = assertPlainRecord(raw, allowedKeys, 'slotSpec');
  if (s.kind !== undefined && s.kind !== kind) {
    throw new ForgeError('InvalidManifest', `slotSpec.kind mismatch for workload ${kind}`);
  }
  if (kind === 'quant_slice') {
    const layerStart = assertInt(s.layerStart, 0, 4096, 'slotSpec.layerStart');
    const layerEnd = assertInt(s.layerEnd, layerStart, 4096, 'slotSpec.layerEnd');
    const expertsPerLayer = assertInt(s.expertsPerLayer, 1, 4096, 'slotSpec.expertsPerLayer');
    if (!Array.isArray(s.targetBitWidths) || s.targetBitWidths.length < 1 || s.targetBitWidths.length > 16) {
      throw new ForgeError('InvalidManifest', 'slotSpec.targetBitWidths must contain 1..16 bit widths');
    }
    const seen = new Set<number>();
    const targetBitWidths: number[] = [];
    for (const bw of s.targetBitWidths) {
      const v = assertInt(bw, 1, 16, 'slotSpec.targetBitWidths[]');
      if (seen.has(v)) throw new ForgeError('InvalidManifest', 'Duplicate targetBitWidths entry');
      seen.add(v);
      targetBitWidths.push(v);
    }
    return { layerStart, layerEnd, expertsPerLayer, targetBitWidths };
  }
  if (kind === 'calib_stats') {
    const shardCount = assertInt(s.shardCount, 1, 65_536, 'slotSpec.shardCount');
    const hiddenDim = assertInt(s.hiddenDim, 1, 1_048_576, 'slotSpec.hiddenDim');
    const sampleCount = assertInt(s.sampleCount, 1, 100_000_000, 'slotSpec.sampleCount');
    const wireBytes =
      BigInt(hiddenDim) * BigInt(hiddenDim) * 4n +
      BigInt(hiddenDim) * 4n +
      BigInt(FORGE_MANIFEST_WIRE_OVERHEAD_BYTES);
    if (wireBytes > BigInt(FORGE_MAX_FRAME_BYTES)) {
      throw new ForgeError(
        'FrameTooLarge',
        `calib_stats hiddenDim ${hiddenDim} requires ${wireBytes} wire bytes, exceeding ${FORGE_MAX_FRAME_BYTES}`,
      );
    }
    return { shardCount, hiddenDim, sampleCount };
  }
  if (kind === 'disagg_train') {
    if (s.byzantineMode !== 'trimmed_mean' && s.byzantineMode !== 'krum_median') {
      throw new ForgeError('InvalidManifest', 'slotSpec.byzantineMode must be trimmed_mean or krum_median');
    }
    return {
      totalParams: assertInt(s.totalParams, 1, FORGE_MAX_CHECKPOINT_PARAMS, 'slotSpec.totalParams'),
      innerSteps: assertInt(s.innerSteps, 1, 100_000, 'slotSpec.innerSteps'),
      targetQuorum: assertInt(s.targetQuorum, 1, 65_536, 'slotSpec.targetQuorum'),
      overcommitExtra: assertInt(s.overcommitExtra, 0, 65_536, 'slotSpec.overcommitExtra'),
      outerLr: assertFiniteRange(s.outerLr, 0, 100, 'slotSpec.outerLr', true, false),
      outerMomentum: assertFiniteRange(s.outerMomentum, 0, 1, 'slotSpec.outerMomentum', false, true),
      maxRounds: assertInt(s.maxRounds, 1, 1_000_000, 'slotSpec.maxRounds'),
      byzantineMode: s.byzantineMode,
      maxByzantineFraction: assertFiniteRange(s.maxByzantineFraction, 0, 0.5, 'slotSpec.maxByzantineFraction', false, true),
    };
  }
  if (typeof s.seedPrefixHex !== 'string' || !isLowerHex(s.seedPrefixHex) || s.seedPrefixHex.length < 8 || s.seedPrefixHex.length > 64 || s.seedPrefixHex.length % 2 !== 0) {
    throw new ForgeError('InvalidManifest', 'slotSpec.seedPrefixHex must be 8..64 even-length lowercase hex');
  }
  const batchCount = assertInt(s.batchCount, 1, 1_000_000, 'slotSpec.batchCount');
  const promptsPerBatch = assertInt(s.promptsPerBatch, 1, 100_000, 'slotSpec.promptsPerBatch');
  const maxTokensPerPrompt = assertInt(s.maxTokensPerPrompt, 1, 1_048_576, 'slotSpec.maxTokensPerPrompt');
  const wireBytes =
    BigInt(promptsPerBatch) * BigInt(maxTokensPerPrompt) * 4n +
    32n +
    BigInt(FORGE_MANIFEST_WIRE_OVERHEAD_BYTES);
  if (wireBytes > BigInt(FORGE_MAX_FRAME_BYTES)) {
    throw new ForgeError(
      'FrameTooLarge',
      `synthetic_batch frame (${wireBytes} bytes) exceeds ${FORGE_MAX_FRAME_BYTES} byte wire limit`,
    );
  }
  return { batchCount, promptsPerBatch, maxTokensPerPrompt, seedPrefixHex: s.seedPrefixHex };
}

export function normalizeUnsignedManifest(manifest: ForgeJobManifest): Omit<ForgeJobManifest, 'signatureHex'> {
  const rec = assertPlainRecord(manifest, MANIFEST_KEYS, 'manifest');
  if (rec.version !== FORGE_MANIFEST_VERSION) {
    throw new ForgeError('UnsupportedVersion', `Unsupported forge manifest version: ${String(rec.version)}`);
  }
  if (typeof rec.jobId !== 'string' || !JOB_ID_RE.test(rec.jobId) || rec.jobId.includes('..')) {
    throw new ForgeError('InvalidManifest', 'Invalid jobId');
  }
  if (typeof rec.modelId !== 'string' || !MODEL_ID_RE.test(rec.modelId) || rec.modelId.includes('..')) {
    throw new ForgeError('InvalidManifest', 'Invalid modelId');
  }
  if (typeof rec.modelCommitSha !== 'string' || !isLowerHex(rec.modelCommitSha, 40)) {
    throw new ForgeError('InvalidManifest', 'modelCommitSha must be 40-char lowercase hex');
  }
  if (typeof rec.weightsMerkleRoot !== 'string' || !isLowerHex(rec.weightsMerkleRoot, 64)) {
    throw new ForgeError('InvalidManifest', 'weightsMerkleRoot must be 64-char lowercase hex');
  }
  if (!isForgeWorkloadKind(rec.workloadKind)) {
    throw new ForgeError('InvalidManifest', `Invalid workloadKind: ${String(rec.workloadKind)}`);
  }
  const slotCount = assertInt(rec.slotCount, 1, FORGE_MAX_SLOTS, 'slotCount');
  const slotSpec = validateSlotSpec(rec.workloadKind, rec.slotSpec);
  if (typeof rec.bountyPerSlotUsdc !== 'bigint' || rec.bountyPerSlotUsdc <= 0n || rec.bountyPerSlotUsdc > FORGE_MAX_BOUNTY_USDC) {
    throw new ForgeError('InvalidUsdcAmount', 'bountyPerSlotUsdc must be a positive integer bigint');
  }
  if (!isNonZeroEvmAddress(rec.escrowContract)) {
    throw new ForgeError('InvalidManifest', 'escrowContract must be a non-zero EVM address');
  }
  let escrowSponsorAddress: string | undefined;
  let escrowSaltHex: string | undefined;
  if (rec.escrowSponsorAddress !== undefined || rec.escrowSaltHex !== undefined) {
    if (rec.escrowSponsorAddress === undefined || rec.escrowSaltHex === undefined) {
      throw new ForgeError('InvalidManifest', 'escrowSponsorAddress and escrowSaltHex must both be provided together');
    }
    if (!isNonZeroEvmAddress(rec.escrowSponsorAddress)) {
      throw new ForgeError('InvalidManifest', 'escrowSponsorAddress must be a non-zero EVM address');
    }
    if (typeof rec.escrowSaltHex !== 'string' || !ESCROW_SALT_RE.test(rec.escrowSaltHex)) {
      throw new ForgeError('InvalidManifest', 'escrowSaltHex must be 0x-prefixed 64-char lowercase hex');
    }
    escrowSponsorAddress = rec.escrowSponsorAddress.toLowerCase();
    escrowSaltHex = rec.escrowSaltHex;
  }
  const chainId = assertInt(rec.chainId, 1, 0xffffffff, 'chainId');
  const maxLeaseMs = assertInt(rec.maxLeaseMs, 1, MAX_LEASE_MS, 'maxLeaseMs');
  const verificationPolicy = validatePolicy(rec.verificationPolicy);
  if (!Array.isArray(rec.allowedBackends) || rec.allowedBackends.length < 1 || rec.allowedBackends.length > 3) {
    throw new ForgeError('InvalidManifest', 'allowedBackends must contain 1..3 unique backends');
  }
  const seenBackends = new Set<ForgeBackendKind>();
  const allowedBackends: ForgeBackendKind[] = [];
  for (const b of rec.allowedBackends) {
    if (!isForgeBackendKind(b) || seenBackends.has(b)) {
      throw new ForgeError('InvalidManifest', 'Invalid or duplicate allowedBackends entry');
    }
    seenBackends.add(b);
    allowedBackends.push(b);
  }
  const minFreeMemMib = assertInt(rec.minFreeMemMib, 1, 16_777_216, 'minFreeMemMib');
  let requiredPrivacyTier: ForgePrivacyTier | undefined;
  if (rec.requiredPrivacyTier !== undefined) {
    if (!isForgePrivacyTier(rec.requiredPrivacyTier)) {
      throw new ForgeError('InvalidManifest', `Invalid requiredPrivacyTier: ${String(rec.requiredPrivacyTier)}`);
    }
    requiredPrivacyTier = rec.requiredPrivacyTier;
  }
  if (verificationPolicy.requireConfidential && requiredPrivacyTier === 'public_open') {
    throw new ForgeError('InvalidManifest', 'verificationPolicy.requireConfidential=true conflicts with requiredPrivacyTier="public_open"');
  }
  if ((verificationPolicy.requireConfidential || requiredPrivacyTier === 'hardware_tee') && !verificationPolicy.requireWitness) {
    throw new ForgeError('InvalidManifest', 'requireConfidential and hardware_tee require verificationPolicy.requireWitness: true');
  }
  let requiredTeeMeasurements: string[] | undefined;
  if (rec.requiredTeeMeasurements !== undefined) {
    if (requiredPrivacyTier !== 'hardware_tee') {
      throw new ForgeError('InvalidManifest', 'requiredTeeMeasurements requires requiredPrivacyTier="hardware_tee"');
    }
    if (
      !Array.isArray(rec.requiredTeeMeasurements) ||
      rec.requiredTeeMeasurements.length < 1 ||
      rec.requiredTeeMeasurements.length > FORGE_MAX_TEE_MEASUREMENTS
    ) {
      throw new ForgeError('InvalidManifest', `requiredTeeMeasurements must contain 1..${FORGE_MAX_TEE_MEASUREMENTS} hashes`);
    }
    const seenM = new Set<string>();
    requiredTeeMeasurements = [];
    for (const m of rec.requiredTeeMeasurements) {
      if (typeof m !== 'string' || !isLowerHex(m, 64) || seenM.has(m)) {
        throw new ForgeError('InvalidManifest', 'Invalid or duplicate requiredTeeMeasurements SHA-256 entry');
      }
      seenM.add(m);
      requiredTeeMeasurements.push(m);
    }
  }
  if (typeof rec.sponsorPubKeyHex !== 'string') throw new ForgeError('InvalidManifest', 'Missing sponsorPubKeyHex');
  try { parseP256PublicKey(rec.sponsorPubKeyHex); } catch { throw new ForgeError('InvalidManifest', 'Invalid P-256 sponsorPubKeyHex'); }
  const createdAtUnix = assertInt(rec.createdAtUnix, 0, Number.MAX_SAFE_INTEGER, 'createdAtUnix');
  const expiresAtUnix = assertInt(rec.expiresAtUnix, createdAtUnix + 1, Number.MAX_SAFE_INTEGER, 'expiresAtUnix');
  if (rec.signatureHex !== undefined && (typeof rec.signatureHex !== 'string' || !isLowerHex(rec.signatureHex, 128))) {
    throw new ForgeError('InvalidSignature', 'signatureHex must be 128-char lowercase hex');
  }
  return {
    version: FORGE_MANIFEST_VERSION, jobId: rec.jobId, modelId: rec.modelId,
    modelCommitSha: rec.modelCommitSha, weightsMerkleRoot: rec.weightsMerkleRoot,
    workloadKind: rec.workloadKind, slotCount, slotSpec, bountyPerSlotUsdc: rec.bountyPerSlotUsdc,
    escrowContract: rec.escrowContract,
    ...(escrowSponsorAddress !== undefined ? { escrowSponsorAddress } : {}),
    ...(escrowSaltHex !== undefined ? { escrowSaltHex } : {}),
    chainId, maxLeaseMs, verificationPolicy,
    allowedBackends, minFreeMemMib,
    ...(requiredPrivacyTier !== undefined ? { requiredPrivacyTier } : {}),
    ...(requiredTeeMeasurements !== undefined ? { requiredTeeMeasurements } : {}),
    sponsorPubKeyHex: rec.sponsorPubKeyHex,
    createdAtUnix, expiresAtUnix,
  };
}
