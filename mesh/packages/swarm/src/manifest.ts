import { createHash } from 'node:crypto';
import { isLowerHex, isTensorFoldBackend, type TensorFoldBackend } from '@tensorfold/core';

export const SWARM_MANIFEST_VERSION = 1 as const;
export const SWARM_MAX_STAGES = 64;
export const SWARM_MAX_LAYERS = 4096;
export const SWARM_MAX_DMODEL = 1_048_576;
export const SWARM_MAGNET_PREFIX = 'tensorfold://swarm/';

const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/;
const STAGES_PARAM_RE = /^[1-9]\d*$/;
const MANIFEST_HASH_DOMAIN = 'tensorfold-swarm-manifest-v1\n';

export type SwarmManifestErrorCode =
  | 'InvalidManifest'
  | 'UnsupportedVersion'
  | 'InvalidModelId'
  | 'InvalidModelCommitSha'
  | 'InvalidTotalLayers'
  | 'InvalidDModel'
  | 'InvalidCreatedAt'
  | 'InvalidStages'
  | 'InvalidStageSpec'
  | 'NonContiguousLayers'
  | 'InvalidShardSha256'
  | 'InvalidMagnetUri';

export class SwarmManifestError extends Error {
  readonly code: SwarmManifestErrorCode;
  constructor(code: SwarmManifestErrorCode, message: string) {
    super(message);
    this.name = 'SwarmManifestError';
    this.code = code;
  }
}

export interface SwarmStageSpec {
  readonly stageIndex: number;
  readonly startLayer: number;
  readonly endLayer: number;
  readonly minVramMib: number;
  readonly preferredBackends?: readonly TensorFoldBackend[];
  readonly requiredDtypeWan: 'int8_blk64';
  readonly requiredDtypeLan: 'bf16';
  readonly weightShardSha256: string;
}

export interface SwarmManifest {
  readonly version: 1;
  readonly modelId: string;
  readonly modelCommitSha: string;
  readonly totalLayers: number;
  readonly dModel: number;
  readonly stages: readonly SwarmStageSpec[];
  readonly createdAtMs: number;
}

export interface SwarmMagnetLink {
  readonly manifestHash: string;
  readonly modelId: string;
  readonly stages: number;
}

function assertValidModelId(modelId: unknown): asserts modelId is string {
  if (typeof modelId !== 'string' || !MODEL_ID_RE.test(modelId) || modelId.includes('..')) {
    throw new SwarmManifestError('InvalidModelId', 'Invalid manifest modelId');
  }
}

function assertSafePosInt(val: unknown, max: number, code: SwarmManifestErrorCode, field: string): void {
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < 1 || val > max) {
    throw new SwarmManifestError(code, `Invalid ${field}`);
  }
}

export function validateSwarmManifest(manifest: SwarmManifest): void {
  if (manifest === null || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new SwarmManifestError('InvalidManifest', 'Manifest must be an object');
  }
  if (manifest.version !== SWARM_MANIFEST_VERSION) {
    throw new SwarmManifestError('UnsupportedVersion', `Unsupported manifest version: ${String(manifest.version)}`);
  }
  assertValidModelId(manifest.modelId);
  if (!isLowerHex(manifest.modelCommitSha, 40)) {
    throw new SwarmManifestError('InvalidModelCommitSha', 'modelCommitSha must be 40-char lowercase hex');
  }
  assertSafePosInt(manifest.totalLayers, SWARM_MAX_LAYERS, 'InvalidTotalLayers', 'totalLayers');
  assertSafePosInt(manifest.dModel, SWARM_MAX_DMODEL, 'InvalidDModel', 'dModel');
  if (typeof manifest.createdAtMs !== 'number' || !Number.isSafeInteger(manifest.createdAtMs) || manifest.createdAtMs < 0) {
    throw new SwarmManifestError('InvalidCreatedAt', 'createdAtMs must be a non-negative safe integer');
  }
  if (!Array.isArray(manifest.stages) || manifest.stages.length < 1 || manifest.stages.length > SWARM_MAX_STAGES) {
    throw new SwarmManifestError('InvalidStages', `stages must contain 1..${SWARM_MAX_STAGES} entries`);
  }
  let expectedStart = 0;
  for (let i = 0; i < manifest.stages.length; i++) {
    const s = manifest.stages[i];
    if (s === null || typeof s !== 'object' || Array.isArray(s)) {
      throw new SwarmManifestError('InvalidStageSpec', `Stage ${i} must be an object`);
    }
    if (s.stageIndex !== i) {
      throw new SwarmManifestError('InvalidStageSpec', `Stage ${i} has mismatched stageIndex ${String(s.stageIndex)}`);
    }
    if (!Number.isSafeInteger(s.startLayer) || !Number.isSafeInteger(s.endLayer) || s.startLayer < 0 || s.endLayer < s.startLayer) {
      throw new SwarmManifestError('InvalidStageSpec', `Stage ${i} has invalid layer bounds`);
    }
    if (s.startLayer !== expectedStart) {
      throw new SwarmManifestError('NonContiguousLayers', `Stage ${i} starts at ${s.startLayer}, expected ${expectedStart}`);
    }
    if (s.endLayer >= manifest.totalLayers) {
      throw new SwarmManifestError('NonContiguousLayers', `Stage ${i} endLayer ${s.endLayer} exceeds totalLayers ${manifest.totalLayers}`);
    }
    expectedStart = s.endLayer + 1;
    assertSafePosInt(s.minVramMib, Number.MAX_SAFE_INTEGER, 'InvalidStageSpec', `stages[${i}].minVramMib`);
    if (s.requiredDtypeWan !== 'int8_blk64' || s.requiredDtypeLan !== 'bf16') {
      throw new SwarmManifestError('InvalidStageSpec', `Stage ${i} has invalid required dtypes`);
    }
    if (!isLowerHex(s.weightShardSha256, 64)) {
      throw new SwarmManifestError('InvalidShardSha256', `Stage ${i} weightShardSha256 must be 64-char lowercase hex`);
    }
    if (s.preferredBackends !== undefined) {
      if (!Array.isArray(s.preferredBackends) || s.preferredBackends.length === 0) {
        throw new SwarmManifestError('InvalidStageSpec', `Stage ${i} preferredBackends must be non-empty when provided`);
      }
      const seen = new Set<string>();
      for (const b of s.preferredBackends) {
        if (!isTensorFoldBackend(b) || seen.has(b)) {
          throw new SwarmManifestError('InvalidStageSpec', `Stage ${i} has invalid or duplicate preferred backend`);
        }
        seen.add(b);
      }
    }
  }
  if (expectedStart !== manifest.totalLayers) {
    throw new SwarmManifestError('NonContiguousLayers', `Stages end at layer ${expectedStart - 1}, expected ${manifest.totalLayers - 1}`);
  }
}

export function computeManifestHash(manifest: SwarmManifest): string {
  validateSwarmManifest(manifest);
  const canonical = {
    createdAtMs: manifest.createdAtMs,
    dModel: manifest.dModel,
    modelCommitSha: manifest.modelCommitSha,
    modelId: manifest.modelId,
    stages: manifest.stages.map((s) => ({
      endLayer: s.endLayer,
      minVramMib: s.minVramMib,
      preferredBackends: s.preferredBackends ? [...s.preferredBackends] : null,
      requiredDtypeLan: s.requiredDtypeLan,
      requiredDtypeWan: s.requiredDtypeWan,
      stageIndex: s.stageIndex,
      startLayer: s.startLayer,
      weightShardSha256: s.weightShardSha256,
    })),
    totalLayers: manifest.totalLayers,
    version: manifest.version,
  };
  return createHash('sha256').update(MANIFEST_HASH_DOMAIN).update(JSON.stringify(canonical)).digest('hex');
}

export function formatSwarmMagnet(manifest: SwarmManifest): string {
  const hash = computeManifestHash(manifest);
  const encodedModel = encodeURIComponent(manifest.modelId).replace(/%2F/gi, '/').replace(/%3A/gi, ':');
  return `${SWARM_MAGNET_PREFIX}${hash}?model=${encodedModel}&stages=${manifest.stages.length}`;
}

export function parseSwarmMagnet(uri: string): SwarmMagnetLink {
  if (typeof uri !== 'string' || uri.length === 0 || uri.length > 512 || /[\s\x00-\x1f\x7f]/.test(uri)) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Magnet URI contains invalid characters or length');
  }
  if (!uri.startsWith(SWARM_MAGNET_PREFIX)) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Magnet URI must start with tensorfold://swarm/');
  }
  let parsed: URL;
  try {
    parsed = new URL(uri);
  } catch {
    throw new SwarmManifestError('InvalidMagnetUri', 'Malformed magnet URI');
  }
  if (parsed.protocol !== 'tensorfold:' || parsed.hostname !== 'swarm' || parsed.username || parsed.password || parsed.port || parsed.hash) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Magnet URI has forbidden URL components');
  }
  const rest = uri.slice(SWARM_MAGNET_PREFIX.length);
  const qIdx = rest.indexOf('?');
  if (qIdx !== 64) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Magnet URI must contain a 64-char hex hash and query');
  }
  const manifestHash = rest.slice(0, 64);
  if (!isLowerHex(manifestHash, 64)) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Invalid manifestHash in magnet URI');
  }
  const rawQuery = rest.slice(qIdx + 1);
  if (rawQuery.length === 0 || rawQuery.includes('#')) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Invalid magnet query string');
  }
  const params = new URLSearchParams(rawQuery);
  const keys = Array.from(params.keys());
  if (keys.length !== 2 || !params.has('model') || !params.has('stages')) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Magnet URI must specify exact model and stages parameters');
  }
  const modelId = params.get('model')!;
  if (!MODEL_ID_RE.test(modelId) || modelId.includes('..')) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Invalid model parameter in magnet URI');
  }
  const stagesRaw = params.get('stages')!;
  if (!STAGES_PARAM_RE.test(stagesRaw)) {
    throw new SwarmManifestError('InvalidMagnetUri', 'Invalid stages parameter in magnet URI');
  }
  const stages = Number(stagesRaw);
  if (!Number.isSafeInteger(stages) || stages < 1 || stages > SWARM_MAX_STAGES) {
    throw new SwarmManifestError('InvalidMagnetUri', 'stages parameter out of valid range');
  }
  return { manifestHash, modelId, stages };
}

export function verifyManifestMatchesMagnet(manifest: SwarmManifest, magnet: SwarmMagnetLink | string): boolean {
  try {
    const link = typeof magnet === 'string' ? parseSwarmMagnet(magnet) : magnet;
    const hash = computeManifestHash(manifest);
    return hash === link.manifestHash && manifest.modelId === link.modelId && manifest.stages.length === link.stages;
  } catch {
    return false;
  }
}
