import {
  FORGE_MAGNET_PREFIX, computeForgeManifestHash, effectiveRequiredPrivacyTier,
  isForgeBackendKind, isNonZeroEvmAddress,
  type ForgeBackendKind, type ForgeJobManifest, type ForgePrivacyTier,
  type ForgeStageState, type ForgeWorkloadKind,
} from '@tensorfold/forge';
import { AdapterValidationError } from './header-utils.js';

export const ANTSEED_FORGE_PROTOCOL = 'forge-bridge/v1';
export const ANTSEED_FORGE_CAPABILITIES = [
  'forge.compute.v1', 'forge.quant.v1', 'forge.diloco.v1', 'forge.escrow.base-usdc.v1',
] as const;
export const DEFAULT_BASE_CHAIN_ID = 8453;

export type AntseedForgeCapability = (typeof ANTSEED_FORGE_CAPABILITIES)[number];

export interface ForgeJobProgressLike {
  readonly jobHash: string;
  readonly jobId: string;
  readonly workloadKind: ForgeWorkloadKind;
  readonly open: number;
  readonly leased: number;
  readonly completed: number;
  readonly totalSlots: number;
  readonly currentRound: number;
  readonly maxRounds: number;
  readonly completedRounds?: number;
  readonly jobCompleted: boolean;
  readonly payoutReadySlots?: number;
  readonly payoutReady?: boolean;
  readonly currentCheckpointSha256?: string;
  readonly chokedWorkersCount: number;
}

export interface ForgeCoordinatorLike {
  listManifests(includeInactive?: boolean): readonly ForgeJobManifest[];
  getManifest?(jobHash: string): ForgeJobManifest | undefined;
  getJobProgress(jobHash: string): ForgeJobProgressLike;
  getStageState?(): ForgeStageState;
}

export interface AntseedForgeJobDescriptor {
  readonly magnetUri: string;
  readonly manifestHash: string;
  readonly jobId: string;
  readonly modelId: string;
  readonly modelCommitSha: string;
  readonly workloadKind: ForgeWorkloadKind;
  readonly slotCount: number;
  readonly bountyPerSlotUsdc: string;
  readonly escrowContract: string;
  readonly chainId: number;
  readonly allowedBackends: readonly ForgeBackendKind[];
  readonly minFreeMemMib: number;
  readonly requiredPrivacyTier: ForgePrivacyTier;
  readonly requiredTeeMeasurements?: readonly string[];
  readonly completedRounds?: number;
  readonly expiresAtUnix: number;
}

interface AntseedForgeAdvertisementBase {
  readonly id: string;
  readonly network: 'antseed';
  readonly protocol: typeof ANTSEED_FORGE_PROTOCOL;
  readonly capabilities: readonly AntseedForgeCapability[];
  readonly workerBackends: readonly ForgeBackendKind[];
  readonly privacyBoundary: string;
  readonly magnetUris: readonly string[];
  readonly jobs: readonly AntseedForgeJobDescriptor[];
}

export interface AntseedForgeAdvertisement extends AntseedForgeAdvertisementBase {
  readonly escrowContract: string;
  readonly chainId: number;
}

export interface AntseedForgeMultiAdvertisement extends AntseedForgeAdvertisementBase {
  readonly multiEscrow: true;
  readonly descriptors: readonly AntseedForgeAdvertisement[];
}

export interface AntseedForgeAdapterOptions {
  readonly serviceId?: string;
  readonly workerBackends?: readonly ForgeBackendKind[];
  readonly escrowContract?: string;
  readonly chainId?: number;
  readonly stageState?: ForgeStageState;
  readonly retryAfterSeconds?: number;
  readonly allowedHosts?: readonly string[];
}

export interface AntseedForgeHandlerOptions {
  readonly workerBackends?: readonly ForgeBackendKind[];
  readonly escrowContract?: string;
  readonly chainId?: number;
  readonly allowedHosts?: readonly string[];
  readonly getStageState?: () => ForgeStageState;
}

export interface EscrowChainGroup {
  readonly escrowContract: string;
  readonly chainId: number;
  readonly manifests: ForgeJobManifest[];
}

export interface DescriptorQueryFilter {
  readonly escrowContract?: string;
  readonly chainId?: number;
}

const STRICT_UINT_RE = /^[1-9]\d{0,9}$/;

export function validateBackends(backends: readonly ForgeBackendKind[]): ForgeBackendKind[] {
  if (!Array.isArray(backends) || backends.length < 1 || backends.length > 3) {
    throw new AdapterValidationError('InvalidBackends', 'workerBackends must contain 1..3 unique backends');
  }
  const seen = new Set<ForgeBackendKind>();
  const out: ForgeBackendKind[] = [];
  for (const b of backends) {
    if (!isForgeBackendKind(b) || seen.has(b)) {
      throw new AdapterValidationError('InvalidBackends', `Invalid or duplicate Forge backend: ${String(b)}`);
    }
    seen.add(b);
    out.push(b);
  }
  return out;
}

export function validateChainId(chainId: number): number {
  if (typeof chainId !== 'number' || !Number.isSafeInteger(chainId) || chainId < 1 || chainId > 0xffffffff) {
    throw new AdapterValidationError('InvalidChainId', 'chainId must be a positive uint32 integer');
  }
  return chainId;
}

export function validateEscrow(escrowContract: string): string {
  if (typeof escrowContract !== 'string' || !isNonZeroEvmAddress(escrowContract)) {
    throw new AdapterValidationError('InvalidEscrowContract', 'escrowContract must be a non-zero EVM address');
  }
  return escrowContract;
}

export function validateRetryAfter(retry: unknown): number {
  if (typeof retry !== 'number' || !Number.isFinite(retry) || !Number.isSafeInteger(retry) || retry < 1 || retry > 3600) {
    throw new AdapterValidationError('InvalidRetryAfter', 'retryAfterSeconds must be an integer in 1..3600');
  }
  return retry;
}

export function summarizeManifest(manifest: ForgeJobManifest): AntseedForgeJobDescriptor {
  const manifestHash = computeForgeManifestHash(manifest);
  return {
    magnetUri: `${FORGE_MAGNET_PREFIX}${manifestHash}?kind=${manifest.workloadKind}&slots=${manifest.slotCount}`,
    manifestHash, jobId: manifest.jobId, modelId: manifest.modelId, modelCommitSha: manifest.modelCommitSha,
    workloadKind: manifest.workloadKind, slotCount: manifest.slotCount,
    bountyPerSlotUsdc: manifest.bountyPerSlotUsdc.toString(10),
    escrowContract: manifest.escrowContract, chainId: manifest.chainId,
    allowedBackends: [...manifest.allowedBackends], minFreeMemMib: manifest.minFreeMemMib,
    requiredPrivacyTier: effectiveRequiredPrivacyTier(manifest),
    ...(manifest.requiredTeeMeasurements !== undefined ? { requiredTeeMeasurements: [...manifest.requiredTeeMeasurements] } : {}),
    expiresAtUnix: manifest.expiresAtUnix,
  };
}

export function buildAdapterJobEntry(manifest: ForgeJobManifest, progress: ForgeJobProgressLike) {
  const completedRounds = progress.completedRounds ?? 0;
  return {
    ...summarizeManifest(manifest),
    completedRounds,
    progress: {
      open: progress.open, leased: progress.leased, completed: progress.completed, totalSlots: progress.totalSlots,
      currentRound: progress.currentRound, maxRounds: progress.maxRounds, completedRounds, jobCompleted: progress.jobCompleted,
      ...(progress.payoutReadySlots !== undefined ? { payoutReadySlots: progress.payoutReadySlots } : {}),
      ...(progress.payoutReady !== undefined ? { payoutReady: progress.payoutReady } : {}),
      ...(progress.currentCheckpointSha256 !== undefined ? { currentCheckpointSha256: progress.currentCheckpointSha256 } : {}),
      chokedWorkersCount: progress.chokedWorkersCount,
    },
  };
}

export function groupManifestsByEscrowChain(manifests: readonly ForgeJobManifest[]): EscrowChainGroup[] {
  const map = new Map<string, EscrowChainGroup>();
  for (const m of manifests) {
    const escrow = validateEscrow(m.escrowContract);
    const chainId = validateChainId(m.chainId);
    const key = `${chainId}:${escrow.toLowerCase()}`;
    const group = map.get(key) ?? { escrowContract: escrow, chainId, manifests: [] };
    if (!map.has(key)) map.set(key, group);
    group.manifests.push(m);
  }
  return Array.from(map.values()).sort((a, b) =>
    a.chainId !== b.chainId ? a.chainId - b.chainId : a.escrowContract.toLowerCase().localeCompare(b.escrowContract.toLowerCase()),
  );
}

export function parseDescriptorQueryFilter(url: URL): DescriptorQueryFilter | string {
  const escrows = url.searchParams.getAll('escrowContract');
  const chains = url.searchParams.getAll('chainId');
  if (escrows.length > 1) return 'Duplicate escrowContract query parameter';
  if (chains.length > 1) return 'Duplicate chainId query parameter';
  let escrowContract: string | undefined;
  if (escrows.length === 1) {
    if (!isNonZeroEvmAddress(escrows[0]!)) return 'Invalid escrowContract query parameter';
    escrowContract = escrows[0]!;
  }
  let chainId: number | undefined;
  if (chains.length === 1) {
    const parsed = STRICT_UINT_RE.test(chains[0]!) ? Number(chains[0]!) : -1;
    if (!Number.isSafeInteger(parsed) || parsed < 1 || parsed > 0xffffffff) return 'Invalid chainId query parameter';
    chainId = parsed;
  }
  return { escrowContract, chainId };
}
