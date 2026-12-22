import { isTensorFoldBackend, type TensorFoldBackend } from '@tensorfold/core';
import { validateSwarmManifest, type SwarmManifest, type SwarmStageSpec } from './manifest.js';

export type SwarmStageState = 'active' | 'draining' | 'paused';

export const DEFAULT_ECO_MEM_MULTIPLIER = 1.25;

export interface SwarmPeerDescriptor {
  readonly peerId: string;
  readonly endpoint: string;
  readonly backend: TensorFoldBackend;
  readonly region: string;
  readonly stageIndex: number;
  readonly stageState: SwarmStageState;
  readonly freeMemMib: number;
  readonly ecoMode: boolean;
  readonly rttMs: number;
  readonly witnessVerified: boolean;
  readonly signingPubkeyHex: string;
  readonly expectedWitnessDigestHex?: string;
  readonly witnessPublicKeyPem?: string;
  readonly tokensPerSec: number;
  readonly lastSeenMs: number;
}

export interface ReplicaCountOptions {
  readonly nowMs?: number;
  readonly maxPeerStalenessMs?: number;
}

export interface SelectRarestStageInput {
  readonly manifest: SwarmManifest;
  readonly peers: readonly SwarmPeerDescriptor[];
  readonly candidateFreeMemMib: number;
  readonly candidateBackend: TensorFoldBackend;
  readonly ecoMode: boolean;
  readonly ecoMemMultiplier?: number;
  readonly strictBackendFilter?: boolean;
  readonly nowMs?: number;
  readonly maxPeerStalenessMs?: number;
}

export interface StagePlacementDecision {
  readonly stageIndex: number;
  readonly stage: SwarmStageSpec;
  readonly activeReplicaCount: number;
  readonly preferredBackendMatch: boolean;
  readonly effectiveRequiredVramMib: number;
  readonly replicaCountsByStage: readonly number[];
}

export class SwarmPlacementError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SwarmPlacementError';
  }
}

function hasFinitePeerMetrics(peer: SwarmPeerDescriptor): boolean {
  return (
    Number.isFinite(peer.lastSeenMs) && peer.lastSeenMs >= 0 &&
    Number.isFinite(peer.freeMemMib) && peer.freeMemMib >= 0 &&
    Number.isFinite(peer.rttMs) && peer.rttMs >= 0 &&
    Number.isFinite(peer.tokensPerSec) && peer.tokensPerSec >= 0
  );
}

export function countActiveReplicasByStage(
  manifest: SwarmManifest,
  peers: readonly SwarmPeerDescriptor[],
  options: ReplicaCountOptions = {},
): number[] {
  validateSwarmManifest(manifest);
  const { nowMs, maxPeerStalenessMs } = options;
  if (nowMs !== undefined && (!Number.isFinite(nowMs) || nowMs < 0)) {
    throw new SwarmPlacementError('nowMs must be a finite non-negative number');
  }
  if (maxPeerStalenessMs !== undefined && (!Number.isFinite(maxPeerStalenessMs) || maxPeerStalenessMs < 0)) {
    throw new SwarmPlacementError('maxPeerStalenessMs must be a finite non-negative number');
  }
  const freshestByPeer = new Map<string, SwarmPeerDescriptor>();
  for (const peer of peers) {
    if (!peer || typeof peer.peerId !== 'string' || peer.peerId.length === 0 || !hasFinitePeerMetrics(peer)) {
      continue;
    }
    const existing = freshestByPeer.get(peer.peerId);
    if (!existing || peer.lastSeenMs > existing.lastSeenMs) {
      freshestByPeer.set(peer.peerId, peer);
    }
  }
  const counts = new Array<number>(manifest.stages.length).fill(0);
  for (const peer of freshestByPeer.values()) {
    if (peer.stageState !== 'active' || !peer.witnessVerified) continue;
    if (!Number.isInteger(peer.stageIndex) || peer.stageIndex < 0 || peer.stageIndex >= manifest.stages.length) {
      continue;
    }
    if (nowMs !== undefined && maxPeerStalenessMs !== undefined && nowMs - peer.lastSeenMs > maxPeerStalenessMs) {
      continue;
    }
    counts[peer.stageIndex] = counts[peer.stageIndex]! + 1;
  }
  return counts;
}

function backendPreferenceRank(stage: SwarmStageSpec, backend: TensorFoldBackend): number {
  if (!stage.preferredBackends || stage.preferredBackends.length === 0) return Number.MAX_SAFE_INTEGER;
  const idx = stage.preferredBackends.indexOf(backend);
  return idx === -1 ? Number.MAX_SAFE_INTEGER : idx;
}

export function selectRarestStage(input: SelectRarestStageInput): StagePlacementDecision | null {
  validateSwarmManifest(input.manifest);
  if (!Number.isFinite(input.candidateFreeMemMib) || input.candidateFreeMemMib < 0) {
    throw new SwarmPlacementError('candidateFreeMemMib must be a finite non-negative number');
  }
  if (!isTensorFoldBackend(input.candidateBackend)) {
    throw new SwarmPlacementError(`Unsupported candidateBackend: ${String(input.candidateBackend)}`);
  }
  const multiplier = input.ecoMemMultiplier ?? DEFAULT_ECO_MEM_MULTIPLIER;
  if (!Number.isFinite(multiplier) || multiplier < 1) {
    throw new SwarmPlacementError('ecoMemMultiplier must be a finite number >= 1');
  }
  const counts = countActiveReplicasByStage(input.manifest, input.peers, {
    nowMs: input.nowMs,
    maxPeerStalenessMs: input.maxPeerStalenessMs,
  });

  const candidates: Array<{
    stage: SwarmStageSpec;
    replicas: number;
    rank: number;
    requiredVram: number;
  }> = [];

  for (const stage of input.manifest.stages) {
    const requiredVram = input.ecoMode ? Math.ceil(stage.minVramMib * multiplier) : stage.minVramMib;
    if (input.candidateFreeMemMib < requiredVram) continue;
    const rank = backendPreferenceRank(stage, input.candidateBackend);
    if (input.strictBackendFilter && stage.preferredBackends && rank === Number.MAX_SAFE_INTEGER) {
      continue;
    }
    candidates.push({
      stage,
      replicas: counts[stage.stageIndex]!,
      rank,
      requiredVram,
    });
  }

  if (candidates.length === 0) return null;

  candidates.sort((a, b) => {
    if (a.replicas !== b.replicas) return a.replicas - b.replicas;
    if (a.rank !== b.rank) return a.rank - b.rank;
    return a.stage.stageIndex - b.stage.stageIndex;
  });

  const chosen = candidates[0]!;
  return {
    stageIndex: chosen.stage.stageIndex,
    stage: chosen.stage,
    activeReplicaCount: chosen.replicas,
    preferredBackendMatch: chosen.rank !== Number.MAX_SAFE_INTEGER,
    effectiveRequiredVramMib: chosen.requiredVram,
    replicaCountsByStage: counts,
  };
}
