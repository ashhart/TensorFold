import { createPublicKey } from 'node:crypto';
import {
  TF_ACT_DTYPE,
  isLowerHex,
  isTensorFoldBackend,
  parseP256PublicKey,
  type TfActDtype,
} from '@tensorfold/core';
import type { SwarmPeerDescriptor, SwarmStageState } from './placement.js';

export const WAN_RTT_THRESHOLD_MS = 15;
export const DEFAULT_PROBE_RATE = 0.05;
export const DEFAULT_EWMA_ALPHA = 0.25;
export const NEWCOMER_SAMPLE_THRESHOLD = 3;
export const DEFAULT_MAX_PEERS = 1024;
export const DEFAULT_MAX_CONSECUTIVE_FAILURES = 5;
export const DEFAULT_MAX_PENALTY_ENTRIES = 4096;

export type SwarmRouterErrorCode =
  | 'InvalidPeer'
  | 'InvalidProbeRate'
  | 'NoEligiblePeer'
  | 'PeerNotFound'
  | 'CapacityExceeded';

export class SwarmRouterError extends Error {
  readonly code: SwarmRouterErrorCode;
  constructor(code: SwarmRouterErrorCode, message: string) {
    super(message);
    this.name = 'SwarmRouterError';
    this.code = code;
  }
}

export interface PeerScoreState {
  readonly peerId: string;
  readonly ewmaRttMs: number;
  readonly ewmaHopMs: number;
  readonly tokensPerSec: number;
  readonly successes: number;
  readonly failures: number;
  readonly consecutiveFailures: number;
  readonly witnessStrikes: number;
  readonly shadowStrikes: number;
  readonly choked: boolean;
  readonly chokeReason?: string;
  readonly stageState: SwarmStageState;
  readonly lastUpdatedMs: number;
}

export interface PeerStatePatch {
  readonly stageState?: SwarmStageState;
  readonly freeMemMib?: number;
  readonly ecoMode?: boolean;
  readonly rttMs?: number;
  readonly witnessVerified?: boolean;
  readonly tokensPerSec?: number;
  readonly lastSeenMs?: number;
}

export interface HopOutcomeInput {
  readonly ok: boolean;
  readonly hopMs: number;
  readonly rttMs?: number;
  readonly tokensPerSec?: number;
  readonly witnessValid?: boolean;
  readonly draining?: boolean;
  readonly paused?: boolean;
  readonly nowMs?: number;
}

export interface RouteStageHop {
  readonly stageIndex: number;
  readonly peer: SwarmPeerDescriptor;
  readonly dtype: TfActDtype;
  readonly estimatedHopRttMs: number;
  readonly optimisticProbe: boolean;
  readonly score: number;
}

export interface SwarmRoute {
  readonly manifestHash: string;
  readonly hops: readonly RouteStageHop[];
  readonly optimisticStageIndex: number | null;
  readonly totalEstimatedRttMs: number;
}

export interface SelectRouteOptions {
  readonly rng?: () => number;
  readonly probeRate?: number;
  readonly excludePeers?: ReadonlySet<string>;
  readonly nowMs?: number;
  readonly maxPeerStalenessMs?: number;
}

export interface SwarmRouterOptions {
  readonly ewmaAlpha?: number;
  readonly maxPeers?: number;
  readonly maxConsecutiveFailures?: number;
  readonly maxPenaltyEntries?: number;
  readonly regionRttMs?: (fromRegion: string, toRegion: string) => number;
}

export interface ResolvedSwarmRouterOptions {
  readonly alpha: number;
  readonly maxPeers: number;
  readonly maxConsecutiveFailures: number;
  readonly maxPenaltyEntries: number;
  readonly regionRttMs?: (fromRegion: string, toRegion: string) => number;
}

export function resolveSwarmRouterOptions(options: SwarmRouterOptions = {}): ResolvedSwarmRouterOptions {
  const alpha = options.ewmaAlpha ?? DEFAULT_EWMA_ALPHA;
  const maxPeers = options.maxPeers ?? DEFAULT_MAX_PEERS;
  const maxConsecutiveFailures = options.maxConsecutiveFailures ?? DEFAULT_MAX_CONSECUTIVE_FAILURES;
  const maxPenaltyEntries = options.maxPenaltyEntries ?? DEFAULT_MAX_PENALTY_ENTRIES;
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha > 1) {
    throw new SwarmRouterError('InvalidPeer', 'ewmaAlpha must be in (0, 1]');
  }
  if (!Number.isSafeInteger(maxPeers) || maxPeers < 1) {
    throw new SwarmRouterError('InvalidPeer', 'maxPeers must be a positive safe integer');
  }
  if (!Number.isSafeInteger(maxConsecutiveFailures) || maxConsecutiveFailures < 1) {
    throw new SwarmRouterError('InvalidPeer', 'maxConsecutiveFailures must be a positive safe integer');
  }
  if (!Number.isSafeInteger(maxPenaltyEntries) || maxPenaltyEntries < 1) {
    throw new SwarmRouterError('InvalidPeer', 'maxPenaltyEntries must be a positive safe integer');
  }
  return { alpha, maxPeers, maxConsecutiveFailures, maxPenaltyEntries, regionRttMs: options.regionRttMs };
}

export interface MutablePeerRecord {
  peer: SwarmPeerDescriptor;
  score: {
    ewmaRttMs: number;
    ewmaHopMs: number;
    tokensPerSec: number;
    successes: number;
    failures: number;
    consecutiveFailures: number;
    witnessStrikes: number;
    shadowStrikes: number;
    choked: boolean;
    chokeReason?: string;
    stageState: SwarmStageState;
    lastUpdatedMs: number;
  };
}

export function selectHopDtype(rttMs: number): TfActDtype {
  if (!Number.isFinite(rttMs) || rttMs < 0) return TF_ACT_DTYPE.INT8_BLK64;
  return rttMs < WAN_RTT_THRESHOLD_MS ? TF_ACT_DTYPE.BF16 : TF_ACT_DTYPE.INT8_BLK64;
}

export function validateStageState(state: unknown): asserts state is SwarmStageState {
  if (state !== 'active' && state !== 'draining' && state !== 'paused') {
    throw new SwarmRouterError('InvalidPeer', `Invalid stageState: ${String(state)}`);
  }
}

export function validatePeerStatePatch(patch: PeerStatePatch): void {
  if (patch.stageState !== undefined) validateStageState(patch.stageState);
  if (patch.freeMemMib !== undefined && (!Number.isFinite(patch.freeMemMib) || patch.freeMemMib < 0)) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid freeMemMib in patch');
  }
  if (patch.rttMs !== undefined && (!Number.isFinite(patch.rttMs) || patch.rttMs < 0)) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid rttMs in patch');
  }
  if (patch.tokensPerSec !== undefined && (!Number.isFinite(patch.tokensPerSec) || patch.tokensPerSec < 0)) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid tokensPerSec in patch');
  }
  if (patch.lastSeenMs !== undefined && (!Number.isFinite(patch.lastSeenMs) || patch.lastSeenMs < 0)) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid lastSeenMs in patch');
  }
}

export function validatePeerDescriptor(peer: SwarmPeerDescriptor): void {
  if (!peer || typeof peer.peerId !== 'string' || peer.peerId.length === 0 || peer.peerId.length > 128) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid peerId');
  }
  if (typeof peer.endpoint !== 'string' || peer.endpoint.length === 0 || peer.endpoint.length > 512) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid endpoint');
  }
  if (!isTensorFoldBackend(peer.backend)) {
    throw new SwarmRouterError('InvalidPeer', `Invalid backend: ${String(peer.backend)}`);
  }
  if (typeof peer.region !== 'string' || peer.region.length === 0 || peer.region.length > 64) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid region');
  }
  if (!Number.isSafeInteger(peer.stageIndex) || peer.stageIndex < 0) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid stageIndex');
  }
  validateStageState(peer.stageState);
  if (!Number.isFinite(peer.freeMemMib) || peer.freeMemMib < 0) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid freeMemMib');
  }
  if (!Number.isFinite(peer.rttMs) || peer.rttMs < 0) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid rttMs');
  }
  if (!Number.isFinite(peer.tokensPerSec) || peer.tokensPerSec < 0) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid tokensPerSec');
  }
  if (!Number.isFinite(peer.lastSeenMs) || peer.lastSeenMs < 0) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid lastSeenMs');
  }
  try {
    parseP256PublicKey(peer.signingPubkeyHex);
  } catch {
    throw new SwarmRouterError('InvalidPeer', 'Invalid P-256 signingPubkeyHex');
  }
  if (peer.expectedWitnessDigestHex !== undefined && !isLowerHex(peer.expectedWitnessDigestHex, 64)) {
    throw new SwarmRouterError('InvalidPeer', 'Invalid expectedWitnessDigestHex');
  }
  if (peer.witnessPublicKeyPem !== undefined) {
    if (typeof peer.witnessPublicKeyPem !== 'string' || peer.witnessPublicKeyPem.trim().length === 0) {
      throw new SwarmRouterError('InvalidPeer', 'Invalid witnessPublicKeyPem');
    }
    try {
      const key = createPublicKey(peer.witnessPublicKeyPem);
      if (key.asymmetricKeyType !== 'ec' || key.asymmetricKeyDetails?.namedCurve !== 'prime256v1') {
        throw new Error('not P-256');
      }
    } catch {
      throw new SwarmRouterError('InvalidPeer', 'Invalid P-256 witnessPublicKeyPem');
    }
  }
}

export function clampUnit(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  return value >= 1 ? 0.999999999 : value;
}
