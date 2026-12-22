import type {
  EngineE2eKeyAnnouncement,
  LookupFn,
  TensorFoldBackend,
  TensorFoldCapabilities,
  TensorFoldEngineClient,
  VerifiedWitnessDocument,
  ZeroLogLogger,
} from '@tensorfold/core';
import type { ComputeWindowMode, SwarmStageState } from '@tensorfold/swarm';
import type { ServeBackendKind, ServeBackendTarget } from './config.js';

export type HeaderStageState = 'STAGE_ACTIVE' | 'STAGE_DRAINING' | 'STAGE_PAUSED';

export interface BackendRuntimeState {
  readonly target: ServeBackendTarget;
  readonly client: TensorFoldEngineClient | null;
  readonly swarmManifestHash?: string;
  healthy: boolean;
  capabilities: TensorFoldCapabilities | null;
  witness: VerifiedWitnessDocument | null;
  e2eKey: EngineE2eKeyAnnouncement | null;
  lastWitnessDigest?: string | null;
  lastInstanceId?: string | null;
  inflight: number;
  latencyMs: number | null;
  lastProbedAtMs: number;
  consecutiveFailures: number;
  nextProbeAtMs: number;
  lastError?: string;
}

export interface BackendSnapshot {
  readonly id: string;
  readonly kind: ServeBackendKind;
  readonly backend: TensorFoldBackend;
  readonly models: readonly string[];
  readonly healthy: boolean;
  readonly stageState: SwarmStageState;
  readonly mode: ComputeWindowMode;
  readonly inflight: number;
  readonly maxInflight: number;
  readonly latencyMs: number | null;
  readonly witnessDigest: string | null;
  readonly confidential: boolean;
  readonly executionWitness: boolean;
  readonly e2eV4: boolean;
  readonly e2eV4KeyExchange: boolean;
  readonly tfActV1: boolean;
  readonly swarmManifestHash?: string;
  readonly lastError?: string;
}

export interface PoolSnapshot {
  readonly stageState: SwarmStageState;
  readonly headerStageState: HeaderStageState;
  readonly activeBackends: number;
  readonly totalBackends: number;
  readonly totalInflight: number;
  readonly backends: readonly BackendSnapshot[];
}

export interface BackendPoolOptions {
  readonly now?: () => number;
  readonly lookup?: LookupFn;
  readonly logger?: ZeroLogLogger;
}

export interface BackendLease {
  readonly id: string;
  readonly target: ServeBackendTarget;
  readonly backend: TensorFoldBackend;
  readonly capabilities: TensorFoldCapabilities | null;
  readonly witness: VerifiedWitnessDocument | null;
  readonly stageState: SwarmStageState;
  readonly headerStageState: HeaderStageState;
  release(): void;
}

export type AcquireFailureReason =
  | 'model_not_found'
  | 'backend_not_found'
  | 'e2e_unavailable'
  | 'e2e_affinity_required'
  | 'draining'
  | 'paused'
  | 'overloaded'
  | 'unhealthy';

export interface AcquireBackendOptions {
  readonly backendId?: string;
  readonly witnessDigest?: string;
  readonly instanceId?: string;
  readonly requireE2e?: boolean;
}

export type AcquireBackendResult =
  | { readonly ok: true; readonly lease: BackendLease }
  | { readonly ok: false; readonly reason: AcquireFailureReason; readonly stageState: SwarmStageState };

export interface SelectedWitnessResult {
  readonly id: string;
  readonly backend: TensorFoldBackend;
  readonly witness: VerifiedWitnessDocument;
  readonly stageState: SwarmStageState;
}

export interface SelectedE2eKeyResult {
  readonly id: string;
  readonly backend: TensorFoldBackend;
  readonly announcement: EngineE2eKeyAnnouncement;
  readonly witnessDigest: string | null;
  readonly stageState: SwarmStageState;
}
