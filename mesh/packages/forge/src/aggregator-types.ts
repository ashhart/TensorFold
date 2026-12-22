import type { ForgePayoutAttestation } from './eip712.js';
import type { ForgeJobManifest } from './manifest.js';
import type { ByzantineAggregationMode } from './aggregator-math.js';

export interface StreamingDiLoCoOptions {
  readonly manifest: ForgeJobManifest;
  readonly manifestHash?: string;
  readonly initialWeights: Float32Array;
  readonly outerLr?: number;
  readonly outerMomentum?: number;
  readonly byzantineMode?: ByzantineAggregationMode;
  readonly maxByzantineFraction?: number;
  readonly cosineThreshold?: number;
  readonly normRatioLimit?: number;
  readonly minNormRatio?: number;
  readonly targetQuorum?: number;
}

export interface RoundSubmission {
  readonly workerAnonId: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly delta: Float32Array;
  readonly attestation: ForgePayoutAttestation;
}

export interface DiLoCoRoundResult {
  readonly roundIndex: number;
  readonly checkpointSha256: string;
  readonly acceptedWorkers: readonly string[];
  readonly acceptedAttestations: readonly ForgePayoutAttestation[];
  readonly rejectedByzantineWorkers: readonly string[];
  readonly aggregateL2Norm: number;
  readonly weightsSnapshot: Float32Array;
}

export type SubmitGradientResult =
  | { readonly accepted: true; readonly finalized: false; readonly roundIndex: number; readonly submittedCount: number; readonly targetQuorum: number }
  | { readonly accepted: true; readonly finalized: true; readonly roundIndex: number; readonly result: DiLoCoRoundResult }
  | {
      readonly accepted: false;
      readonly finalized: false;
      readonly aborted?: true;
      readonly rejectedByzantineWorkers?: readonly string[];
      readonly reason: string;
    };

export interface PreparedGradientTransition {
  readonly outcome: SubmitGradientResult;
  readonly commit: () => void;
  readonly abort: () => void;
}
