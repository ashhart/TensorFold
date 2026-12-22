import type { ForgePrivacyTier } from './privacy-tier.js';
import type { ForgeBackendKind, ForgeWorkloadKind } from './types.js';

export interface ForgeVerificationPolicy {
  readonly maxProxyErr?: number;
  readonly maxPlainErr?: number;
  readonly maxHeldoutErr?: number;
  readonly maxGradL2Norm?: number;
  readonly minGradL2Norm?: number;
  readonly requireHeldoutChallenge: boolean;
  readonly requireWitness: boolean;
  readonly requireConfidential: boolean;
  readonly minQuorumVerifiers: number;
}

export interface QuantSliceSlotSpec {
  readonly kind?: 'quant_slice';
  readonly layerStart: number;
  readonly layerEnd: number;
  readonly expertsPerLayer: number;
  readonly targetBitWidths: readonly number[];
}

export interface CalibStatsSlotSpec {
  readonly kind?: 'calib_stats';
  readonly shardCount: number;
  readonly hiddenDim: number;
  readonly sampleCount: number;
}

export interface DisaggTrainSlotSpec {
  readonly kind?: 'disagg_train';
  readonly totalParams: number;
  readonly innerSteps: number;
  readonly targetQuorum: number;
  readonly overcommitExtra: number;
  readonly outerLr: number;
  readonly outerMomentum: number;
  readonly maxRounds: number;
  readonly byzantineMode: 'trimmed_mean' | 'krum_median';
  readonly maxByzantineFraction: number;
}

export interface SyntheticBatchSlotSpec {
  readonly kind?: 'synthetic_batch';
  readonly batchCount: number;
  readonly promptsPerBatch: number;
  readonly maxTokensPerPrompt: number;
  readonly seedPrefixHex: string;
}

export type ForgeSlotSpec =
  | QuantSliceSlotSpec
  | CalibStatsSlotSpec
  | DisaggTrainSlotSpec
  | SyntheticBatchSlotSpec;

export interface ForgeJobManifest {
  readonly version: 1;
  readonly jobId: string;
  readonly modelId: string;
  readonly modelCommitSha: string;
  readonly weightsMerkleRoot: string;
  readonly workloadKind: ForgeWorkloadKind;
  readonly slotCount: number;
  readonly slotSpec: ForgeSlotSpec;
  readonly bountyPerSlotUsdc: bigint;
  readonly escrowContract: string;
  readonly escrowSponsorAddress?: string;
  readonly escrowSaltHex?: string;
  readonly chainId: number;
  readonly maxLeaseMs: number;
  readonly verificationPolicy: ForgeVerificationPolicy;
  readonly allowedBackends: readonly ForgeBackendKind[];
  readonly minFreeMemMib: number;
  readonly requiredPrivacyTier?: ForgePrivacyTier;
  readonly requiredTeeMeasurements?: readonly string[];
  readonly sponsorPubKeyHex: string;
  readonly createdAtUnix: number;
  readonly expiresAtUnix: number;
  readonly signatureHex?: string;
}
