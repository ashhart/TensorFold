import type { BoundedNonceCache } from '@tensorfold/privacy';
import { FORGE_MAX_VERIFIERS, computeForgeManifestHash, type DisaggTrainSlotSpec } from './manifest.js';
import type { ForgeJobPipelineConfig } from './runtime.js';
import type { NormalizedPipeline } from './runtime-commit.js';
import { DEFAULT_VERIFIER_TIMEOUT_MS, MAX_VERIFIER_TIMEOUT_MS } from './runtime-quorum.js';
import { ForgeError } from './types.js';
import type { ForgeVerifier } from './verifier.js';

export function validateAndBuildPipeline(config: ForgeJobPipelineConfig): {
  readonly jobHash: string;
  readonly normalized: NormalizedPipeline;
} {
  const jobHash = computeForgeManifestHash(config.manifest);
  if (config.verifiers !== undefined && config.verifier !== undefined) {
    throw new ForgeError('InvalidInput', 'Specify either verifier or verifiers, not both');
  }
  let verifierList: ForgeVerifier[];
  if (config.verifiers !== undefined) {
    if (!Array.isArray(config.verifiers) || config.verifiers.length === 0) {
      throw new ForgeError('InvalidInput', 'Pipeline verifiers must be a non-empty array');
    }
    verifierList = [...config.verifiers];
  } else if (config.verifier !== undefined) {
    verifierList = [config.verifier];
  } else {
    throw new ForgeError('InvalidInput', 'Pipeline requires verifier or verifiers');
  }

  const verifierTimeoutMs = config.verifierTimeoutMs ?? DEFAULT_VERIFIER_TIMEOUT_MS;
  if (!Number.isSafeInteger(verifierTimeoutMs) || verifierTimeoutMs < 1 || verifierTimeoutMs > MAX_VERIFIER_TIMEOUT_MS) {
    throw new ForgeError('InvalidInput', `verifierTimeoutMs must be an integer in [1, ${MAX_VERIFIER_TIMEOUT_MS}]`);
  }

  const minQuorum = config.manifest.verificationPolicy.minQuorumVerifiers;
  if (verifierList.length < minQuorum) {
    throw new ForgeError(
      'InvalidInput',
      `Pipeline requires at least ${minQuorum} verifiers for minQuorumVerifiers (got ${verifierList.length})`,
    );
  }
  if (verifierList.length > FORGE_MAX_VERIFIERS) {
    throw new ForgeError('InvalidInput', `Pipeline supports at most ${FORGE_MAX_VERIFIERS} verifiers`);
  }

  const seenPubKeys = new Set<string>();
  const seenCaches = new Set<BoundedNonceCache>();
  const expectedEscrowId = verifierList[0]!.escrowJobIdBytes32;
  const expectedReceiptExpiry = verifierList[0]!.receiptExpiryUnix;
  const seenEvmAddrs = new Set<string>();
  let evmSignerCount = 0;

  for (const v of verifierList) {
    if (v.manifestHash !== jobHash) {
      throw new ForgeError('InvalidManifest', 'Verifier manifestHash does not match pipeline manifest');
    }
    if (seenPubKeys.has(v.verifierPubKeyHex)) {
      throw new ForgeError('InvalidInput', 'Duplicate verifierPubKeyHex in pipeline verifiers');
    }
    seenPubKeys.add(v.verifierPubKeyHex);
    if (seenCaches.has(v.nonceCache)) {
      throw new ForgeError('InvalidInput', 'Verifiers in a quorum pipeline must use distinct nonceCache instances');
    }
    seenCaches.add(v.nonceCache);
    if (v.escrowJobIdBytes32 !== expectedEscrowId) {
      throw new ForgeError('InvalidManifest', 'Verifiers have mismatched escrowJobIdBytes32');
    }
    if (v.receiptExpiryUnix !== expectedReceiptExpiry) {
      throw new ForgeError('InvalidInput', 'Verifiers have mismatched receiptExpiryUnix');
    }
    if (v.hasEvmSigner) {
      evmSignerCount++;
      if (config.requireOnChainQuorum === true && v.evmSignerAddress !== undefined) {
        if (seenEvmAddrs.has(v.evmSignerAddress)) {
          throw new ForgeError('InvalidInput', 'Duplicate evmSignerAddress across verifiers under requireOnChainQuorum');
        }
        seenEvmAddrs.add(v.evmSignerAddress);
      }
    }
  }

  if (config.requireOnChainQuorum === true && evmSignerCount < minQuorum) {
    throw new ForgeError(
      'InvalidInput',
      `requireOnChainQuorum requires at least ${minQuorum} verifiers with evmSigner configured (got ${evmSignerCount})`,
    );
  }
  if (config.manifest.workloadKind === 'disagg_train' && !config.aggregator) {
    throw new ForgeError('InvalidInput', 'disagg_train pipeline requires a StreamingDiLoCoAggregator');
  }
  if (config.aggregator) {
    if (config.aggregator.manifestHash !== jobHash) {
      throw new ForgeError('InvalidManifest', 'Aggregator manifestHash does not match pipeline manifest');
    }
    if (config.manifest.workloadKind === 'disagg_train') {
      const expectedQuorum = (config.manifest.slotSpec as DisaggTrainSlotSpec).targetQuorum;
      if (config.aggregator.targetQuorum !== expectedQuorum) {
        throw new ForgeError(
          'InvalidInput',
          `Aggregator targetQuorum (${config.aggregator.targetQuorum}) does not match manifest slotSpec.targetQuorum (${expectedQuorum})`,
        );
      }
    }
  }

  return {
    jobHash,
    normalized: {
      config,
      verifiers: verifierList,
      minQuorumVerifiers: minQuorum,
      requireOnChainQuorum: config.requireOnChainQuorum === true,
      verifierTimeoutMs,
      pendingParticipants: new Map(),
    },
  };
}
