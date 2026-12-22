import { createHash, timingSafeEqual, type KeyObject } from 'node:crypto';
import {
  isLowerHex,
  parseP256PublicKey,
  sanitizeErrorMessage,
  signWitnessReceipt,
  validateCanonicalWitnessPath,
  verifyWitnessReceipt,
  type WitnessKeyPair,
} from '@tensorfold/core';
import { BoundedNonceCache, NonceCacheError } from '@tensorfold/privacy';
import {
  packForgeArtifact,
  unpackForgeArtifact,
  type ForgeArtifactHeader,
  type PackForgeArtifactInput,
  type UnpackedForgeArtifact,
} from './artifact-format.js';
import { computeSlotHash, encodeBytes32, signPayoutAttestation, type ForgePayoutAttestation } from './eip712.js';
import type { DecodedPseudoGradient } from './grad-codec.js';
import {
  FORGE_MAX_SLOTS,
  computeForgeManifestHash,
  deriveManifestEscrowJobId,
  effectiveRequiredPrivacyTier,
  validateForgeManifest,
  type DisaggTrainSlotSpec,
  type ForgeJobManifest,
} from './manifest.js';
import { deriveTeeEnclaveBindingHex } from './privacy-tier.js';
import {
  FORGE_CLAIM_GRACE_PERIOD_SEC,
  ForgeError,
  canonicalJson,
  isNonZeroEvmAddress,
  secureZero,
} from './types.js';
import { verifyQuantSliceGates, type QuantSliceVerifyContext } from './verifier-quant.js';
import {
  FORGE_SYNTH_SEED_DOMAIN,
  computeSyntheticSeedCommitment,
  computeSyntheticSeedCommitmentHex,
  deriveWorkerAnonId,
  gateFail,
  normalizeModelWitnessSegment,
  verifyCalibStatsGate,
  verifyDisaggTrainGates,
  verifySyntheticBatchGate,
  zeroizeDecodedGradient,
  type CalibStatsVerifyContext,
  type DisaggTrainVerifyContext,
  type ForgeVerificationStage,
  type GateFailure,
  type GatePass,
  type SyntheticBatchVerifyContext,
} from './verifier-workloads.js';

export {
  FORGE_CLAIM_GRACE_PERIOD_SEC,
  FORGE_SYNTH_SEED_DOMAIN,
  computeSyntheticSeedCommitment,
  computeSyntheticSeedCommitmentHex,
  deriveTeeEnclaveBindingHex,
  normalizeModelWitnessSegment,
  type CalibStatsVerifyContext,
  type DisaggTrainVerifyContext,
  type ForgeVerificationStage,
  type QuantSliceVerifyContext,
  type SyntheticBatchVerifyContext,
};

export const DEFAULT_MAX_SKEW_MS = 60_000;
export const DEFAULT_ATTESTATION_TTL_SEC = 3_600;
export const FORGE_WITNESS_BINDING_DOMAIN = 'antseed-forge-witness-binding-v1\n';

const PLACEHOLDER_WITNESS_SIG = '0'.repeat(128);
const ZERO_BYTES32 = `0x${'0'.repeat(64)}`;

function parseP256PublicKeyBytes(pubkeyHex: string): Uint8Array {
  parseP256PublicKey(pubkeyHex);
  return new Uint8Array(Buffer.from(pubkeyHex, 'hex'));
}

export interface ForgeVerifyContext {
  readonly nowMs?: number;
  readonly expectedWorkerAnonId?: string;
  readonly expectedSlotIndex?: number;
  readonly expectedRoundIndex?: number;
  readonly expectedTeeMeasurementSha256?: string;
  readonly expectedEnclavePubKeyHex?: string;
  readonly quantSlice?: QuantSliceVerifyContext;
  readonly disaggTrain?: DisaggTrainVerifyContext;
  readonly calibStats?: CalibStatsVerifyContext;
  readonly syntheticBatch?: SyntheticBatchVerifyContext;
  readonly customHeldoutCheck?: (unpacked: UnpackedForgeArtifact) => boolean | Promise<boolean>;
}

export interface ForgeVerifierOptions {
  readonly manifest: ForgeJobManifest;
  readonly manifestHash?: string;
  readonly verifierSigner: WitnessKeyPair | KeyObject;
  readonly verifierPubKeyHex?: string;
  readonly nonceCache?: BoundedNonceCache;
  readonly maxSkewMs?: number;
  readonly attestationTtlSec?: number;
  readonly receiptExpiryUnix?: number;
  readonly escrowJobIdBytes32?: string;
  readonly allowedWitnessPubKeys?: ReadonlySet<string>;
  readonly allowUnboundAnonId?: boolean;
  readonly evmSigner?: (digestHex: string) => Promise<string>;
  readonly evmSignerAddress?: string;
}

export type ForgeVerificationResult =
  | {
      readonly ok: true;
      readonly attestation: ForgePayoutAttestation;
      readonly metrics: Readonly<Record<string, number>>;
      readonly decodedGradient?: DecodedPseudoGradient;
      readonly unpacked: UnpackedForgeArtifact;
    }
  | GateFailure;

// Commits to every header field and per-tensor SHA-256 while excluding witnessReceiptSigHex to avoid hash circularity.
export function computeArtifactWitnessBinding(
  header: Omit<ForgeArtifactHeader, 'witnessReceiptSigHex'> & { readonly witnessReceiptSigHex?: string },
): string {
  const { witnessReceiptSigHex: _ignored, ...unsigned } = header;
  return createHash('sha256')
    .update(`${FORGE_WITNESS_BINDING_DOMAIN}${canonicalJson(unsigned)}`, 'utf8')
    .digest('hex');
}

export function signAndPackForgeArtifact(
  input: Omit<PackForgeArtifactInput, 'witnessReceiptSigHex'>,
  witnessSigner: WitnessKeyPair | KeyObject,
): Uint8Array {
  if ('publicKeyHex' in witnessSigner && witnessSigner.publicKeyHex !== input.witnessSigningPubKeyHex) {
    throw new ForgeError('InvalidSignature', 'witnessSigner public key does not match witnessSigningPubKeyHex');
  }
  const draft = packForgeArtifact({ ...input, witnessReceiptSigHex: PLACEHOLDER_WITNESS_SIG });
  let unpackedDraft: UnpackedForgeArtifact | undefined;
  try {
    unpackedDraft = unpackForgeArtifact(draft);
    const { header } = unpackedDraft;
    const bindingHex = computeArtifactWitnessBinding(header);
    const witnessReceiptSigHex = signWitnessReceipt(witnessSigner, {
      witnessHex: header.witnessDigestHex,
      bindingHex,
      promptTokens: header.promptTokens,
      completionTokens: header.completionTokens,
      topkLogitSha256: header.topkLogitSha256,
      instanceHex: header.witnessInstanceHex,
      epoch: header.witnessEpoch,
    });
    return packForgeArtifact({ ...input, witnessReceiptSigHex });
  } finally {
    secureZero(draft);
    if (unpackedDraft) {
      for (const t of unpackedDraft.tensors) secureZero(t.data);
    }
  }
}

export class ForgeVerifier {
  readonly manifest: ForgeJobManifest;
  readonly manifestHash: string;
  readonly verifierPubKeyHex: string;
  readonly nonceCache: BoundedNonceCache;
  readonly maxSkewMs: number;
  readonly attestationTtlSec: number;
  readonly receiptExpiryUnix: number;
  readonly escrowJobIdBytes32: string;
  readonly evmSignerAddress?: string;
  readonly hasEvmSigner: boolean;
  private readonly verifierSigner: WitnessKeyPair | KeyObject;
  private readonly allowedWitnessPubKeys?: ReadonlySet<string>;
  private readonly allowUnboundAnonId: boolean;
  private readonly evmSigner?: (digestHex: string) => Promise<string>;

  constructor(options: ForgeVerifierOptions) {
    validateForgeManifest(options.manifest);
    if (
      (options.manifest.verificationPolicy.requireConfidential ||
        effectiveRequiredPrivacyTier(options.manifest) === 'hardware_tee') &&
      !options.manifest.verificationPolicy.requireWitness
    ) {
      throw new ForgeError(
        'InvalidManifest',
        'requireConfidential and hardware_tee require verificationPolicy.requireWitness: true',
      );
    }
    const computedHash = computeForgeManifestHash(options.manifest);
    if (options.manifestHash !== undefined && options.manifestHash !== computedHash) {
      throw new ForgeError('InvalidManifest', 'Provided manifestHash does not match canonical manifest');
    }
    const pubHex = 'publicKeyHex' in options.verifierSigner
      ? options.verifierSigner.publicKeyHex
      : options.verifierPubKeyHex;
    if (!pubHex) throw new ForgeError('InvalidSignature', 'verifierPubKeyHex is required');
    parseP256PublicKey(pubHex);

    const maxSkewMs = options.maxSkewMs ?? DEFAULT_MAX_SKEW_MS;
    const ttlSec = options.attestationTtlSec ?? DEFAULT_ATTESTATION_TTL_SEC;
    if (!Number.isSafeInteger(maxSkewMs) || maxSkewMs < 0) throw new ForgeError('InvalidInput', 'Invalid maxSkewMs');
    if (!Number.isSafeInteger(ttlSec) || ttlSec < 1) throw new ForgeError('InvalidInput', 'Invalid attestationTtlSec');

    const maxReceiptExpiry = options.manifest.expiresAtUnix + FORGE_CLAIM_GRACE_PERIOD_SEC;
    const receiptExpiryUnix =
      options.receiptExpiryUnix ??
      (options.attestationTtlSec !== undefined
        ? options.manifest.expiresAtUnix + Math.min(FORGE_CLAIM_GRACE_PERIOD_SEC, ttlSec)
        : maxReceiptExpiry);
    if (
      typeof receiptExpiryUnix !== 'number' ||
      !Number.isSafeInteger(receiptExpiryUnix) ||
      receiptExpiryUnix <= options.manifest.createdAtUnix ||
      receiptExpiryUnix > maxReceiptExpiry
    ) {
      throw new ForgeError(
        'InvalidInput',
        `receiptExpiryUnix must be an integer in (${options.manifest.createdAtUnix}, ${maxReceiptExpiry}]`,
      );
    }

    const nonceCache = options.nonceCache ?? new BoundedNonceCache({ ttlMs: Math.max(300_000, maxSkewMs * 2 + 1_000) });
    if (maxSkewMs > 0 && nonceCache.ttlMs <= 2 * maxSkewMs) {
      throw new ForgeError('InvalidInput', 'nonceCache.ttlMs must be > 2 * maxSkewMs');
    }

    const manifestDerivedId = deriveManifestEscrowJobId(options.manifest, computedHash);
    let escrowJobId: string;
    if (options.escrowJobIdBytes32 !== undefined) {
      const rawBytes = encodeBytes32(options.escrowJobIdBytes32);
      const normalizedId = `0x${Buffer.from(rawBytes).toString('hex')}`;
      if (normalizedId === ZERO_BYTES32) {
        throw new ForgeError('InvalidInput', 'escrowJobIdBytes32 must be non-zero bytes32');
      }
      if (manifestDerivedId !== undefined && normalizedId.toLowerCase() !== manifestDerivedId.toLowerCase()) {
        throw new ForgeError(
          'InvalidManifest',
          'escrowJobIdBytes32 does not match manifest escrowSponsorAddress + escrowSaltHex',
        );
      }
      escrowJobId = normalizedId;
    } else if (manifestDerivedId !== undefined) {
      escrowJobId = manifestDerivedId;
    } else {
      throw new ForgeError(
        'InvalidInput',
        'ForgeVerifier requires escrowJobIdBytes32 or manifest escrowSponsorAddress + escrowSaltHex matching ForgeEscrow.computeJobId',
      );
    }

    let evmSignerAddress: string | undefined;
    if (options.evmSignerAddress !== undefined) {
      if (!isNonZeroEvmAddress(options.evmSignerAddress)) {
        throw new ForgeError('InvalidInput', 'evmSignerAddress must be a non-zero EVM address');
      }
      evmSignerAddress = options.evmSignerAddress.toLowerCase();
    }

    this.manifest = options.manifest;
    this.manifestHash = computedHash;
    this.verifierSigner = options.verifierSigner;
    this.verifierPubKeyHex = pubHex;
    this.nonceCache = nonceCache;
    this.maxSkewMs = maxSkewMs;
    this.attestationTtlSec = ttlSec;
    this.receiptExpiryUnix = receiptExpiryUnix;
    this.escrowJobIdBytes32 = escrowJobId;
    this.evmSignerAddress = evmSignerAddress;
    this.hasEvmSigner = options.evmSigner !== undefined;
    this.allowedWitnessPubKeys = options.allowedWitnessPubKeys;
    this.allowUnboundAnonId = options.allowUnboundAnonId ?? false;
    this.evmSigner = options.evmSigner;
  }

  async verifyArtifact(artifactBytes: Uint8Array, context: ForgeVerifyContext = {}): Promise<ForgeVerificationResult> {
    const nowMs = context.nowMs ?? Date.now();
    if (!Number.isFinite(nowMs) || nowMs < 0) return gateFail('gate1', 'InvalidInput', 'Invalid nowMs');

    let unpacked: UnpackedForgeArtifact;
    try {
      unpacked = unpackForgeArtifact(artifactBytes);
    } catch (err) {
      return gateFail('gate1', err instanceof ForgeError ? err.code : 'InvalidInput', sanitizeErrorMessage(err));
    }

    let succeeded = false;
    let decodedGrad: DecodedPseudoGradient | undefined;
    try {
      const h = unpacked.header;
      const nowUnix = Math.floor(nowMs / 1000);
      if (nowUnix >= this.manifest.expiresAtUnix) return gateFail('gate1', 'ExpiredManifest', 'Manifest has expired');
      if (nowUnix >= this.receiptExpiryUnix) return gateFail('gate1', 'ExpiredManifest', 'Receipt expiry has passed');
      if (!timingSafeEqual(Buffer.from(h.jobHash, 'hex'), Buffer.from(this.manifestHash, 'hex'))) {
        return gateFail('gate1', 'JobHashMismatch', 'Artifact jobHash does not match manifestHash');
      }
      if (h.workloadKind !== this.manifest.workloadKind) {
        return gateFail('gate1', 'WorkloadMismatch', `Artifact workload ${h.workloadKind} !== ${this.manifest.workloadKind}`);
      }
      if (!this.manifest.allowedBackends.includes(h.backend)) {
        return gateFail('gate1', 'BackendNotAllowed', `Backend ${h.backend} is not allowed by manifest`);
      }
      if (context.expectedWorkerAnonId !== undefined && h.workerAnonId !== context.expectedWorkerAnonId) {
        return gateFail('gate1', 'WorkerMismatch', 'Artifact workerAnonId does not match expected lease owner');
      }
      if (h.workerPayoutAddress.toLowerCase() === this.manifest.escrowContract.toLowerCase()) {
        return gateFail('gate1', 'InvalidHeader', 'workerPayoutAddress cannot equal manifest escrowContract');
      }
      if (context.expectedSlotIndex !== undefined && h.slotIndex !== context.expectedSlotIndex) {
        return gateFail('gate1', 'SlotMismatch', `slotIndex ${h.slotIndex} !== expected ${context.expectedSlotIndex}`);
      }
      if (context.expectedRoundIndex !== undefined && h.roundIndex !== context.expectedRoundIndex) {
        return gateFail('gate1', 'RoundOutOfBounds', `roundIndex ${h.roundIndex} !== expected ${context.expectedRoundIndex}`);
      }
      const maxSlots = this.manifest.workloadKind === 'disagg_train'
        ? Math.max(
            this.manifest.slotCount,
            Math.min(FORGE_MAX_SLOTS, (this.manifest.slotSpec as DisaggTrainSlotSpec).targetQuorum + (this.manifest.slotSpec as DisaggTrainSlotSpec).overcommitExtra),
          )
        : this.manifest.slotCount;
      if (h.slotIndex < 0 || h.slotIndex >= maxSlots) {
        return gateFail('gate1', 'SlotOutOfBounds', `slotIndex ${h.slotIndex} outside [0, ${maxSlots - 1}]`);
      }
      if (this.manifest.workloadKind === 'disagg_train') {
        const spec = this.manifest.slotSpec as DisaggTrainSlotSpec;
        if (h.roundIndex >= spec.maxRounds) return gateFail('gate1', 'RoundOutOfBounds', 'roundIndex exceeds maxRounds');
        if (context.disaggTrain?.expectedRoundIndex !== undefined && h.roundIndex !== context.disaggTrain.expectedRoundIndex) {
          return gateFail('gate1', 'RoundOutOfBounds', `roundIndex ${h.roundIndex} !== expected ${context.disaggTrain.expectedRoundIndex}`);
        }
      } else if (h.roundIndex !== 0) {
        return gateFail('gate1', 'RoundOutOfBounds', `Single-round workload ${this.manifest.workloadKind} requires roundIndex 0`);
      }
      if (Math.abs(nowMs - h.timestampMs) > this.maxSkewMs) {
        return gateFail('gate1', 'ClockSkew', `Artifact timestamp skew exceeds ${this.maxSkewMs} ms`);
      }
      const parsedPath = validateCanonicalWitnessPath(h.witnessPath);
      const expectedModelSeg = normalizeModelWitnessSegment(this.manifest.modelId);
      if (!parsedPath.valid || parsedPath.parts.backend !== h.backend || parsedPath.parts.model !== expectedModelSeg) {
        return gateFail('gate1', 'InvalidWitness', 'witnessPath invalid or does not match manifest modelId/backend');
      }

      const effectiveTier = effectiveRequiredPrivacyTier(this.manifest);
      if (this.manifest.verificationPolicy.requireConfidential) {
        if (effectiveTier === 'public_open') {
          return gateFail('gate1', 'InvalidWitness', 'requireConfidential conflicts with public_open privacy tier');
        }
        if (!this.manifest.verificationPolicy.requireWitness) {
          return gateFail('gate1', 'InvalidWitness', 'requireConfidential requires requireWitness');
        }
      }

      if (effectiveTier === 'hardware_tee') {
        if (!this.manifest.verificationPolicy.requireWitness) {
          return gateFail('gate1', 'InvalidWitness', 'hardware_tee job requires requireWitness');
        }
        if (!h.teeMeasurementSha256) {
          return gateFail('gate1', 'InvalidWitness', 'hardware_tee job requires teeMeasurementSha256 in artifact header');
        }
        if (
          this.manifest.requiredTeeMeasurements &&
          !this.manifest.requiredTeeMeasurements.includes(h.teeMeasurementSha256)
        ) {
          return gateFail('gate1', 'InvalidWitness', 'Artifact teeMeasurementSha256 not in manifest requiredTeeMeasurements');
        }
        if (
          typeof context.expectedTeeMeasurementSha256 !== 'string' ||
          !isLowerHex(context.expectedTeeMeasurementSha256, 64) ||
          !timingSafeEqual(
            Buffer.from(h.teeMeasurementSha256, 'hex'),
            Buffer.from(context.expectedTeeMeasurementSha256, 'hex'),
          )
        ) {
          return gateFail('gate1', 'InvalidWitness', 'Artifact teeMeasurementSha256 does not match attested TEE lease');
        }
        if (
          typeof context.expectedEnclavePubKeyHex !== 'string' ||
          !isLowerHex(context.expectedEnclavePubKeyHex, 64)
        ) {
          return gateFail('gate1', 'InvalidWitness', 'hardware_tee job requires expectedEnclavePubKeyHex from attested TEE lease');
        }
      }

      if (context.expectedEnclavePubKeyHex !== undefined) {
        if (typeof context.expectedEnclavePubKeyHex !== 'string' || !isLowerHex(context.expectedEnclavePubKeyHex, 64)) {
          return gateFail('gate1', 'InvalidWitness', 'expectedEnclavePubKeyHex must be 64-char lowercase hex');
        }
        let witnessPubBytes: Uint8Array;
        try {
          witnessPubBytes = parseP256PublicKeyBytes(h.witnessSigningPubKeyHex);
        } catch {
          return gateFail('gate1', 'InvalidWitness', 'Invalid P-256 witnessSigningPubKeyHex');
        }
        const derivedEnclaveBinding = createHash('sha256').update(witnessPubBytes).digest();
        if (!timingSafeEqual(derivedEnclaveBinding, Buffer.from(context.expectedEnclavePubKeyHex, 'hex'))) {
          return gateFail('gate1', 'InvalidWitness', 'Artifact witnessSigningPubKeyHex does not match attested TEE enclavePubKeyHex');
        }
      }

      if (this.manifest.verificationPolicy.requireWitness || effectiveTier === 'hardware_tee') {
        if (!this.allowUnboundAnonId) {
          let witnessPubBytes: Uint8Array;
          try {
            witnessPubBytes = parseP256PublicKeyBytes(h.witnessSigningPubKeyHex);
          } catch {
            return gateFail('gate1', 'InvalidWitness', 'Invalid P-256 witnessSigningPubKeyHex');
          }
          const derivedAnonId = deriveWorkerAnonId(witnessPubBytes);
          if (h.workerAnonId !== derivedAnonId) {
            return gateFail('gate1', 'InvalidWitness', 'Artifact workerAnonId is not bound to witnessSigningPubKeyHex');
          }
        }
        if (this.allowedWitnessPubKeys && !this.allowedWitnessPubKeys.has(h.witnessSigningPubKeyHex)) {
          return gateFail('gate1', 'InvalidWitness', 'Witness signing key is not allowlisted');
        }
        const witnessOk = verifyWitnessReceipt(h.witnessSigningPubKeyHex, h.witnessReceiptSigHex, {
          witnessHex: h.witnessDigestHex,
          bindingHex: computeArtifactWitnessBinding(h),
          promptTokens: h.promptTokens,
          completionTokens: h.completionTokens,
          topkLogitSha256: h.topkLogitSha256,
          instanceHex: h.witnessInstanceHex,
          epoch: h.witnessEpoch,
        });
        if (!witnessOk) return gateFail('gate1', 'InvalidWitness', 'Witness receipt P-256 signature verification failed');
      }

      // Verify-first replay guard: check after crypto auth, BEFORE Gate 2/3 math, commit BEFORE async signing.
      const nonceKey = `${this.manifestHash}:${h.workerAnonId}:${h.nonceHex}`;
      if (this.nonceCache.has(nonceKey, nowMs)) {
        return gateFail('gate1', 'ReplayDetected', 'Artifact nonce already consumed');
      }

      let gateResult: GatePass | GateFailure;
      if (this.manifest.workloadKind === 'quant_slice') {
        gateResult = verifyQuantSliceGates(this.manifest, unpacked, context.quantSlice);
      } else if (this.manifest.workloadKind === 'disagg_train') {
        gateResult = await verifyDisaggTrainGates(this.manifest, unpacked, context.disaggTrain);
      } else if (this.manifest.workloadKind === 'calib_stats') {
        gateResult = verifyCalibStatsGate(this.manifest, unpacked, context.calibStats);
        if (gateResult.ok && (this.manifest.verificationPolicy.requireHeldoutChallenge || context.customHeldoutCheck)) {
          if (!context.customHeldoutCheck) return gateFail('gate3', 'HeldoutChallengeMissing', 'Held-out check required');
          try {
            if (!(await context.customHeldoutCheck(unpacked))) return gateFail('gate3', 'HeldoutChallengeFailed', 'Held-out check failed');
          } catch (err) {
            return gateFail('gate3', 'HeldoutChallengeFailed', sanitizeErrorMessage(err));
          }
        }
      } else {
        gateResult = verifySyntheticBatchGate(this.manifest, this.manifestHash, unpacked, context.syntheticBatch);
        if (gateResult.ok && (this.manifest.verificationPolicy.requireHeldoutChallenge || context.customHeldoutCheck)) {
          if (!context.customHeldoutCheck) return gateFail('gate3', 'HeldoutChallengeMissing', 'Held-out check required');
          try {
            if (!(await context.customHeldoutCheck(unpacked))) return gateFail('gate3', 'HeldoutChallengeFailed', 'Held-out check failed');
          } catch (err) {
            return gateFail('gate3', 'HeldoutChallengeFailed', sanitizeErrorMessage(err));
          }
        }
      }
      if (!gateResult.ok) return gateResult;
      decodedGrad = gateResult.decodedGradient;

      try {
        if (!this.nonceCache.recordIfAbsent(nonceKey, nowMs)) {
          return gateFail('gate1', 'ReplayDetected', 'Concurrent duplicate artifact nonce');
        }
      } catch (err) {
        if (err instanceof NonceCacheError && err.code === 'CacheFull') {
          return gateFail('gate1', 'ReplayCacheFull', sanitizeErrorMessage(err));
        }
        throw err;
      }

      const expiry = this.receiptExpiryUnix;
      if (nowUnix >= expiry) return gateFail('gate1', 'ExpiredManifest', 'Receipt expiry has passed');
      const artifactSha256Hex = Buffer.from(unpacked.artifactSha256).toString('hex');
      let attestation: ForgePayoutAttestation;
      try {
        attestation = await signPayoutAttestation({
          domain: { chainId: this.manifest.chainId, verifyingContract: this.manifest.escrowContract },
          receipt: {
            jobId: this.escrowJobIdBytes32,
            slotHash: computeSlotHash(this.manifestHash, h.roundIndex, h.slotIndex),
            artifactHash: `0x${artifactSha256Hex}`,
            payoutRecipient: h.workerPayoutAddress,
            amountUsdc: this.manifest.bountyPerSlotUsdc,
            expiry,
          },
          signer: this.verifierSigner,
          verifierPubKeyHex: this.verifierPubKeyHex,
          evmSigner: this.evmSigner,
          ...(this.evmSignerAddress !== undefined ? { evmSignerAddress: this.evmSignerAddress } : {}),
        });
      } catch (err) {
        return gateFail('gate3', 'AttestationFailed', sanitizeErrorMessage(err));
      }

      succeeded = true;
      return {
        ok: true,
        attestation,
        metrics: gateResult.metrics,
        ...(gateResult.decodedGradient ? { decodedGradient: gateResult.decodedGradient } : {}),
        unpacked,
      };
    } finally {
      if (!succeeded) {
        for (const t of unpacked.tensors) secureZero(t.data);
        if (decodedGrad) zeroizeDecodedGradient(decodedGrad);
      }
    }
  }
}
