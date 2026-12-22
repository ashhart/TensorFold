import { sign as cryptoSign, timingSafeEqual, verify as cryptoVerify } from 'node:crypto';
import { isLowerHex, parseP256PublicKey } from '@tensorfold/core';
import {
  LOWER_BYTES32_RE,
  MAX_U256,
  ZERO_BYTES32,
  attestationPreimage,
  clonePayoutAttestation,
  computeVerifySlotDigest,
  isValidEvmSignature,
  normalizeNonZeroBytes32Hex,
  toBigIntBounds,
  type ForgeEip712Domain,
  type ForgePayoutAttestation,
  type ForgeVerifierAttestationEntry,
  type SignPayoutAttestationInput,
  type VerifyPayoutAttestationOptions,
} from './eip712-encoding.js';
import { mergeQuorumAttestationsWithVerifier } from './eip712-quorum.js';
import { keccak256, keccak256Hex } from './keccak256.js';
import {
  deriveEvmAddressFromSecp256k1PrivateKey,
  recoverEvmSignerAddress,
  signEvmDigestSecp256k1,
} from './secp256k1.js';
import { FORGE_MAX_VERIFIERS, ForgeError, isNonZeroEvmAddress } from './types.js';

export {
  keccak256,
  keccak256Hex,
  deriveEvmAddressFromSecp256k1PrivateKey,
  recoverEvmSignerAddress,
  signEvmDigestSecp256k1,
};

export {
  EIP712_DOMAIN_TYPEHASH,
  FORGE_ATTESTATION_DOMAIN,
  FORGE_ESCROW_NAME,
  FORGE_ESCROW_NAME_HASH,
  FORGE_ESCROW_VERSION,
  FORGE_ESCROW_VERSION_HASH,
  FORGE_SLOT_HASH_DOMAIN,
  SECP256K1N_HALF,
  SLASH_WORKER_TYPEHASH,
  VERIFY_SLOT_TYPEHASH,
  clonePayoutAttestation,
  computeEscrowJobId,
  computeForgeDomainSeparator,
  computeSlashWorkerDigest,
  computeSlotHash,
  computeVerifySlotDigest,
  encodeAddress,
  encodeBytes32,
  encodeUint256,
  type ForgeEip712Domain,
  type ForgePayoutAttestation,
  type ForgeVerifierAttestationEntry,
  type SignPayoutAttestationInput,
  type SlashWorkerReceipt,
  type VerifyPayoutAttestationOptions,
  type VerifySlotReceipt,
} from './eip712-encoding.js';

export async function signPayoutAttestation(input: SignPayoutAttestationInput): Promise<ForgePayoutAttestation> {
  const chainBig = toBigIntBounds(input.domain.chainId, 1n, BigInt(Number.MAX_SAFE_INTEGER), 'chainId');
  const expiryBig = toBigIntBounds(input.receipt.expiry, 1n, BigInt(Number.MAX_SAFE_INTEGER), 'expiry');
  if ('publicKeyHex' in input.signer && input.verifierPubKeyHex !== undefined && input.verifierPubKeyHex !== input.signer.publicKeyHex) {
    throw new ForgeError('InvalidSignature', 'verifierPubKeyHex does not match signer publicKeyHex');
  }
  const verifierPubKeyHex = 'publicKeyHex' in input.signer ? input.signer.publicKeyHex : input.verifierPubKeyHex;
  if (!verifierPubKeyHex) throw new ForgeError('InvalidSignature', 'verifierPubKeyHex is required');
  parseP256PublicKey(verifierPubKeyHex);
  if (input.evmSignerAddress !== undefined && !isNonZeroEvmAddress(input.evmSignerAddress)) {
    throw new ForgeError('InvalidInput', 'evmSignerAddress must be a non-zero EVM address');
  }

  const eip712DigestHex = computeVerifySlotDigest(input.domain, input.receipt);
  const normalized = {
    jobId: normalizeNonZeroBytes32Hex(input.receipt.jobId, 'jobId'),
    slotHash: normalizeNonZeroBytes32Hex(input.receipt.slotHash, 'slotHash'),
    artifactHash: normalizeNonZeroBytes32Hex(input.receipt.artifactHash, 'artifactHash'),
    payoutRecipient: input.receipt.payoutRecipient.toLowerCase(),
    amountUsdc: input.receipt.amountUsdc,
    expiry: Number(expiryBig),
    chainId: Number(chainBig),
    verifyingContract: input.domain.verifyingContract.toLowerCase(),
    eip712DigestHex,
    verifierPubKeyHex,
  };
  const key = 'privateKey' in input.signer ? input.signer.privateKey : input.signer;
  const sig = cryptoSign('sha256', attestationPreimage(normalized), { key, dsaEncoding: 'ieee-p1363' });
  if (sig.byteLength !== 64) throw new ForgeError('InvalidSignature', 'Unexpected IEEE-P1363 signature length');

  let evmSignatures: readonly string[] | undefined;
  let evmSigners: readonly string[] | undefined;
  if (input.evmSigner) {
    const evmSig = await input.evmSigner(normalized.eip712DigestHex);
    if (!isValidEvmSignature(evmSig)) {
      throw new ForgeError('InvalidSignature', 'evmSigner must return a canonical low-s 65-byte 0x-prefixed hex signature with v in {27, 28}');
    }
    const recovered = recoverEvmSignerAddress(normalized.eip712DigestHex, evmSig);
    if (input.evmSignerAddress !== undefined && recovered !== input.evmSignerAddress.toLowerCase()) {
      throw new ForgeError('InvalidSignature', 'Recovered EVM signer does not match evmSignerAddress');
    }
    evmSignatures = [evmSig];
    evmSigners = [recovered];
  }
  return clonePayoutAttestation({
    ...normalized,
    ...(evmSignatures ? { evmSignatures } : {}),
    ...(evmSigners ? { evmSigners } : {}),
    verifierSigHex: sig.toString('hex'),
  });
}

export function verifyPayoutAttestation(
  attestation: ForgePayoutAttestation,
  options: VerifyPayoutAttestationOptions = {},
): boolean {
  try {
    if (!attestation || typeof attestation !== 'object') return false;
    if (!Number.isSafeInteger(attestation.chainId) || attestation.chainId < 1) return false;
    if (!Number.isSafeInteger(attestation.expiry) || attestation.expiry < 1) return false;
    if (options.nowUnix !== undefined) {
      if (!Number.isFinite(options.nowUnix) || options.nowUnix < 0 || options.nowUnix > attestation.expiry) return false;
    }
    if (!isNonZeroEvmAddress(attestation.verifyingContract) || !isNonZeroEvmAddress(attestation.payoutRecipient)) return false;
    const payoutRecipientLower = attestation.payoutRecipient.toLowerCase();
    const verifyingContractLower = attestation.verifyingContract.toLowerCase();
    if (payoutRecipientLower === verifyingContractLower) return false;
    if (typeof attestation.amountUsdc !== 'bigint' || attestation.amountUsdc <= 0n || attestation.amountUsdc > MAX_U256) return false;
    if (!isLowerHex(attestation.verifierSigHex, 128)) return false;
    if (
      !LOWER_BYTES32_RE.test(attestation.jobId) ||
      !LOWER_BYTES32_RE.test(attestation.slotHash) ||
      !LOWER_BYTES32_RE.test(attestation.artifactHash) ||
      !LOWER_BYTES32_RE.test(attestation.eip712DigestHex)
    ) {
      return false;
    }
    if (
      attestation.jobId === ZERO_BYTES32 ||
      attestation.slotHash === ZERO_BYTES32 ||
      attestation.artifactHash === ZERO_BYTES32 ||
      attestation.eip712DigestHex === ZERO_BYTES32
    ) {
      return false;
    }
    if (options.expectedDomain) {
      if (BigInt(attestation.chainId) !== BigInt(options.expectedDomain.chainId)) return false;
      if (verifyingContractLower !== options.expectedDomain.verifyingContract.toLowerCase()) return false;
    }
    if (attestation.evmSigners !== undefined && attestation.evmSignatures === undefined) {
      return false;
    }
    const domain: ForgeEip712Domain = {
      chainId: attestation.chainId,
      verifyingContract: verifyingContractLower,
      name: options.expectedDomain?.name,
      version: options.expectedDomain?.version,
    };
    const expectedDigest = computeVerifySlotDigest(domain, {
      jobId: attestation.jobId,
      slotHash: attestation.slotHash,
      artifactHash: attestation.artifactHash,
      payoutRecipient: payoutRecipientLower,
      amountUsdc: attestation.amountUsdc,
      expiry: attestation.expiry,
    });
    if (!timingSafeEqual(Buffer.from(expectedDigest.slice(2), 'hex'), Buffer.from(attestation.eip712DigestHex.slice(2), 'hex'))) {
      return false;
    }
    if (attestation.evmSignatures !== undefined) {
      if (!Array.isArray(attestation.evmSignatures) || attestation.evmSignatures.length > FORGE_MAX_VERIFIERS) return false;
      if (attestation.evmSigners !== undefined) {
        if (!Array.isArray(attestation.evmSigners) || attestation.evmSigners.length !== attestation.evmSignatures.length) {
          return false;
        }
      }
      let lastSigner = 0n;
      for (let i = 0; i < attestation.evmSignatures.length; i++) {
        const sig = attestation.evmSignatures[i];
        if (!isValidEvmSignature(sig)) return false;
        const recovered = recoverEvmSignerAddress(attestation.eip712DigestHex, sig);
        const recoveredBig = BigInt(recovered);
        if (recoveredBig <= lastSigner) return false;
        lastSigner = recoveredBig;
        if (attestation.evmSigners !== undefined) {
          const claimed = attestation.evmSigners[i];
          if (!isNonZeroEvmAddress(claimed) || claimed.toLowerCase() !== recovered) return false;
        }
      }
    }
    const coreFields = {
      jobId: attestation.jobId,
      slotHash: attestation.slotHash,
      artifactHash: attestation.artifactHash,
      payoutRecipient: payoutRecipientLower,
      amountUsdc: attestation.amountUsdc,
      expiry: attestation.expiry,
      chainId: attestation.chainId,
      verifyingContract: verifyingContractLower,
      eip712DigestHex: attestation.eip712DigestHex,
    };
    const pubKey = parseP256PublicKey(attestation.verifierPubKeyHex);
    const payload = attestationPreimage({ ...coreFields, verifierPubKeyHex: attestation.verifierPubKeyHex });
    if (!cryptoVerify('sha256', payload, { key: pubKey, dsaEncoding: 'ieee-p1363' }, Buffer.from(attestation.verifierSigHex, 'hex'))) {
      return false;
    }
    const verifiedVerifiers = new Set<string>([attestation.verifierPubKeyHex]);
    if (attestation.verifierAttestations !== undefined) {
      if (
        !Array.isArray(attestation.verifierAttestations) ||
        attestation.verifierAttestations.length === 0 ||
        attestation.verifierAttestations.length > FORGE_MAX_VERIFIERS
      ) {
        return false;
      }
      const seenVerifiers = new Set<string>();
      for (const entry of attestation.verifierAttestations) {
        if (!entry || typeof entry !== 'object') return false;
        if (typeof entry.verifierPubKeyHex !== 'string' || !isLowerHex(entry.verifierSigHex, 128)) return false;
        if (seenVerifiers.has(entry.verifierPubKeyHex)) return false;
        seenVerifiers.add(entry.verifierPubKeyHex);
        const entryPub = parseP256PublicKey(entry.verifierPubKeyHex);
        const entryPayload = attestationPreimage({ ...coreFields, verifierPubKeyHex: entry.verifierPubKeyHex });
        if (!cryptoVerify('sha256', entryPayload, { key: entryPub, dsaEncoding: 'ieee-p1363' }, Buffer.from(entry.verifierSigHex, 'hex'))) {
          return false;
        }
        verifiedVerifiers.add(entry.verifierPubKeyHex);
      }
      if (!seenVerifiers.has(attestation.verifierPubKeyHex)) return false;
    }
    if (options.expectedVerifierPubKeyHex !== undefined) {
      if (typeof options.expectedVerifierPubKeyHex !== 'string' || options.expectedVerifierPubKeyHex.length === 0) {
        return false;
      }
      if (!verifiedVerifiers.has(options.expectedVerifierPubKeyHex)) return false;
    }
    return true;
  } catch {
    return false;
  }
}

export function mergeQuorumAttestations(
  attestations: readonly ForgePayoutAttestation[],
  minQuorumVerifiers: number,
): { readonly attestation: ForgePayoutAttestation; readonly payoutReady: boolean } {
  return mergeQuorumAttestationsWithVerifier(attestations, minQuorumVerifiers, verifyPayoutAttestation);
}
