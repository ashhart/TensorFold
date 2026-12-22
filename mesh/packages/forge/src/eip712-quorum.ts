import {
  clonePayoutAttestation,
  type ForgePayoutAttestation,
  type ForgeVerifierAttestationEntry,
} from './eip712-encoding.js';
import { recoverEvmSignerAddress } from './secp256k1.js';
import { FORGE_MAX_VERIFIERS, ForgeError } from './types.js';

export function mergeQuorumAttestationsWithVerifier(
  attestations: readonly ForgePayoutAttestation[],
  minQuorumVerifiers: number,
  verifyAttestation: (att: ForgePayoutAttestation) => boolean,
): { readonly attestation: ForgePayoutAttestation; readonly payoutReady: boolean } {
  if (!Number.isSafeInteger(minQuorumVerifiers) || minQuorumVerifiers < 1 || minQuorumVerifiers > FORGE_MAX_VERIFIERS) {
    throw new ForgeError('InvalidInput', `minQuorumVerifiers must be an integer in [1, ${FORGE_MAX_VERIFIERS}]`);
  }
  if (!Array.isArray(attestations) || attestations.length < minQuorumVerifiers) {
    throw new ForgeError('InvalidInput', `At least ${minQuorumVerifiers} attestations are required`);
  }
  if (attestations.length > FORGE_MAX_VERIFIERS) {
    throw new ForgeError('InvalidInput', `Quorum supports at most ${FORGE_MAX_VERIFIERS} attestations (got ${attestations.length})`);
  }

  const first = attestations[0]!;
  if (!verifyAttestation(first)) {
    throw new ForgeError('InvalidSignature', 'Quorum contains an invalid payout attestation');
  }
  const firstRecipient = first.payoutRecipient.toLowerCase();
  const firstContract = first.verifyingContract.toLowerCase();

  const verifierMap = new Map<string, string>();
  const evmBySigner = new Map<string, string>();

  for (let idx = 0; idx < attestations.length; idx++) {
    const att = attestations[idx]!;
    if (idx > 0 && !verifyAttestation(att)) {
      throw new ForgeError('InvalidSignature', 'Quorum contains an invalid payout attestation');
    }
    if (
      att.jobId !== first.jobId ||
      att.slotHash !== first.slotHash ||
      att.artifactHash !== first.artifactHash ||
      att.payoutRecipient.toLowerCase() !== firstRecipient ||
      att.amountUsdc !== first.amountUsdc ||
      att.expiry !== first.expiry ||
      att.chainId !== first.chainId ||
      att.verifyingContract.toLowerCase() !== firstContract ||
      att.eip712DigestHex !== first.eip712DigestHex
    ) {
      throw new ForgeError('InvalidInput', 'Quorum attestations do not match identical receipt fields and EIP-712 digest');
    }

    const entries: readonly ForgeVerifierAttestationEntry[] =
      att.verifierAttestations && att.verifierAttestations.length > 0
        ? att.verifierAttestations
        : [{ verifierPubKeyHex: att.verifierPubKeyHex, verifierSigHex: att.verifierSigHex }];
    for (const entry of entries) {
      if (!verifierMap.has(entry.verifierPubKeyHex)) {
        if (verifierMap.size >= FORGE_MAX_VERIFIERS) {
          throw new ForgeError('InvalidInput', `Merged quorum exceeds maximum ${FORGE_MAX_VERIFIERS} distinct verifiers`);
        }
        verifierMap.set(entry.verifierPubKeyHex, entry.verifierSigHex);
      }
    }
    if (!verifierMap.has(att.verifierPubKeyHex)) {
      if (verifierMap.size >= FORGE_MAX_VERIFIERS) {
        throw new ForgeError('InvalidInput', `Merged quorum exceeds maximum ${FORGE_MAX_VERIFIERS} distinct verifiers`);
      }
      verifierMap.set(att.verifierPubKeyHex, att.verifierSigHex);
    }

    if (att.evmSignatures && att.evmSignatures.length > 0) {
      for (const sig of att.evmSignatures) {
        const recovered = recoverEvmSignerAddress(first.eip712DigestHex, sig);
        const existing = evmBySigner.get(recovered);
        if (existing !== undefined) {
          if (existing.toLowerCase() !== sig.toLowerCase()) {
            throw new ForgeError('InvalidSignature', `Conflicting EVM signatures for signer ${recovered}`);
          }
        } else {
          if (evmBySigner.size >= FORGE_MAX_VERIFIERS) {
            throw new ForgeError('InvalidInput', `Merged quorum exceeds maximum ${FORGE_MAX_VERIFIERS} distinct EVM signers`);
          }
          evmBySigner.set(recovered, sig);
        }
      }
    }
  }

  if (verifierMap.size < minQuorumVerifiers) {
    throw new ForgeError(
      'InvalidInput',
      `Insufficient distinct verifiers in quorum: got ${verifierMap.size}, required ${minQuorumVerifiers}`,
    );
  }

  const sorted = Array.from(evmBySigner.entries()).sort(([addrA], [addrB]) => {
    const a = BigInt(addrA);
    const b = BigInt(addrB);
    return a < b ? -1 : a > b ? 1 : 0;
  });

  const mergedEvmSigners: string[] = [];
  const mergedEvmSignatures: string[] = [];
  for (const [addr, sig] of sorted) {
    mergedEvmSigners.push(addr);
    mergedEvmSignatures.push(sig);
  }

  const verifierAttestations: ForgeVerifierAttestationEntry[] = Array.from(
    verifierMap.entries(),
    ([verifierPubKeyHex, verifierSigHex]) => ({ verifierPubKeyHex, verifierSigHex }),
  );
  const primary = verifierAttestations[0]!;
  const payoutReady = sorted.length >= minQuorumVerifiers;

  const attestation = clonePayoutAttestation({
    jobId: first.jobId,
    slotHash: first.slotHash,
    artifactHash: first.artifactHash,
    payoutRecipient: firstRecipient,
    amountUsdc: first.amountUsdc,
    expiry: first.expiry,
    chainId: first.chainId,
    verifyingContract: firstContract,
    eip712DigestHex: first.eip712DigestHex,
    ...(mergedEvmSignatures.length > 0 ? { evmSignatures: mergedEvmSignatures } : {}),
    ...(mergedEvmSigners.length > 0 ? { evmSigners: mergedEvmSigners } : {}),
    verifierPubKeyHex: primary.verifierPubKeyHex,
    verifierSigHex: primary.verifierSigHex,
    verifierAttestations,
  });

  return { attestation, payoutReady };
}
