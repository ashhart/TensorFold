import { keccak256, keccak256Hex } from './keccak256.js';
import { ForgeError, canonicalJson, isNonZeroEvmAddress } from './types.js';

export const FORGE_ESCROW_NAME = 'AntseedForgeEscrow';
export const FORGE_ESCROW_VERSION = '1';
export const EIP712_DOMAIN_TYPEHASH = '0x8b73c3c69bb8fe3d512ecc4cf759cc79239f7b179b0ffacaa9a75d522b39400f';
export const FORGE_ESCROW_NAME_HASH = '0x639f1c5bf17b4f0a5919db69137010b6e94c0cb1fb9f5160300ad05fa1521b48';
export const FORGE_ESCROW_VERSION_HASH = '0xc89efdaa54c0f20c7adf612882df0950f5a951637e0307cdcb4c672f298b8bc6';
export const VERIFY_SLOT_TYPEHASH = '0xfc8614381cf1177a259deec7eae6595966e792b43bb8244d7b2cef174e7daf23';
export const SLASH_WORKER_TYPEHASH = '0x2b024db0b55feea2f05bae971c8baf7b36c5bde9b1682c6cb8f24ce769b87013';
export const FORGE_ATTESTATION_DOMAIN = 'antseed-forge-payout-attestation-v1\n';
export const FORGE_SLOT_HASH_DOMAIN = 'antseed-forge-slot-v1\n';
export const SECP256K1N_HALF = 0x7fffffffffffffffffffffffffffffff5d576e7357a4501ddfe92f46681b20a0n;

export const MAX_U256 = (1n << 256n) - 1n;
export const ZERO_BYTES32 = `0x${'0'.repeat(64)}`;
export const LOWER_BYTES32_RE = /^0x[0-9a-f]{64}$/;

const SECP256K1N = 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141n;
const MAX_U64 = (1n << 64n) - 1n;
const BYTES32_RE = /^(?:0x)?([0-9a-fA-F]{64})$/;
const EVM_ADDR_RE = /^0x([0-9a-fA-F]{40})$/;
const EVM_SIG_RE = /^0x[0-9a-fA-F]{130}$/;

export interface ForgeEip712Domain {
  readonly chainId: number | bigint;
  readonly verifyingContract: string;
  readonly name?: string;
  readonly version?: string;
}

export interface VerifySlotReceipt {
  readonly jobId: string;
  readonly slotHash: string;
  readonly artifactHash: string;
  readonly payoutRecipient: string;
  readonly amountUsdc: bigint;
  readonly expiry: number | bigint;
}

export interface SlashWorkerReceipt {
  readonly jobId: string;
  readonly workerKeyHash: string;
  readonly evidenceHash: string;
  readonly expiry: number | bigint;
}

export interface ForgeVerifierAttestationEntry {
  readonly verifierPubKeyHex: string;
  readonly verifierSigHex: string;
}

export interface ForgePayoutAttestation {
  readonly jobId: string;
  readonly slotHash: string;
  readonly artifactHash: string;
  readonly payoutRecipient: string;
  readonly amountUsdc: bigint;
  readonly expiry: number;
  readonly chainId: number;
  readonly verifyingContract: string;
  readonly eip712DigestHex: string;
  readonly evmSignatures?: readonly string[];
  readonly evmSigners?: readonly string[];
  readonly verifierPubKeyHex: string;
  readonly verifierSigHex: string;
  readonly verifierAttestations?: readonly ForgeVerifierAttestationEntry[];
}

export interface SignPayoutAttestationInput {
  readonly domain: ForgeEip712Domain;
  readonly receipt: VerifySlotReceipt;
  readonly signer: import('@tensorfold/core').WitnessKeyPair | import('node:crypto').KeyObject;
  readonly verifierPubKeyHex?: string;
  readonly evmSigner?: (digestHex: string) => Promise<string>;
  readonly evmSignerAddress?: string;
}

export interface VerifyPayoutAttestationOptions {
  readonly expectedDomain?: ForgeEip712Domain;
  readonly expectedVerifierPubKeyHex?: string;
  readonly nowUnix?: number;
}

export function normalizeBytes32Hex(hex: string, field: string): string {
  if (typeof hex !== 'string') throw new ForgeError('InvalidInput', `${field} must be a 32-byte hex string`);
  const m = BYTES32_RE.exec(hex);
  if (!m) throw new ForgeError('InvalidInput', `${field} must be 64 hex characters`);
  return `0x${m[1]!.toLowerCase()}`;
}

export function normalizeNonZeroBytes32Hex(hex: string, field: string): string {
  const normalized = normalizeBytes32Hex(hex, field);
  if (normalized === ZERO_BYTES32) {
    throw new ForgeError('InvalidInput', `${field} must be non-zero bytes32`);
  }
  return normalized;
}

export function isValidEvmSignature(sig: unknown): sig is string {
  if (typeof sig !== 'string' || !EVM_SIG_RE.test(sig)) return false;
  const r = BigInt(`0x${sig.slice(2, 66)}`);
  const s = BigInt(`0x${sig.slice(66, 130)}`);
  if (r === 0n || r >= SECP256K1N || s === 0n || s > SECP256K1N_HALF) return false;
  const v = Number.parseInt(sig.slice(130, 132), 16);
  return v === 27 || v === 28;
}

export function toBigIntBounds(value: bigint | number, min: bigint, max: bigint, field: string): bigint {
  const v = typeof value === 'bigint'
    ? value
    : typeof value === 'number' && Number.isSafeInteger(value) ? BigInt(value) : null;
  if (v === null || v < min || v > max) throw new ForgeError('InvalidInput', `${field} out of integer bounds`);
  return v;
}

export function encodeBytes32(hex: string): Uint8Array {
  return new Uint8Array(Buffer.from(normalizeBytes32Hex(hex, 'bytes32').slice(2), 'hex'));
}

export function encodeAddress(address: string): Uint8Array {
  if (typeof address !== 'string') throw new ForgeError('InvalidInput', 'Invalid EVM address');
  const m = EVM_ADDR_RE.exec(address);
  if (!m) throw new ForgeError('InvalidInput', 'Invalid EVM address');
  const out = new Uint8Array(32);
  out.set(Buffer.from(m[1]!, 'hex'), 12);
  return out;
}

export function encodeUint256(value: bigint | number): Uint8Array {
  let v = toBigIntBounds(value, 0n, MAX_U256, 'uint256');
  const out = new Uint8Array(32);
  for (let i = 31; i >= 0 && v > 0n; i--) {
    out[i] = Number(v & 0xffn);
    v >>= 8n;
  }
  return out;
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.byteLength; }
  return out;
}

const DOMAIN_TYPEHASH_BYTES = encodeBytes32(EIP712_DOMAIN_TYPEHASH);
const ESCROW_NAME_HASH_BYTES = encodeBytes32(FORGE_ESCROW_NAME_HASH);
const ESCROW_VERSION_HASH_BYTES = encodeBytes32(FORGE_ESCROW_VERSION_HASH);
const VERIFY_SLOT_TYPEHASH_BYTES = encodeBytes32(VERIFY_SLOT_TYPEHASH);
const SLASH_WORKER_TYPEHASH_BYTES = encodeBytes32(SLASH_WORKER_TYPEHASH);

export function computeForgeDomainSeparator(
  chainId: number | bigint,
  verifyingContract: string,
  name: string = FORGE_ESCROW_NAME,
  version: string = FORGE_ESCROW_VERSION,
): string {
  const chain = toBigIntBounds(chainId, 1n, MAX_U256, 'chainId');
  if (!isNonZeroEvmAddress(verifyingContract)) {
    throw new ForgeError('InvalidInput', 'verifyingContract must be a non-zero EVM address');
  }
  const nameHash = name === FORGE_ESCROW_NAME ? ESCROW_NAME_HASH_BYTES : keccak256(name);
  const versionHash = version === FORGE_ESCROW_VERSION ? ESCROW_VERSION_HASH_BYTES : keccak256(version);
  return keccak256Hex(concatBytes([
    DOMAIN_TYPEHASH_BYTES, nameHash, versionHash,
    encodeUint256(chain), encodeAddress(verifyingContract),
  ]));
}

export function computeEscrowJobId(sponsor: string, jobSpecHash: string, salt: string): string {
  if (!isNonZeroEvmAddress(sponsor)) {
    throw new ForgeError('InvalidInput', 'sponsor must be a non-zero EVM address');
  }
  return keccak256Hex(concatBytes([
    encodeAddress(sponsor),
    encodeBytes32(normalizeNonZeroBytes32Hex(jobSpecHash, 'jobSpecHash')),
    encodeBytes32(normalizeBytes32Hex(salt, 'salt')),
  ]));
}

export function computeSlotHash(jobHashHex: string, roundIndex: number, slotIndex: number): string {
  if (!Number.isSafeInteger(roundIndex) || roundIndex < 0) throw new ForgeError('InvalidInput', 'Invalid roundIndex');
  if (!Number.isSafeInteger(slotIndex) || slotIndex < 0) throw new ForgeError('InvalidInput', 'Invalid slotIndex');
  return keccak256Hex(concatBytes([
    Buffer.from(FORGE_SLOT_HASH_DOMAIN, 'utf8'),
    encodeBytes32(normalizeNonZeroBytes32Hex(jobHashHex, 'jobHashHex')),
    encodeUint256(roundIndex),
    encodeUint256(slotIndex),
  ]));
}

function eip712Digest(domain: ForgeEip712Domain, structHashHex: string): string {
  const domSep = computeForgeDomainSeparator(domain.chainId, domain.verifyingContract, domain.name, domain.version);
  return keccak256Hex(concatBytes([new Uint8Array([0x19, 0x01]), encodeBytes32(domSep), encodeBytes32(structHashHex)]));
}

export function computeVerifySlotDigest(domain: ForgeEip712Domain, receipt: VerifySlotReceipt): string {
  if (!isNonZeroEvmAddress(domain.verifyingContract)) {
    throw new ForgeError('InvalidInput', 'verifyingContract must be a non-zero EVM address');
  }
  if (!isNonZeroEvmAddress(receipt.payoutRecipient)) throw new ForgeError('InvalidInput', 'Invalid payoutRecipient');
  if (receipt.payoutRecipient.toLowerCase() === domain.verifyingContract.toLowerCase()) {
    throw new ForgeError('InvalidInput', 'payoutRecipient cannot equal verifyingContract');
  }
  if (typeof receipt.amountUsdc !== 'bigint' || receipt.amountUsdc <= 0n || receipt.amountUsdc > MAX_U256) {
    throw new ForgeError('InvalidUsdcAmount', 'amountUsdc must be a positive uint256 bigint');
  }
  const expiry = toBigIntBounds(receipt.expiry, 1n, MAX_U64, 'expiry');
  const jobId = normalizeNonZeroBytes32Hex(receipt.jobId, 'jobId');
  const slotHash = normalizeNonZeroBytes32Hex(receipt.slotHash, 'slotHash');
  const artifactHash = normalizeNonZeroBytes32Hex(receipt.artifactHash, 'artifactHash');
  const structHash = keccak256Hex(concatBytes([
    VERIFY_SLOT_TYPEHASH_BYTES, encodeBytes32(jobId), encodeBytes32(slotHash),
    encodeBytes32(artifactHash), encodeAddress(receipt.payoutRecipient),
    encodeUint256(receipt.amountUsdc), encodeUint256(expiry),
  ]));
  return eip712Digest(domain, structHash);
}

export function computeSlashWorkerDigest(domain: ForgeEip712Domain, receipt: SlashWorkerReceipt): string {
  const expiry = toBigIntBounds(receipt.expiry, 1n, MAX_U64, 'expiry');
  const jobId = normalizeNonZeroBytes32Hex(receipt.jobId, 'jobId');
  const workerKeyHash = normalizeNonZeroBytes32Hex(receipt.workerKeyHash, 'workerKeyHash');
  const evidenceHash = normalizeNonZeroBytes32Hex(receipt.evidenceHash, 'evidenceHash');
  const structHash = keccak256Hex(concatBytes([
    SLASH_WORKER_TYPEHASH_BYTES, encodeBytes32(jobId),
    encodeBytes32(workerKeyHash), encodeBytes32(evidenceHash), encodeUint256(expiry),
  ]));
  return eip712Digest(domain, structHash);
}

export function clonePayoutAttestation(att: ForgePayoutAttestation): ForgePayoutAttestation {
  const evmSignatures = att.evmSignatures !== undefined ? Object.freeze([...att.evmSignatures]) : undefined;
  const evmSigners = att.evmSigners !== undefined ? Object.freeze([...att.evmSigners]) : undefined;
  const verifierAttestations =
    att.verifierAttestations !== undefined
      ? Object.freeze(
          att.verifierAttestations.map((entry) =>
            Object.freeze({
              verifierPubKeyHex: entry.verifierPubKeyHex,
              verifierSigHex: entry.verifierSigHex,
            }),
          ),
        )
      : undefined;
  return Object.freeze({
    jobId: att.jobId,
    slotHash: att.slotHash,
    artifactHash: att.artifactHash,
    payoutRecipient: att.payoutRecipient,
    amountUsdc: att.amountUsdc,
    expiry: att.expiry,
    chainId: att.chainId,
    verifyingContract: att.verifyingContract,
    eip712DigestHex: att.eip712DigestHex,
    ...(evmSignatures !== undefined ? { evmSignatures } : {}),
    ...(evmSigners !== undefined ? { evmSigners } : {}),
    verifierPubKeyHex: att.verifierPubKeyHex,
    verifierSigHex: att.verifierSigHex,
    ...(verifierAttestations !== undefined ? { verifierAttestations } : {}),
  });
}

export function attestationPreimage(
  fields: Omit<ForgePayoutAttestation, 'verifierSigHex' | 'evmSignatures' | 'evmSigners' | 'verifierAttestations'>,
): Buffer {
  return Buffer.from(`${FORGE_ATTESTATION_DOMAIN}${canonicalJson(fields)}`, 'utf8');
}
