import { zeroize } from '@tensorfold/core';
import {
  MAX_U256,
  computeVerifySlotDigest,
  encodeAddress,
  encodeBytes32,
  encodeUint256,
  isValidEvmSignature,
  normalizeNonZeroBytes32Hex,
  toBigIntBounds,
  type VerifySlotReceipt,
} from './eip712-encoding.js';
import { keccak256, keccak256Hex } from './keccak256.js';
import { recoverEvmSignerAddress, signEvmDigestSecp256k1 } from './secp256k1.js';
import { FORGE_MAX_VERIFIERS, ForgeError, isNonZeroEvmAddress } from './types.js';

export type RlpInput = Uint8Array | readonly RlpInput[];

export interface ForgeEscrowJobInfo {
  readonly sponsor: string;
  readonly deadline: bigint;
  readonly quorumM: number;
  readonly verifierCount: number;
  readonly exists: boolean;
  readonly totalBudget: bigint;
  readonly slashedBudget: bigint;
  readonly paidBudget: bigint;
  readonly reclaimedBudget: bigint;
  readonly remainingBudget: bigint;
  readonly maxPayoutPerSlot: bigint;
  readonly minWorkerStake: bigint;
  readonly jobSpecHash: string;
}

export interface SignLegacyTxParams {
  readonly chainId: bigint;
  readonly nonce: bigint;
  readonly gasPrice: bigint;
  readonly gasLimit: bigint;
  readonly to: string;
  readonly value: bigint;
  readonly data: Uint8Array;
  readonly privateKeyBytes: Uint8Array;
}

export interface SignedRawTransaction {
  readonly rawTxHex: string;
  readonly txHash: string;
}

const MAX_U64 = (1n << 64n) - 1n;
const HEX_DATA_RE = /^0x([0-9a-fA-F]*)$/;
const SEL_GET_JOB = keccak256('getJob(bytes32)').subarray(0, 4);
const SEL_CLAIMED_SLOTS = keccak256('claimedSlots(bytes32,bytes32)').subarray(0, 4);
const SEL_CLAIM_SLOT_PAYOUT = keccak256('claimSlotPayout((bytes32,bytes32,bytes32,address,uint256,uint64),bytes[])').subarray(0, 4);
const SEL_ERC20_BALANCE_OF = keccak256('balanceOf(address)').subarray(0, 4);

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.byteLength; }
  return out;
}

export function encodeUintMinimal(value: bigint): Uint8Array {
  if (typeof value !== 'bigint' || value < 0n) throw new ForgeError('InvalidInput', 'RLP integer must be a non-negative bigint');
  if (value === 0n) return new Uint8Array(0);
  let hex = value.toString(16);
  if (hex.length % 2 === 1) hex = `0${hex}`;
  return new Uint8Array(Buffer.from(hex, 'hex'));
}

function encodeRlpLength(len: number, offset: number): Uint8Array {
  if (len <= 55) return new Uint8Array([offset + len]);
  const lenBytes = encodeUintMinimal(BigInt(len));
  const out = new Uint8Array(1 + lenBytes.byteLength);
  out[0] = offset + 55 + lenBytes.byteLength;
  out.set(lenBytes, 1);
  return out;
}

export function rlpEncode(input: RlpInput): Uint8Array {
  if (input instanceof Uint8Array) {
    if (input.byteLength === 1 && input[0]! < 0x80) return input.slice();
    return concatBytes([encodeRlpLength(input.byteLength, 0x80), input]);
  }
  if (!Array.isArray(input)) throw new ForgeError('InvalidInput', 'RLP input must be Uint8Array or array');
  const payload = concatBytes(input.map((item) => rlpEncode(item)));
  return concatBytes([encodeRlpLength(payload.byteLength, 0xc0), payload]);
}

export function signLegacyEip155Transaction(params: SignLegacyTxParams): SignedRawTransaction {
  if (params.chainId < 1n || params.chainId > MAX_U256) throw new ForgeError('InvalidInput', 'chainId must be >= 1');
  if (params.nonce < 0n || params.gasPrice < 0n || params.gasLimit < 21_000n || params.value < 0n) {
    throw new ForgeError('InvalidInput', 'Invalid transaction numeric parameter');
  }
  if (!isNonZeroEvmAddress(params.to)) throw new ForgeError('InvalidInput', 'Transaction destination must be a non-zero EVM address');
  if (!(params.privateKeyBytes instanceof Uint8Array) || params.privateKeyBytes.byteLength !== 32) {
    throw new ForgeError('InvalidInput', 'privateKeyBytes must be 32 bytes');
  }
  const toBytes = new Uint8Array(Buffer.from(params.to.slice(2), 'hex'));
  const baseFields: RlpInput[] = [
    encodeUintMinimal(params.nonce),
    encodeUintMinimal(params.gasPrice),
    encodeUintMinimal(params.gasLimit),
    toBytes,
    encodeUintMinimal(params.value),
    params.data,
  ];
  const digestHex = keccak256Hex(rlpEncode([...baseFields, encodeUintMinimal(params.chainId), new Uint8Array(0), new Uint8Array(0)]));
  const keyCopy = Buffer.from(params.privateKeyBytes);
  let sigHex: string;
  try {
    sigHex = signEvmDigestSecp256k1(digestHex, `0x${keyCopy.toString('hex')}`);
  } finally {
    zeroize(keyCopy);
  }
  const r = BigInt(`0x${sigHex.slice(2, 66)}`);
  const s = BigInt(`0x${sigHex.slice(66, 130)}`);
  const v27 = Number.parseInt(sigHex.slice(130, 132), 16);
  const eip155V = params.chainId * 2n + 35n + BigInt(v27 - 27);
  const signedRlp = rlpEncode([...baseFields, encodeUintMinimal(eip155V), encodeUintMinimal(r), encodeUintMinimal(s)]);
  return { rawTxHex: `0x${Buffer.from(signedRlp).toString('hex')}`, txHash: keccak256Hex(signedRlp) };
}

function parseHexBytes(hex: string, expectedBytes: number, label: string): Uint8Array {
  if (typeof hex !== 'string') throw new ForgeError('InvalidInput', `${label} must be hex string`);
  const m = HEX_DATA_RE.exec(hex);
  if (!m || m[1]!.length !== expectedBytes * 2) throw new ForgeError('InvalidInput', `${label} must be ${expectedBytes} bytes`);
  return new Uint8Array(Buffer.from(m[1]!, 'hex'));
}

function readWordBigInt(data: Uint8Array, wordIndex: number): bigint {
  const start = wordIndex * 32;
  let val = 0n;
  for (let i = 0; i < 32; i++) val = (val << 8n) | BigInt(data[start + i]!);
  return val;
}

function readWordAddress(data: Uint8Array, wordIndex: number): string {
  const start = wordIndex * 32;
  for (let i = 0; i < 12; i++) {
    if (data[start + i] !== 0) throw new ForgeError('InvalidInput', 'Non-zero padding in ABI address word');
  }
  return `0x${Buffer.from(data.subarray(start + 12, start + 32)).toString('hex')}`;
}

export function encodeGetJobCalldata(jobIdHex: string): Uint8Array {
  return concatBytes([SEL_GET_JOB, encodeBytes32(normalizeNonZeroBytes32Hex(jobIdHex, 'jobId'))]);
}

export function decodeGetJobResult(hex: string): ForgeEscrowJobInfo {
  const data = parseHexBytes(hex, 13 * 32, 'getJob result');
  const sponsor = readWordAddress(data, 0);
  const deadline = readWordBigInt(data, 1);
  const quorumBig = readWordBigInt(data, 2);
  const verifierBig = readWordBigInt(data, 3);
  const existsBig = readWordBigInt(data, 4);
  if (deadline > MAX_U64 || quorumBig > 255n || verifierBig > 255n || existsBig > 1n) {
    throw new ForgeError('InvalidInput', 'Malformed getJob ABI fields');
  }
  return {
    sponsor,
    deadline,
    quorumM: Number(quorumBig),
    verifierCount: Number(verifierBig),
    exists: existsBig === 1n,
    totalBudget: readWordBigInt(data, 5),
    slashedBudget: readWordBigInt(data, 6),
    paidBudget: readWordBigInt(data, 7),
    reclaimedBudget: readWordBigInt(data, 8),
    remainingBudget: readWordBigInt(data, 9),
    maxPayoutPerSlot: readWordBigInt(data, 10),
    minWorkerStake: readWordBigInt(data, 11),
    jobSpecHash: `0x${Buffer.from(data.subarray(12 * 32, 13 * 32)).toString('hex')}`,
  };
}

export function encodeClaimedSlotsCalldata(jobIdHex: string, slotHashHex: string): Uint8Array {
  return concatBytes([
    SEL_CLAIMED_SLOTS,
    encodeBytes32(normalizeNonZeroBytes32Hex(jobIdHex, 'jobId')),
    encodeBytes32(normalizeNonZeroBytes32Hex(slotHashHex, 'slotHash')),
  ]);
}

export function decodeBoolResult(hex: string): boolean {
  const v = readWordBigInt(parseHexBytes(hex, 32, 'bool result'), 0);
  if (v > 1n) throw new ForgeError('InvalidInput', 'Malformed ABI bool result');
  return v === 1n;
}

export function encodeBalanceOfCalldata(accountAddress: string): Uint8Array {
  return concatBytes([SEL_ERC20_BALANCE_OF, encodeAddress(accountAddress)]);
}

export function decodeUint256Result(hex: string): bigint {
  return readWordBigInt(parseHexBytes(hex, 32, 'uint256 result'), 0);
}

export interface EncodeClaimSlotPayoutOptions {
  readonly escrowAddress?: string;
  readonly chainId?: number | bigint;
  readonly eip712DigestHex?: string;
}

export function encodeClaimSlotPayoutCalldata(
  receipt: VerifySlotReceipt,
  evmSignatures: readonly string[],
  options?: EncodeClaimSlotPayoutOptions,
): Uint8Array {
  if (!receipt || typeof receipt !== 'object') throw new ForgeError('InvalidInput', 'Missing VerifySlotReceipt');
  if (!Array.isArray(evmSignatures) || evmSignatures.length === 0 || evmSignatures.length > FORGE_MAX_VERIFIERS) {
    throw new ForgeError('InvalidInput', `evmSignatures must contain 1..${FORGE_MAX_VERIFIERS} signatures`);
  }
  if (!isNonZeroEvmAddress(receipt.payoutRecipient)) throw new ForgeError('InvalidInput', 'Invalid payoutRecipient');
  if (options?.escrowAddress !== undefined) {
    if (!isNonZeroEvmAddress(options.escrowAddress)) {
      throw new ForgeError('InvalidInput', 'escrowAddress must be a non-zero EVM address');
    }
    if (receipt.payoutRecipient.toLowerCase() === options.escrowAddress.toLowerCase()) {
      throw new ForgeError('InvalidInput', 'payoutRecipient cannot equal escrowAddress');
    }
  }
  if (typeof receipt.amountUsdc !== 'bigint' || receipt.amountUsdc <= 0n || receipt.amountUsdc > MAX_U256) {
    throw new ForgeError('InvalidUsdcAmount', 'amountUsdc must be a positive uint256 bigint');
  }
  const expiry = toBigIntBounds(receipt.expiry, 1n, MAX_U64, 'expiry');
  const jobId = normalizeNonZeroBytes32Hex(receipt.jobId, 'jobId');
  const slotHash = normalizeNonZeroBytes32Hex(receipt.slotHash, 'slotHash');
  const artifactHash = normalizeNonZeroBytes32Hex(receipt.artifactHash, 'artifactHash');
  const sigEncodings = evmSignatures.map((sig) => {
    if (!isValidEvmSignature(sig)) throw new ForgeError('InvalidSignature', 'Invalid canonical 65-byte low-s EVM signature');
    const raw = new Uint8Array(Buffer.from(sig.slice(2), 'hex'));
    const padded = new Uint8Array(Math.ceil(raw.byteLength / 32) * 32);
    padded.set(raw, 0);
    return concatBytes([encodeUint256(raw.byteLength), padded]);
  });
  let digestHex: string | undefined;
  if (options?.eip712DigestHex !== undefined) {
    digestHex = normalizeNonZeroBytes32Hex(options.eip712DigestHex, 'eip712DigestHex');
  } else if (options?.escrowAddress !== undefined && options?.chainId !== undefined) {
    digestHex = computeVerifySlotDigest(
      { chainId: options.chainId, verifyingContract: options.escrowAddress },
      { jobId, slotHash, artifactHash, payoutRecipient: receipt.payoutRecipient.toLowerCase(), amountUsdc: receipt.amountUsdc, expiry },
    );
  }
  if (digestHex !== undefined) {
    let prevSigner = 0n;
    for (const sig of evmSignatures) {
      const recovered = recoverEvmSignerAddress(digestHex, sig);
      const recoveredBig = BigInt(recovered);
      if (recoveredBig <= prevSigner) {
        throw new ForgeError('InvalidSignature', 'EVM signatures must be ordered by strictly ascending recovered signer address');
      }
      prevSigner = recoveredBig;
    }
  }
  const offsets: Uint8Array[] = [];
  let relOffset = sigEncodings.length * 32;
  for (const enc of sigEncodings) { offsets.push(encodeUint256(relOffset)); relOffset += enc.byteLength; }
  return concatBytes([
    SEL_CLAIM_SLOT_PAYOUT,
    encodeBytes32(jobId),
    encodeBytes32(slotHash),
    encodeBytes32(artifactHash),
    encodeAddress(receipt.payoutRecipient),
    encodeUint256(receipt.amountUsdc),
    encodeUint256(expiry),
    encodeUint256(7 * 32),
    encodeUint256(sigEncodings.length),
    ...offsets,
    ...sigEncodings,
  ]);
}
