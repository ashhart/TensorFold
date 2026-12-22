import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { generateWitnessKeyPair } from '@tensorfold/core';
import {
  EIP712_DOMAIN_TYPEHASH,
  FORGE_ESCROW_NAME,
  FORGE_ESCROW_NAME_HASH,
  FORGE_ESCROW_VERSION,
  FORGE_ESCROW_VERSION_HASH,
  SECP256K1N_HALF,
  SLASH_WORKER_TYPEHASH,
  VERIFY_SLOT_TYPEHASH,
  clonePayoutAttestation,
  computeEscrowJobId,
  computeForgeDomainSeparator,
  computeSlashWorkerDigest,
  computeSlotHash,
  computeVerifySlotDigest,
  deriveEvmAddressFromSecp256k1PrivateKey,
  encodeAddress,
  encodeBytes32,
  encodeUint256,
  keccak256,
  keccak256Hex,
  mergeQuorumAttestations,
  recoverEvmSignerAddress,
  signEvmDigestSecp256k1,
  signPayoutAttestation,
  verifyPayoutAttestation,
  type ForgeEip712Domain,
  type VerifySlotReceipt,
} from '../src/eip712.js';
import { FORGE_MAX_VERIFIERS, ForgeError } from '../src/types.js';

const ESCROW_ADDR = '0x1111111111111111111111111111111111111111';
const RECIPIENT_ADDR = '0x2222222222222222222222222222222222222222';
const JOB_ID = `0x${'ab'.repeat(32)}`;
const ARTIFACT_HASH = `0x${'cd'.repeat(32)}`;

// Standard Foundry Anvil test private keys (0, 1, 2) with strictly ordered addresses: ADDR_LOW < ADDR_MID < ADDR_HIGH.
const TEST_PK_HIGH = '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80';
const TEST_PK_MID = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d';
const TEST_PK_LOW = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
const TEST_ADDR_HIGH = '0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266';
const TEST_ADDR_MID = '0x70997970C51812dc3A010C7d01b50e0d17dc79C8';
const TEST_ADDR_LOW = '0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC';

// Distinct valid low-s secp256k1 signature for the same key using nonce k = 1 (R = G) to test conflicting-sig rejection.
function signWithNonceOne(digestHex: string, privateKeyHex: string): string {
  const N = 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141n;
  const GX = 0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798n;
  const d = BigInt(privateKeyHex);
  const z = BigInt(digestHex) % N;
  let s = (z + ((GX * d) % N)) % N;
  let recId = 0; // GY is even
  if (s > SECP256K1N_HALF) {
    s = N - s;
    recId ^= 1;
  }
  const v = 27 + recId;
  return `0x${GX.toString(16).padStart(64, '0')}${s.toString(16).padStart(64, '0')}${v.toString(16).padStart(2, '0')}`;
}

describe('keccak256 and ForgeEscrow EIP-712 parity', () => {
  it('matches Ethereum Keccak-256 vectors (0x01 pad) and every ForgeEscrow.sol constant byte-for-byte', () => {
    assert.equal(
      keccak256Hex(''),
      '0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470',
    );
    assert.equal(
      keccak256Hex('abc'),
      '0x4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45',
    );
    // Exact Foundry cast keccak vectors across the 136-byte Keccak-256 rate boundary (135, 136, 137, 200 bytes)
    assert.equal(
      keccak256Hex('a'.repeat(135)),
      '0x34367dc248bbd832f4e3e69dfaac2f92638bd0bbd18f2912ba4ef454919cf446',
    );
    assert.equal(
      keccak256Hex('a'.repeat(136)),
      '0xa6c4d403279fe3e0af03729caada8374b5ca54d8065329a3ebcaeb4b60aa386e',
    );
    assert.equal(
      keccak256Hex('a'.repeat(137)),
      '0xd869f639c7046b4929fc92a4d988a8b22c55fbadb802c0c66ebcd484f1915f39',
    );
    assert.equal(
      keccak256Hex('a'.repeat(200)),
      '0x96ea54061def936c4be90b518992fdc6f12f535068a256229aca54267b4d084d',
    );

    assert.equal(
      keccak256Hex('EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)'),
      EIP712_DOMAIN_TYPEHASH,
    );
    assert.equal(
      EIP712_DOMAIN_TYPEHASH,
      '0x8b73c3c69bb8fe3d512ecc4cf759cc79239f7b179b0ffacaa9a75d522b39400f',
    );
    assert.equal(keccak256Hex(FORGE_ESCROW_NAME), FORGE_ESCROW_NAME_HASH);
    assert.equal(
      FORGE_ESCROW_NAME_HASH,
      '0x639f1c5bf17b4f0a5919db69137010b6e94c0cb1fb9f5160300ad05fa1521b48',
    );
    assert.equal(keccak256Hex(FORGE_ESCROW_VERSION), FORGE_ESCROW_VERSION_HASH);
    assert.equal(
      FORGE_ESCROW_VERSION_HASH,
      '0xc89efdaa54c0f20c7adf612882df0950f5a951637e0307cdcb4c672f298b8bc6',
    );
    assert.equal(
      keccak256Hex(
        'VerifySlot(bytes32 jobId,bytes32 slotHash,bytes32 artifactHash,address payoutRecipient,uint256 amountUsdc,uint64 expiry)',
      ),
      VERIFY_SLOT_TYPEHASH,
    );
    assert.equal(
      VERIFY_SLOT_TYPEHASH,
      '0xfc8614381cf1177a259deec7eae6595966e792b43bb8244d7b2cef174e7daf23',
    );
    assert.equal(
      keccak256Hex('SlashWorker(bytes32 jobId,bytes32 workerKeyHash,bytes32 evidenceHash,uint64 expiry)'),
      SLASH_WORKER_TYPEHASH,
    );
    assert.equal(
      SLASH_WORKER_TYPEHASH,
      '0x2b024db0b55feea2f05bae971c8baf7b36c5bde9b1682c6cb8f24ce769b87013',
    );
  });

  it('encodes ABI 32-byte words strictly and enforces bounds', () => {
    const b32 = encodeBytes32('12'.repeat(32));
    assert.equal(b32.byteLength, 32);
    assert.equal(b32[0], 0x12);
    assert.equal(b32[31], 0x12);

    const addr = encodeAddress(ESCROW_ADDR);
    assert.equal(addr.byteLength, 32);
    assert.deepEqual(Array.from(addr.subarray(0, 12)), new Array(12).fill(0));
    assert.equal(addr[12], 0x11);
    assert.equal(addr[31], 0x11);

    const u = encodeUint256(8453n);
    assert.equal(u.byteLength, 32);
    assert.equal(u[30], 0x21);
    assert.equal(u[31], 0x05);

    const maxU256 = (1n << 256n) - 1n;
    assert.deepEqual(Array.from(encodeUint256(maxU256)), new Array(32).fill(0xff));

    assert.throws(() => encodeUint256(-1n), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    assert.throws(() => encodeUint256(maxU256 + 1n), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    assert.throws(() => encodeUint256(1.5), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    assert.throws(() => encodeAddress('0x1234'), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    assert.throws(() => encodeBytes32('0xdead'), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
  });

  it('computes domain-separated EIP-712 VerifySlot and SlashWorker digests matching ForgeEscrow.sol', () => {
    const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: ESCROW_ADDR };
    const domSep = computeForgeDomainSeparator(8453, ESCROW_ADDR);
    // Exact Foundry-computed DOMAIN_SEPARATOR for ForgeEscrow(chainId=8453, verifyingContract=0x1111...1111)
    assert.equal(domSep, '0xf7082555962732b2a558eb75b4f4a414268f63857483c7718df6c59f601940f0');
    const otherChainSep = computeForgeDomainSeparator(1, ESCROW_ADDR);
    assert.notEqual(domSep, otherChainSep);

    const slotHash0 = computeSlotHash(JOB_ID, 0, 0);
    const slotHash1 = computeSlotHash(JOB_ID, 0, 1);
    const slotHashR1 = computeSlotHash(JOB_ID, 1, 0);
    assert.notEqual(slotHash0, slotHash1);
    assert.notEqual(slotHash0, slotHashR1);

    const fixedSlotHash = `0x${'12'.repeat(32)}`;
    const receipt: VerifySlotReceipt = {
      jobId: JOB_ID,
      slotHash: fixedSlotHash,
      artifactHash: ARTIFACT_HASH,
      payoutRecipient: RECIPIENT_ADDR,
      amountUsdc: 2_500_000n,
      expiry: 1_700_086_400,
    };
    const digest = computeVerifySlotDigest(domain, receipt);
    assert.equal(digest, '0x8f8759a281f0bac9c7a9812ce312a754157f805a6a13d6707ca3c9a27ac20401');

    // Manually assemble ForgeEscrow.sol _hashTypedData(hashVerifySlot(receipt))
    const structPreimage = Buffer.concat([
      encodeBytes32(VERIFY_SLOT_TYPEHASH),
      encodeBytes32(receipt.jobId),
      encodeBytes32(receipt.slotHash),
      encodeBytes32(receipt.artifactHash),
      encodeAddress(receipt.payoutRecipient),
      encodeUint256(receipt.amountUsdc),
      encodeUint256(receipt.expiry),
    ]);
    const manualDigest = keccak256Hex(
      Buffer.concat([Buffer.from([0x19, 0x01]), encodeBytes32(domSep), keccak256(structPreimage)]),
    );
    assert.equal(digest, manualDigest);

    const slashDigest = computeSlashWorkerDigest(domain, {
      jobId: JOB_ID,
      workerKeyHash: `0x${'11'.repeat(32)}`,
      evidenceHash: `0x${'22'.repeat(32)}`,
      expiry: 1_700_086_400n,
    });
    assert.equal(slashDigest, '0xa83333d80bcd134ab4c63e4cc2c29a46ebd0987ce2514bfba991672681ab6d0b');
    assert.notEqual(slashDigest, digest);

    // Reject zero addresses and uint64 overflow
    assert.throws(
      () => computeForgeDomainSeparator(8453, `0x${'0'.repeat(40)}`),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => computeVerifySlotDigest(domain, { ...receipt, expiry: 1n << 64n }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => computeVerifySlotDigest(domain, { ...receipt, amountUsdc: -1n }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidUsdcAmount',
    );
  });

  it('round-trips P-256 payout attestation + optional evmSigner hook and rejects any tampered field', async () => {
    const verifierKp = generateWitnessKeyPair();
    const otherKp = generateWitnessKeyPair();
    const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: ESCROW_ADDR };
    const receipt: VerifySlotReceipt = {
      jobId: JOB_ID,
      slotHash: computeSlotHash(JOB_ID, 2, 5),
      artifactHash: ARTIFACT_HASH,
      payoutRecipient: RECIPIENT_ADDR,
      amountUsdc: 5_000_000n,
      expiry: 1_700_090_000,
    };

    const seenDigests: string[] = [];
    const expectedEvmAddr = deriveEvmAddressFromSecp256k1PrivateKey(TEST_PK_HIGH);
    let issuedEvmSig = '';
    const att = await signPayoutAttestation({
      domain,
      receipt,
      signer: verifierKp,
      evmSigner: async (digestHex) => {
        seenDigests.push(digestHex);
        issuedEvmSig = signEvmDigestSecp256k1(digestHex, TEST_PK_HIGH);
        return issuedEvmSig;
      },
    });

    assert.equal(seenDigests.length, 1);
    assert.equal(seenDigests[0], att.eip712DigestHex);
    assert.deepEqual(att.evmSignatures, [issuedEvmSig]);
    assert.deepEqual(att.evmSigners, [expectedEvmAddr]);
    assert.equal(verifyPayoutAttestation(att, { expectedDomain: domain, expectedVerifierPubKeyHex: verifierKp.publicKeyHex }), true);

    // Standalone KeyObject signing also round-trips cleanly
    const att2 = await signPayoutAttestation({
      domain,
      receipt,
      signer: verifierKp.privateKey,
      verifierPubKeyHex: verifierKp.publicKeyHex,
    });
    assert.equal(verifyPayoutAttestation(att2), true);

    // Every tampered field must fail verification
    assert.equal(verifyPayoutAttestation({ ...att, amountUsdc: att.amountUsdc + 1n }), false);
    assert.equal(verifyPayoutAttestation({ ...att, payoutRecipient: '0x3333333333333333333333333333333333333333' }), false);
    assert.equal(verifyPayoutAttestation({ ...att, expiry: att.expiry + 1 }), false);
    assert.equal(verifyPayoutAttestation({ ...att, jobId: `0x${'ff'.repeat(32)}` }), false);
    assert.equal(verifyPayoutAttestation({ ...att, slotHash: `0x${'ee'.repeat(32)}` }), false);
    assert.equal(verifyPayoutAttestation({ ...att, artifactHash: `0x${'dd'.repeat(32)}` }), false);
    assert.equal(verifyPayoutAttestation({ ...att, chainId: 1 }), false);
    assert.equal(verifyPayoutAttestation({ ...att, eip712DigestHex: `0x${'00'.repeat(32)}` }), false);
    assert.equal(verifyPayoutAttestation({ ...att, verifierSigHex: `${att.verifierSigHex.slice(0, 126)}ff` }), false);
    assert.equal(verifyPayoutAttestation(att, { expectedVerifierPubKeyHex: otherKp.publicKeyHex }), false);
    assert.equal(verifyPayoutAttestation(att, { expectedDomain: { chainId: 1, verifyingContract: ESCROW_ADDR } }), false);
    assert.equal(verifyPayoutAttestation({ ...att, jobId: att.jobId.toUpperCase().replace('0X', '0x') }), false);
    assert.equal(verifyPayoutAttestation({ ...att, evmSignatures: ['0x1234'] }), false);

    // Malformed evmSigner return fails closed
    await assert.rejects(
      () => signPayoutAttestation({ domain, receipt, signer: verifierKp, evmSigner: async () => '0x1234' }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );
  });

  it('enforces low-s/v secp256k1 bounds, non-zero bytes32/amount/expiry, address normalization, nowUnix, and computeEscrowJobId', async () => {
    const verifierKp = generateWitnessKeyPair();
    const otherKp = generateWitnessKeyPair();
    const mixedEscrow = '0xAbCdEf0123456789AbCdEf0123456789AbCdEf01';
    const mixedRecipient = '0xDeAdBeEf00000000000000000000000000001234';
    const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: mixedEscrow };
    const receipt: VerifySlotReceipt = {
      jobId: JOB_ID,
      slotHash: computeSlotHash(JOB_ID, 0, 1),
      artifactHash: ARTIFACT_HASH,
      payoutRecipient: mixedRecipient,
      amountUsdc: 1_000_000n,
      expiry: 1_700_090_000,
    };

    // High-s (SECP256K1N_HALF + 1), zero-s, zero-r, and invalid v fail closed
    const highSHex = (SECP256K1N_HALF + 1n).toString(16).padStart(64, '0');
    const lowSHex = SECP256K1N_HALF.toString(16).padStart(64, '0');
    const badSigs = [
      `0x${'11'.repeat(32)}${highSHex}1b`,
      `0x${'11'.repeat(32)}${'00'.repeat(32)}1b`,
      `0x${'00'.repeat(32)}${lowSHex}1b`,
      `0x${'11'.repeat(32)}${lowSHex}1a`,
      `0x${'11'.repeat(32)}${lowSHex}1d`,
      `0x${'11'.repeat(32)}${lowSHex}00`,
    ];
    for (const badSig of badSigs) {
      await assert.rejects(
        () => signPayoutAttestation({ domain, receipt, signer: verifierKp, evmSigner: async () => badSig }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
      );
    }

    const validLowSSig = signEvmDigestSecp256k1(computeVerifySlotDigest(domain, receipt), TEST_PK_MID);
    const nonCurveSig = `0x${'11'.repeat(32)}${lowSHex}1c`;
    await assert.rejects(
      () => signPayoutAttestation({ domain, receipt, signer: verifierKp, evmSigner: async () => nonCurveSig }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );
    const att = await signPayoutAttestation({
      domain,
      receipt,
      signer: verifierKp,
      evmSigner: async (digestHex) => signEvmDigestSecp256k1(digestHex, TEST_PK_MID),
      evmSignerAddress: TEST_ADDR_MID,
    });
    assert.equal(att.payoutRecipient, mixedRecipient.toLowerCase());
    assert.equal(att.verifyingContract, mixedEscrow.toLowerCase());
    assert.deepEqual(att.evmSignatures, [validLowSSig]);
    assert.deepEqual(att.evmSigners, [TEST_ADDR_MID.toLowerCase()]);
    assert.equal(verifyPayoutAttestation(att, { expectedDomain: domain, nowUnix: receipt.expiry as number }), true);
    // Mixed-case transport representation still verifies cleanly
    assert.equal(
      verifyPayoutAttestation({ ...att, payoutRecipient: mixedRecipient, verifyingContract: mixedEscrow }, { expectedDomain: domain }),
      true,
    );
    // Expiration enforced when nowUnix is provided
    assert.equal(verifyPayoutAttestation(att, { nowUnix: (receipt.expiry as number) + 1 }), false);
    // P3-6: empty expectedVerifierPubKeyHex MUST fail closed (never treated as unset)
    assert.equal(verifyPayoutAttestation(att, { expectedVerifierPubKeyHex: '' }), false);
    // Tampered high-s / bad-v / non-curve-r on attestation fails verification
    for (const badSig of [...badSigs, nonCurveSig]) {
      assert.equal(verifyPayoutAttestation({ ...att, evmSignatures: [badSig] }), false);
      assert.equal(verifyPayoutAttestation({ ...att, evmSignatures: [badSig], evmSigners: undefined }), false);
    }

    // Mismatched verifierPubKeyHex vs signer.publicKeyHex rejected
    await assert.rejects(
      () => signPayoutAttestation({ domain, receipt, signer: verifierKp, verifierPubKeyHex: otherKp.publicKeyHex }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );

    // Reject bytes32(0), amountUsdc === 0n, expiry === 0, and payoutRecipient === verifyingContract
    const zero32 = `0x${'00'.repeat(32)}`;
    assert.throws(() => computeVerifySlotDigest(domain, { ...receipt, jobId: zero32 }), ForgeError);
    assert.throws(() => computeVerifySlotDigest(domain, { ...receipt, slotHash: zero32 }), ForgeError);
    assert.throws(() => computeVerifySlotDigest(domain, { ...receipt, artifactHash: zero32 }), ForgeError);
    assert.throws(() => computeVerifySlotDigest(domain, { ...receipt, amountUsdc: 0n }), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidUsdcAmount');
    assert.throws(() => computeVerifySlotDigest(domain, { ...receipt, expiry: 0 }), ForgeError);
    assert.throws(() => computeVerifySlotDigest(domain, { ...receipt, payoutRecipient: mixedEscrow.toLowerCase() }), ForgeError);
    assert.throws(() => computeSlotHash(zero32, 0, 0), ForgeError);
    assert.throws(
      () => computeSlashWorkerDigest(domain, { jobId: JOB_ID, workerKeyHash: zero32, evidenceHash: ARTIFACT_HASH, expiry: 100 }),
      ForgeError,
    );
    assert.throws(
      () => computeSlashWorkerDigest(domain, { jobId: JOB_ID, workerKeyHash: JOB_ID, evidenceHash: ARTIFACT_HASH, expiry: 0 }),
      ForgeError,
    );

    // computeEscrowJobId matches keccak256(abi.encode(sponsor, jobSpecHash, salt))
    const salt = `0x${'00'.repeat(31)}07`;
    const jobId = computeEscrowJobId(mixedRecipient, ARTIFACT_HASH, salt);
    const manualJobId = keccak256Hex(Buffer.concat([
      encodeAddress(mixedRecipient),
      encodeBytes32(ARTIFACT_HASH),
      encodeBytes32(salt),
    ]));
    assert.equal(jobId, manualJobId);
    assert.throws(() => computeEscrowJobId(`0x${'0'.repeat(40)}`, ARTIFACT_HASH, salt), ForgeError);
    assert.throws(() => computeEscrowJobId(mixedRecipient, zero32, salt), ForgeError);
  });

  it('merges multi-verifier quorum attestations, sorts evmSignatures strictly ascending by recovered EVM signer address, and computes payoutReady', async () => {
    const v1 = generateWitnessKeyPair();
    const v2 = generateWitnessKeyPair();
    const v3 = generateWitnessKeyPair();
    const v4 = generateWitnessKeyPair();
    const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: ESCROW_ADDR };
    const receipt: VerifySlotReceipt = {
      jobId: JOB_ID,
      slotHash: computeSlotHash(JOB_ID, 0, 3),
      artifactHash: ARTIFACT_HASH,
      payoutRecipient: RECIPIENT_ADDR,
      amountUsdc: 3_000_000n,
      expiry: 1_700_172_800,
    };

    const addrHigh = TEST_ADDR_HIGH;
    const addrLow = TEST_ADDR_LOW;
    const addrMid = TEST_ADDR_MID;
    const digest = computeVerifySlotDigest(domain, receipt);
    const sigHigh = signEvmDigestSecp256k1(digest, TEST_PK_HIGH);
    const sigLow = signEvmDigestSecp256k1(digest, TEST_PK_LOW);
    const sigMid = signEvmDigestSecp256k1(digest, TEST_PK_MID);

    // Invalid evmSignerAddress rejected fail-closed
    await assert.rejects(
      () => signPayoutAttestation({
        domain,
        receipt,
        signer: v1,
        evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
        evmSignerAddress: `0x${'0'.repeat(40)}`,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Intentionally pass signers in non-ascending order (high, low, mid)
    const attHigh = await signPayoutAttestation({
      domain,
      receipt,
      signer: v1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
      evmSignerAddress: addrHigh,
    });
    const attLow = await signPayoutAttestation({
      domain,
      receipt,
      signer: v2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
      evmSignerAddress: addrLow,
    });
    const attMid = await signPayoutAttestation({
      domain,
      receipt,
      signer: v3,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_MID),
      evmSignerAddress: addrMid,
    });
    assert.deepEqual(attHigh.evmSigners, [addrHigh.toLowerCase()]);

    const merged = mergeQuorumAttestations([attHigh, attLow, attMid], 2);
    assert.equal(merged.payoutReady, true);
    assert.deepEqual(merged.attestation.evmSigners, [
      addrLow.toLowerCase(),
      addrMid.toLowerCase(),
      addrHigh.toLowerCase(),
    ]);
    assert.deepEqual(merged.attestation.evmSignatures, [sigLow, sigMid, sigHigh]);
    assert.equal(merged.attestation.verifierAttestations?.length, 3);
    assert.equal(verifyPayoutAttestation(merged.attestation, { expectedDomain: domain }), true);
    // expectedVerifierPubKeyHex matches primary AND secondary quorum members, rejecting non-members
    assert.equal(verifyPayoutAttestation(merged.attestation, { expectedVerifierPubKeyHex: v1.publicKeyHex }), true);
    assert.equal(verifyPayoutAttestation(merged.attestation, { expectedVerifierPubKeyHex: v2.publicKeyHex }), true);
    assert.equal(verifyPayoutAttestation(merged.attestation, { expectedVerifierPubKeyHex: v3.publicKeyHex }), true);
    assert.equal(verifyPayoutAttestation(merged.attestation, { expectedVerifierPubKeyHex: v4.publicKeyHex }), false);

    // Strictly ascending BigInt order invariant (matching ForgeEscrow.sol signer > lastSigner)
    for (let i = 1; i < merged.attestation.evmSigners!.length; i++) {
      assert.ok(BigInt(merged.attestation.evmSigners![i - 1]!) < BigInt(merged.attestation.evmSigners![i]!));
    }

    // Tampered secondary verifierAttestations entry, missing primary in verifierAttestations, descending EVM order, or mismatched evmSigners fail verifyPayoutAttestation
    const tamperedSecondary = {
      ...merged.attestation,
      verifierAttestations: [
        merged.attestation.verifierAttestations![0]!,
        {
          ...merged.attestation.verifierAttestations![1]!,
          verifierSigHex: `${merged.attestation.verifierAttestations![1]!.verifierSigHex.slice(0, 126)}ff`,
        },
      ],
    };
    assert.equal(verifyPayoutAttestation(tamperedSecondary), false);
    assert.equal(
      verifyPayoutAttestation({
        ...merged.attestation,
        verifierAttestations: [merged.attestation.verifierAttestations![1]!],
      }),
      false,
    );
    assert.equal(
      verifyPayoutAttestation({
        ...merged.attestation,
        evmSignatures: [sigHigh, sigMid, sigLow],
        evmSigners: [addrHigh.toLowerCase(), addrMid.toLowerCase(), addrLow.toLowerCase()],
      }),
      false,
    );
    assert.equal(
      verifyPayoutAttestation({
        ...merged.attestation,
        evmSignatures: [sigHigh, sigLow],
        evmSigners: undefined,
      }),
      false,
    );
    assert.equal(verifyPayoutAttestation({ ...merged.attestation, evmSigners: [addrLow.toLowerCase(), addrLow.toLowerCase(), addrHigh.toLowerCase()] }), false);
    assert.equal(verifyPayoutAttestation({ ...merged.attestation, evmSigners: [addrLow.toLowerCase()], evmSignatures: [] }), false);
    assert.equal(verifyPayoutAttestation({ ...merged.attestation, evmSigners: [addrLow.toLowerCase()], evmSignatures: undefined }), false);

    // P-256 quorum met but fewer than minQuorumVerifiers EVM signatures -> payoutReady: false
    const attNoEvm1 = await signPayoutAttestation({ domain, receipt, signer: v1 });
    const attNoEvm2 = await signPayoutAttestation({ domain, receipt, signer: v2 });
    const p256Only = mergeQuorumAttestations([attNoEvm1, attNoEvm2], 2);
    assert.equal(p256Only.payoutReady, false);
    assert.equal(p256Only.attestation.evmSignatures, undefined);
    assert.equal(verifyPayoutAttestation(p256Only.attestation), true);

    const partialEvm = mergeQuorumAttestations([attHigh, attNoEvm2], 2);
    assert.equal(partialEvm.payoutReady, false);
    assert.deepEqual(partialEvm.attestation.evmSignatures, [sigHigh]);
    assert.deepEqual(partialEvm.attestation.evmSigners, [addrHigh.toLowerCase()]);

    // Two verifiers omitting evmSignerAddress STILL recover true addresses via ecrecover, sort strictly ascending, and deduplicate same-key signers!
    const attOmitHigh = await signPayoutAttestation({
      domain,
      receipt,
      signer: v1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
    });
    const attOmitLow = await signPayoutAttestation({
      domain,
      receipt,
      signer: v2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    assert.deepEqual(attOmitHigh.evmSigners, [addrHigh.toLowerCase()]);
    assert.deepEqual(attOmitLow.evmSigners, [addrLow.toLowerCase()]);
    const mergedOmitted = mergeQuorumAttestations([attOmitHigh, attOmitLow], 2);
    assert.equal(mergedOmitted.payoutReady, true);
    assert.deepEqual(mergedOmitted.attestation.evmSigners, [addrLow.toLowerCase(), addrHigh.toLowerCase()]);
    assert.deepEqual(mergedOmitted.attestation.evmSignatures, [sigLow, sigHigh]);

    // 2 verifiers omitting evmSignerAddress sharing 1 EVM key yield payoutReady: false for minQuorumVerifiers: 2!
    const attShared1 = await signPayoutAttestation({
      domain,
      receipt,
      signer: v1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    const attShared2 = await signPayoutAttestation({
      domain,
      receipt,
      signer: v2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    const dedupShared = mergeQuorumAttestations([attShared1, attShared2], 2);
    assert.equal(dedupShared.payoutReady, false);
    assert.deepEqual(dedupShared.attestation.evmSigners, [addrLow.toLowerCase()]);
    assert.deepEqual(dedupShared.attestation.evmSignatures, [sigLow]);

    // Conflicting valid EVM signatures for the same recovered signer address MUST fail closed
    const altSigHigh = signWithNonceOne(digest, TEST_PK_HIGH);
    assert.notEqual(altSigHigh.toLowerCase(), sigHigh.toLowerCase());
    assert.equal(recoverEvmSignerAddress(digest, altSigHigh), addrHigh.toLowerCase());
    const attConflict = await signPayoutAttestation({
      domain,
      receipt,
      signer: v2,
      evmSigner: async () => altSigHigh,
      evmSignerAddress: addrHigh,
    });
    assert.throws(
      () => mergeQuorumAttestations([attHigh, attConflict], 2),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );

    // Duplicate verifierPubKeyHex cannot satisfy minQuorumVerifiers=2
    const attV1Again = await signPayoutAttestation({
      domain,
      receipt,
      signer: v1,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
      evmSignerAddress: addrHigh,
    });
    assert.throws(
      () => mergeQuorumAttestations([attHigh, attV1Again], 2),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Mismatched expiry / digest between verifiers MUST fail closed
    const attDiffExpiry = await signPayoutAttestation({
      domain,
      receipt: { ...receipt, expiry: (receipt.expiry as number) + 1 },
      signer: v2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
      evmSignerAddress: addrLow,
    });
    assert.throws(
      () => mergeQuorumAttestations([attHigh, attDiffExpiry], 2),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Fewer attestations than minQuorumVerifiers fails closed
    assert.throws(
      () => mergeQuorumAttestations([attHigh], 2),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
  });

  it('cross-checks secp256k1 signing/recovery against Foundry cast wallet sign --no-hash vectors, rejects synthetic wrong-signer sigs, and freezes clones', async () => {
    // Exact Foundry `cast wallet sign --no-hash` vectors for VerifySlot digest 0x8f8759...0401
    const foundryDigest = '0x8f8759a281f0bac9c7a9812ce312a754157f805a6a13d6707ca3c9a27ac20401';
    const castVectors = [
      {
        pk: TEST_PK_HIGH,
        addr: TEST_ADDR_HIGH.toLowerCase(),
        sig: '0x6efbcbe220e1976ec97b097ec608cd1954f8ed9a77283085c7ed9d0ae0483ebd04fe135d37e6e0763c80161141e278746df44842de38122d75ff14806913f70e1c',
      },
      {
        pk: TEST_PK_MID,
        addr: TEST_ADDR_MID.toLowerCase(),
        sig: '0x45450ed8161b18e21eea6733d3157215f9bb253d833ead786417903b1f8b877818ec3a358adf38b4a6d731e4081d2bcf3cb531a15c666fe8c6f34832c9c0ea0f1c',
      },
      {
        pk: TEST_PK_LOW,
        addr: TEST_ADDR_LOW.toLowerCase(),
        sig: '0xa314ce588a5214908ac845ea52121e48aba92b0f2e5384f1b41758c6746feaad66f9289ef18ff02959e54b91191c5b4db953eb4791d657cdb0a13cad99139b1a1b',
      },
    ];
    for (const vec of castVectors) {
      assert.equal(deriveEvmAddressFromSecp256k1PrivateKey(vec.pk), vec.addr);
      assert.equal(signEvmDigestSecp256k1(foundryDigest, vec.pk), vec.sig);
      assert.equal(recoverEvmSignerAddress(foundryDigest, vec.sig), vec.addr);
    }

    // Reject invalid private keys
    assert.throws(() => deriveEvmAddressFromSecp256k1PrivateKey(`0x${'00'.repeat(32)}`), ForgeError);
    assert.throws(
      () => deriveEvmAddressFromSecp256k1PrivateKey('0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141'),
      ForgeError,
    );
    assert.throws(() => signEvmDigestSecp256k1('0x1234', TEST_PK_LOW), ForgeError);

    // Random synthetic low-s 65-byte hex with wrong signer fails signPayoutAttestation (when evmSignerAddress supplied) and verifyPayoutAttestation when tampered
    const verifierKp = generateWitnessKeyPair();
    const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: ESCROW_ADDR };
    const receipt: VerifySlotReceipt = {
      jobId: JOB_ID,
      slotHash: `0x${'12'.repeat(32)}`,
      artifactHash: ARTIFACT_HASH,
      payoutRecipient: RECIPIENT_ADDR,
      amountUsdc: 2_500_000n,
      expiry: 1_700_086_400,
    };
    const syntheticLowSSig = `0x${'aa'.repeat(32)}${'55'.repeat(32)}1b`;
    await assert.rejects(
      () => signPayoutAttestation({
        domain,
        receipt,
        signer: verifierKp,
        evmSigner: async () => syntheticLowSSig,
        evmSignerAddress: TEST_ADDR_HIGH,
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );
    const validAtt = await signPayoutAttestation({
      domain,
      receipt,
      signer: verifierKp,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_HIGH),
      evmSignerAddress: TEST_ADDR_HIGH,
    });
    assert.equal(verifyPayoutAttestation(validAtt), true);
    assert.equal(verifyPayoutAttestation({ ...validAtt, evmSignatures: [syntheticLowSSig] }), false);
    assert.equal(verifyPayoutAttestation({ ...validAtt, evmSigners: [TEST_ADDR_LOW.toLowerCase()] }), false);

    // clonePayoutAttestation deep-clones and freezes nested arrays/entries
    const v2 = generateWitnessKeyPair();
    const att2 = await signPayoutAttestation({
      domain,
      receipt,
      signer: v2,
      evmSigner: async (d) => signEvmDigestSecp256k1(d, TEST_PK_LOW),
    });
    const merged = mergeQuorumAttestations([validAtt, att2], 2);
    const cloned = clonePayoutAttestation(merged.attestation);
    assert.notEqual(cloned, merged.attestation);
    assert.notEqual(cloned.evmSignatures, merged.attestation.evmSignatures);
    assert.notEqual(cloned.evmSigners, merged.attestation.evmSigners);
    assert.notEqual(cloned.verifierAttestations, merged.attestation.verifierAttestations);
    assert.notEqual(cloned.verifierAttestations![0], merged.attestation.verifierAttestations![0]);
    assert.equal(Object.isFrozen(cloned), true);
    assert.equal(Object.isFrozen(cloned.evmSignatures), true);
    assert.equal(Object.isFrozen(cloned.evmSigners), true);
    assert.equal(Object.isFrozen(cloned.verifierAttestations), true);
    assert.equal(Object.isFrozen(cloned.verifierAttestations![0]), true);
    assert.throws(() => { (cloned.evmSignatures as string[]).push('0x00'); }, TypeError);
    assert.throws(() => { (cloned.verifierAttestations![0] as { verifierSigHex: string }).verifierSigHex = '00'; }, TypeError);
  });

  it('caps mergeQuorumAttestations and verifyPayoutAttestation at FORGE_MAX_VERIFIERS (32)', async () => {
    const domain: ForgeEip712Domain = { chainId: 8453, verifyingContract: ESCROW_ADDR };
    const receipt: VerifySlotReceipt = {
      jobId: JOB_ID,
      slotHash: `0x${'34'.repeat(32)}`,
      artifactHash: ARTIFACT_HASH,
      payoutRecipient: RECIPIENT_ADDR,
      amountUsdc: 1_000_000n,
      expiry: 1_700_086_400,
    };
    const baseAtt = await signPayoutAttestation({ domain, receipt, signer: generateWitnessKeyPair() });

    // Rejects > FORGE_MAX_VERIFIERS attestations before verifying/sorting
    const oversized = Array.from({ length: FORGE_MAX_VERIFIERS + 1 }, () => baseAtt);
    assert.throws(
      () => mergeQuorumAttestations(oversized, 1),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    assert.throws(
      () => mergeQuorumAttestations([baseAtt], FORGE_MAX_VERIFIERS + 1),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Rejects merged distinct verifiers exceeding FORGE_MAX_VERIFIERS via pre-merged attestations
    const verifiers = Array.from({ length: FORGE_MAX_VERIFIERS + 1 }, () => generateWitnessKeyPair());
    const signedAll = await Promise.all(
      verifiers.map((kp) => signPayoutAttestation({ domain, receipt, signer: kp })),
    );
    const halfA = mergeQuorumAttestations(signedAll.slice(0, 17), 1).attestation;
    const halfB = mergeQuorumAttestations(signedAll.slice(17, FORGE_MAX_VERIFIERS + 1), 1).attestation;
    assert.throws(
      () => mergeQuorumAttestations([halfA, halfB], 1),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );

    // Exactly FORGE_MAX_VERIFIERS distinct verifiers succeeds
    const exactMax = mergeQuorumAttestations(signedAll.slice(0, FORGE_MAX_VERIFIERS), FORGE_MAX_VERIFIERS);
    assert.equal(exactMax.attestation.verifierAttestations?.length, FORGE_MAX_VERIFIERS);
    assert.equal(verifyPayoutAttestation(exactMax.attestation), true);

    // verifyPayoutAttestation rejects > FORGE_MAX_VERIFIERS verifierAttestations entries
    const tamperedTooMany = {
      ...exactMax.attestation,
      verifierAttestations: [
        ...(exactMax.attestation.verifierAttestations ?? []),
        { verifierPubKeyHex: signedAll[FORGE_MAX_VERIFIERS]!.verifierPubKeyHex, verifierSigHex: signedAll[FORGE_MAX_VERIFIERS]!.verifierSigHex },
      ],
    };
    assert.equal(verifyPayoutAttestation(tamperedTooMany), false);
  });
});
