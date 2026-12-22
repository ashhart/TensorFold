import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import { describe, it } from 'node:test';
import {
  DEFAULT_MAX_GAS_PRICE_WEI,
  ForgeError,
  ForgeEscrowRelayer,
  MAX_ALLOWED_GAS_PRICE_WEI,
  computeVerifySlotDigest,
  decodeBoolResult,
  decodeGetJobResult,
  decodeUint256Result,
  deriveEvmAddressFromSecp256k1PrivateKey,
  encodeAddress,
  encodeBalanceOfCalldata,
  encodeBytes32,
  encodeClaimSlotPayoutCalldata,
  encodeClaimedSlotsCalldata,
  encodeGetJobCalldata,
  encodeUint256,
  encodeUintMinimal,
  keccak256,
  keccak256Hex,
  recoverEvmSignerAddress,
  rlpEncode,
  signEvmDigestSecp256k1,
  signLegacyEip155Transaction,
  type VerifySlotReceipt,
} from '../src/index.js';

const ANVIL_PK0 = '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80';
const ANVIL_ADDR0 = '0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266';
const VERIFIER1_PK = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d';
const VERIFIER2_PK = '0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a';
const ESCROW = '0x1111111111111111111111111111111111111111';
const TOKEN = '0x2222222222222222222222222222222222222222';
const RECIPIENT = '0x9965507d1a55bcc2695c58ba16fb37d819b0a4dc';

function decodeRlpListItems(buf: Uint8Array): Uint8Array[] {
  let pos = 0;
  const first = buf[pos++]!;
  let listLen: number;
  if (first >= 0xc0 && first <= 0xf7) {
    listLen = first - 0xc0;
  } else if (first > 0xf7) {
    const lenBytes = first - 0xf7;
    listLen = 0;
    for (let i = 0; i < lenBytes; i++) listLen = (listLen << 8) | buf[pos++]!;
  } else {
    throw new Error('Expected RLP list');
  }
  const end = pos + listLen;
  const items: Uint8Array[] = [];
  while (pos < end) {
    const b = buf[pos++]!;
    if (b < 0x80) {
      items.push(new Uint8Array([b]));
    } else if (b <= 0xb7) {
      const n = b - 0x80;
      items.push(buf.subarray(pos, pos + n));
      pos += n;
    } else if (b <= 0xbf) {
      const lb = b - 0xb7;
      let n = 0;
      for (let i = 0; i < lb; i++) n = (n << 8) | buf[pos++]!;
      items.push(buf.subarray(pos, pos + n));
      pos += n;
    } else {
      throw new Error('Unexpected nested list');
    }
  }
  return items;
}

describe('ForgeEscrowRelayer RLP, ABI, SSRF, key zeroization, and JSON-RPC round-trip', () => {
  it('encodes canonical RLP vectors and signs valid recoverable EIP-155 legacy raw transactions', () => {
    assert.equal(Buffer.from(rlpEncode(new Uint8Array(0))).toString('hex'), '80');
    assert.equal(Buffer.from(rlpEncode(new Uint8Array([0x00]))).toString('hex'), '00');
    assert.equal(Buffer.from(rlpEncode(new Uint8Array([0x7f]))).toString('hex'), '7f');
    assert.equal(Buffer.from(rlpEncode(new Uint8Array([0x80]))).toString('hex'), '8180');
    assert.equal(Buffer.from(rlpEncode(Buffer.from('dog', 'utf8'))).toString('hex'), '83646f67');
    assert.equal(
      Buffer.from(rlpEncode([Buffer.from('cat', 'utf8'), Buffer.from('dog', 'utf8')])).toString('hex'),
      'c88363617483646f67',
    );
    const longStr = new Uint8Array(56).fill(0x61);
    const encLong = rlpEncode(longStr);
    assert.equal(encLong[0], 0xb8);
    assert.equal(encLong[1], 56);
    assert.equal(encLong.byteLength, 58);

    const pkBytes = new Uint8Array(Buffer.from(ANVIL_PK0.slice(2), 'hex'));
    const signed = signLegacyEip155Transaction({
      chainId: 31337n,
      nonce: 7n,
      gasPrice: 1_000_000_000n,
      gasLimit: 120_000n,
      to: ESCROW,
      value: 0n,
      data: new Uint8Array([0xde, 0xad, 0xbe, 0xef]),
      privateKeyBytes: pkBytes,
    });
    assert.match(signed.rawTxHex, /^0x[0-9a-f]+$/);
    assert.match(signed.txHash, /^0x[0-9a-f]{64}$/);

    const rawBytes = new Uint8Array(Buffer.from(signed.rawTxHex.slice(2), 'hex'));
    assert.equal(keccak256Hex(rawBytes), signed.txHash);
    const fields = decodeRlpListItems(rawBytes);
    assert.equal(fields.length, 9);
    const vBig = BigInt(`0x${Buffer.from(fields[6]!).toString('hex')}`);
    const rHex = Buffer.from(fields[7]!).toString('hex').padStart(64, '0');
    const sHex = Buffer.from(fields[8]!).toString('hex').padStart(64, '0');
    const yParity = Number(vBig - (31337n * 2n + 35n));
    assert.ok(yParity === 0 || yParity === 1);

    const unsignedRlp = rlpEncode([
      ...fields.slice(0, 6),
      encodeUintMinimal(31337n),
      new Uint8Array(0),
      new Uint8Array(0),
    ]);
    const sigHex = `0x${rHex}${sHex}${(27 + yParity).toString(16)}`;
    const recovered = recoverEvmSignerAddress(keccak256Hex(unsignedRlp), sigHex);
    assert.equal(recovered, ANVIL_ADDR0);
    assert.equal(deriveEvmAddressFromSecp256k1PrivateKey(ANVIL_PK0), ANVIL_ADDR0);
  });

  it('matches ForgeEscrow.sol ABI selectors, struct tuple layout, and claimSlotPayout calldata encoding', () => {
    const jobId = `0x${'11'.repeat(32)}`;
    const slotHash = `0x${'22'.repeat(32)}`;
    const artifactHash = `0x${'33'.repeat(32)}`;

    const getJobData = encodeGetJobCalldata(jobId);
    assert.equal(getJobData.byteLength, 36);
    assert.equal(Buffer.from(getJobData.subarray(0, 4)).toString('hex'), Buffer.from(keccak256('getJob(bytes32)').subarray(0, 4)).toString('hex'));

    const claimedData = encodeClaimedSlotsCalldata(jobId, slotHash);
    assert.equal(claimedData.byteLength, 68);
    assert.equal(Buffer.from(claimedData.subarray(0, 4)).toString('hex'), Buffer.from(keccak256('claimedSlots(bytes32,bytes32)').subarray(0, 4)).toString('hex'));

    const balData = encodeBalanceOfCalldata(RECIPIENT);
    assert.equal(Buffer.from(balData.subarray(0, 4)).toString('hex'), '70a08231');

    const receipt: VerifySlotReceipt = {
      jobId,
      slotHash,
      artifactHash,
      payoutRecipient: RECIPIENT,
      amountUsdc: 250_000n,
      expiry: 1_900_000_000,
    };
    const digest = computeVerifySlotDigest({ chainId: 31337, verifyingContract: ESCROW }, receipt);
    const sig2 = signEvmDigestSecp256k1(digest, VERIFIER2_PK);
    const sig1 = signEvmDigestSecp256k1(digest, VERIFIER1_PK);
    const calldata = encodeClaimSlotPayoutCalldata(receipt, [sig2, sig1]);
    assert.equal(
      Buffer.from(calldata.subarray(0, 4)).toString('hex'),
      Buffer.from(keccak256('claimSlotPayout((bytes32,bytes32,bytes32,address,uint256,uint64),bytes[])').subarray(0, 4)).toString('hex'),
    );
    // 4 (sel) + 7*32 (head) + 32 (len) + 2*32 (offsets) + 2*(32+96) (two 65-byte sigs) = 580 bytes
    assert.equal(calldata.byteLength, 4 + 224 + 32 + 64 + 256);

    // Decode 13-word ForgeEscrow.Job struct cleanly
    const jobWords = Buffer.concat([
      encodeAddress(ANVIL_ADDR0),
      encodeUint256(1_900_003_600n),
      encodeUint256(2n),
      encodeUint256(3n),
      encodeUint256(1n),
      encodeUint256(10_000_000n),
      encodeUint256(0n),
      encodeUint256(250_000n),
      encodeUint256(0n),
      encodeUint256(9_750_000n),
      encodeUint256(500_000n),
      encodeUint256(100_000n),
      encodeBytes32(`0x${'ab'.repeat(32)}`),
    ]);
    const job = decodeGetJobResult(`0x${jobWords.toString('hex')}`);
    assert.equal(job.sponsor, ANVIL_ADDR0);
    assert.equal(job.deadline, 1_900_003_600n);
    assert.equal(job.quorumM, 2);
    assert.equal(job.verifierCount, 3);
    assert.equal(job.exists, true);
    assert.equal(job.totalBudget, 10_000_000n);
    assert.equal(job.paidBudget, 250_000n);
    assert.equal(job.remainingBudget, 9_750_000n);
    assert.equal(job.maxPayoutPerSlot, 500_000n);
    assert.equal(job.minWorkerStake, 100_000n);
    assert.equal(job.jobSpecHash, `0x${'ab'.repeat(32)}`);

    assert.equal(decodeBoolResult(`0x${Buffer.from(encodeUint256(1n)).toString('hex')}`), true);
    assert.equal(decodeBoolResult(`0x${Buffer.from(encodeUint256(0n)).toString('hex')}`), false);
    assert.equal(decodeUint256Result(`0x${Buffer.from(encodeUint256(999_999n)).toString('hex')}`), 999_999n);
  });

  it('blocks private/loopback RPC by default (SSRF), zeroizes private key on destroy(), and completes full mock JSON-RPC round-trip', async () => {
    // 1. Default allowPrivateRpc=false blocks loopback & metadata RPC origins fail-closed
    for (const badRpc of ['http://127.0.0.1:8545', 'http://169.254.169.254', 'http://localhost:8545']) {
      const blocked = new ForgeEscrowRelayer({ rpcUrl: badRpc, escrowAddress: ESCROW });
      await assert.rejects(
        () => blocked.getChainId(),
        (e: unknown) => e instanceof ForgeError && e.code === 'BlockedOrigin',
      );
    }

    // 2. Live mock JSON-RPC server round-trip
    const methodsCalled: string[] = [];
    let pollCount = 0;
    let submittedTxHash = '';
    const rpcServer = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          id: number;
          method: string;
          params: unknown[];
        };
        methodsCalled.push(body.method);
        let result: unknown = null;
        if (body.method === 'eth_chainId') result = '0x7a69';
        else if (body.method === 'eth_getTransactionCount') result = '0x2';
        else if (body.method === 'eth_gasPrice') result = '0x3b9aca00';
        else if (body.method === 'eth_estimateGas') result = '0x186a0';
        else if (body.method === 'eth_sendRawTransaction') {
          const rawHex = body.params[0] as string;
          submittedTxHash = keccak256Hex(new Uint8Array(Buffer.from(rawHex.slice(2), 'hex')));
          result = submittedTxHash;
        } else if (body.method === 'eth_getTransactionReceipt') {
          pollCount++;
          result = pollCount < 2
            ? null
            : { transactionHash: submittedTxHash, blockNumber: '0x10', status: '0x1', gasUsed: '0x15f90' };
        } else if (body.method === 'eth_call') {
          const callObj = body.params[0] as { to: string; data: string };
          if (callObj.to === TOKEN) {
            result = `0x${Buffer.from(encodeUint256(250_000n)).toString('hex')}`;
          } else if (callObj.data.startsWith(`0x${Buffer.from(keccak256('claimedSlots(bytes32,bytes32)').subarray(0, 4)).toString('hex')}`)) {
            result = `0x${Buffer.from(encodeUint256(submittedTxHash ? 1n : 0n)).toString('hex')}`;
          } else {
            const jobWords = Buffer.concat([
              encodeAddress(ANVIL_ADDR0),
              encodeUint256(1_900_000_000n),
              encodeUint256(2n),
              encodeUint256(3n),
              encodeUint256(1n),
              encodeUint256(1_000_000n),
              encodeUint256(0n),
              encodeUint256(0n),
              encodeUint256(0n),
              encodeUint256(1_000_000n),
              encodeUint256(250_000n),
              encodeUint256(0n),
              encodeBytes32(`0x${'aa'.repeat(32)}`),
            ]);
            result = `0x${jobWords.toString('hex')}`;
          }
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: body.id, result }));
      });
    });
    await new Promise<void>((r) => rpcServer.listen(0, '127.0.0.1', r));
    const port = (rpcServer.address() as { port: number }).port;

    const relayer = new ForgeEscrowRelayer({
      rpcUrl: `http://127.0.0.1:${port}`,
      escrowAddress: ESCROW,
      privateKey: new Uint8Array(Buffer.from(ANVIL_PK0.slice(2), 'hex')),
      expectedChainId: 31337,
      allowPrivateRpc: true,
      pollIntervalMs: 10,
      receiptTimeoutMs: 5_000,
    });
    try {
      assert.equal(relayer.relayerAddress, ANVIL_ADDR0);
      assert.equal(await relayer.getChainId(), 31337n);

      const jobId = `0x${'11'.repeat(32)}`;
      const slotHash = `0x${'22'.repeat(32)}`;
      const artifactHash = `0x${'33'.repeat(32)}`;
      const jobInfo = await relayer.getJob(jobId);
      assert.equal(jobInfo.exists, true);
      assert.equal(jobInfo.quorumM, 2);
      assert.equal(await relayer.isReceiptClaimed({ jobId, slotHash }), false);
      assert.equal(await relayer.getErc20Balance(TOKEN, RECIPIENT), 250_000n);

      const receipt: VerifySlotReceipt = {
        jobId, slotHash, artifactHash, payoutRecipient: RECIPIENT, amountUsdc: 250_000n, expiry: 1_900_000_000,
      };
      const digest = computeVerifySlotDigest({ chainId: 31337, verifyingContract: ESCROW }, receipt);
      const sigs = [signEvmDigestSecp256k1(digest, VERIFIER2_PK), signEvmDigestSecp256k1(digest, VERIFIER1_PK)];
      const tx = await relayer.submitPayoutReceipt(receipt, sigs);
      assert.equal(tx.txHash, submittedTxHash);
      assert.equal(tx.blockNumber, 16n);
      assert.equal(tx.status, 'success');
      assert.equal(tx.gasUsed, 90_000n);
      assert.equal(await relayer.isReceiptClaimed(jobId, slotHash), true);
      assert.ok(methodsCalled.includes('eth_sendRawTransaction'));

      // 3. destroy() zeroizes internal private key bytes and locks out further calls
      const internalKey = (relayer as unknown as { privateKeyBytes: Uint8Array }).privateKeyBytes;
      assert.equal(internalKey.some((b) => b !== 0), true);
      relayer.destroy();
      assert.equal(relayer.isDestroyed, true);
      assert.equal(internalKey.every((b) => b === 0), true);
      await assert.rejects(() => relayer.getChainId(), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput');
    } finally {
      relayer.destroy();
      await new Promise<void>((r) => rpcServer.close(() => r()));
    }
  });

  it('rejects bad expectedChainId, self-escrow payoutRecipient, unsorted signers, mismatched txHash, huge gas estimate, bounded timeout, and destroy() abort', async () => {
    // 1. expectedChainId validation throws ForgeError('InvalidInput'), never raw RangeError
    for (const badChainId of [1.5, Number.NaN, Number.POSITIVE_INFINITY, 0, -5]) {
      assert.throws(
        () => new ForgeEscrowRelayer({ rpcUrl: 'http://127.0.0.1:8545', escrowAddress: ESCROW, expectedChainId: badChainId }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
    }

    // 2. encodeClaimSlotPayoutCalldata rejects payoutRecipient === escrowAddress and unsorted/duplicate signers
    const jobId = `0x${'11'.repeat(32)}`;
    const slotHash = `0x${'22'.repeat(32)}`;
    const artifactHash = `0x${'33'.repeat(32)}`;
    const validReceipt: VerifySlotReceipt = {
      jobId, slotHash, artifactHash, payoutRecipient: RECIPIENT, amountUsdc: 250_000n, expiry: 1_900_000_000,
    };
    const digest = computeVerifySlotDigest({ chainId: 31337, verifyingContract: ESCROW }, validReceipt);
    const sig1 = signEvmDigestSecp256k1(digest, VERIFIER1_PK);
    const sig2 = signEvmDigestSecp256k1(digest, VERIFIER2_PK);

    assert.throws(
      () => encodeClaimSlotPayoutCalldata({ ...validReceipt, payoutRecipient: ESCROW }, [sig2], { escrowAddress: ESCROW, chainId: 31337 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
    );
    // [sig1, sig2] is descending (0x7099... > 0x3C44...) -> MUST reject
    assert.throws(
      () => encodeClaimSlotPayoutCalldata(validReceipt, [sig1, sig2], { escrowAddress: ESCROW, chainId: 31337 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );
    // Duplicate signer -> MUST reject
    assert.throws(
      () => encodeClaimSlotPayoutCalldata(validReceipt, [sig2, sig2], { escrowAddress: ESCROW, chainId: 31337 }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
    );

    // 3. Live mock RPC for mismatched txHash, huge gas estimate, bounded deadline, and destroy() abort
    let scenario: 'mismatch_hash' | 'huge_gas' | 'hang_receipt' | 'null_receipt' = 'mismatch_hash';
    const heldRes: http.ServerResponse[] = [];
    const rpcServer = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { id: number; method: string; params: unknown[] };
        let result: unknown = null;
        if (body.method === 'eth_chainId') result = '0x7a69';
        else if (body.method === 'eth_getTransactionCount') result = '0x1';
        else if (body.method === 'eth_gasPrice') result = '0x3b9aca00';
        else if (body.method === 'eth_estimateGas') {
          result = scenario === 'huge_gas' ? '0x5f5e100' : '0x186a0'; // 100,000,000 > MAX_GAS_LIMIT
        } else if (body.method === 'eth_sendRawTransaction') {
          const rawHex = body.params[0] as string;
          const realHash = keccak256Hex(new Uint8Array(Buffer.from(rawHex.slice(2), 'hex')));
          result = scenario === 'mismatch_hash' ? `0x${'ff'.repeat(32)}` : realHash;
        } else if (body.method === 'eth_getTransactionReceipt') {
          if (scenario === 'hang_receipt') {
            heldRes.push(res);
            return;
          }
          result = null;
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: body.id, result }));
      });
    });
    await new Promise<void>((r) => rpcServer.listen(0, '127.0.0.1', r));
    const port = (rpcServer.address() as { port: number }).port;
    const baseOpts = {
      rpcUrl: `http://127.0.0.1:${port}`,
      escrowAddress: ESCROW,
      privateKey: ANVIL_PK0,
      expectedChainId: 31337,
      allowPrivateRpc: true,
    };
    try {
      // privateKey without expectedChainId MUST fail closed at construction with InvalidConfig
      assert.throws(
        () => new ForgeEscrowRelayer({
          rpcUrl: `http://127.0.0.1:${port}`,
          escrowAddress: ESCROW,
          privateKey: ANVIL_PK0,
          allowPrivateRpc: true,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidConfig',
      );
      assert.throws(
        () => new ForgeEscrowRelayer({
          rpcUrl: `http://127.0.0.1:${port}`,
          escrowAddress: ESCROW,
          privateKey: new Uint8Array(Buffer.from(ANVIL_PK0.slice(2), 'hex')),
          allowPrivateRpc: true,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidConfig',
      );

      // Unsorted signers rejected before broadcast when expectedChainId is configured
      const relUnsorted = new ForgeEscrowRelayer(baseOpts);
      try {
        await assert.rejects(
          () => relUnsorted.submitPayoutReceipt(validReceipt, [sig1, sig2]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidSignature',
        );
      } finally {
        relUnsorted.destroy();
      }

      // Mismatched txHash fails closed
      scenario = 'mismatch_hash';
      const relMismatch = new ForgeEscrowRelayer(baseOpts);
      try {
        await assert.rejects(
          () => relMismatch.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
      } finally {
        relMismatch.destroy();
      }

      // Huge eth_estimateGas fails closed instead of clamping to guaranteed-OOG
      scenario = 'huge_gas';
      const relGas = new ForgeEscrowRelayer(baseOpts);
      try {
        await assert.rejects(
          () => relGas.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
      } finally {
        relGas.destroy();
      }

      // Bounded deadline clamps hanging eth_getTransactionReceipt timeout to receiptTimeoutMs (not 15s timeoutMs)
      scenario = 'hang_receipt';
      const relHang = new ForgeEscrowRelayer({ ...baseOpts, timeoutMs: 15_000, receiptTimeoutMs: 100, pollIntervalMs: 5_000 });
      try {
        const t0 = Date.now();
        await assert.rejects(
          () => relHang.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
        );
        assert.ok(Date.now() - t0 < 1_000, 'Hanging receipt poll must clamp to receiptTimeoutMs');
      } finally {
        relHang.destroy();
      }

      // Bounded deadline clamps huge pollIntervalMs sleep to remaining deadline
      scenario = 'null_receipt';
      const relSleep = new ForgeEscrowRelayer({ ...baseOpts, timeoutMs: 5_000, receiptTimeoutMs: 90, pollIntervalMs: 10_000 });
      try {
        const t0 = Date.now();
        await assert.rejects(
          () => relSleep.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
        );
        assert.ok(Date.now() - t0 < 1_000, 'Polling sleep must clamp to remaining deadline');
      } finally {
        relSleep.destroy();
      }

      // destroy() immediately aborts in-flight polling
      scenario = 'hang_receipt';
      const relDestroy = new ForgeEscrowRelayer({ ...baseOpts, timeoutMs: 15_000, receiptTimeoutMs: 15_000, pollIntervalMs: 500 });
      const t0 = Date.now();
      const pendingSubmit = relDestroy.submitPayoutReceipt(validReceipt, [sig2, sig1]);
      setTimeout(() => relDestroy.destroy(), 50);
      await assert.rejects(
        () => pendingSubmit,
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      assert.ok(Date.now() - t0 < 1_000, 'destroy() must immediately abort in-flight submission');
    } finally {
      for (const r of heldRes) r.destroy();
      await new Promise<void>((r) => rpcServer.close(() => r()));
    }
  });

  it('enforces gasPrice/totalFee caps before signing, verifies receipt.transactionHash, and recovers from transient poll RPC errors', async () => {
    assert.equal(DEFAULT_MAX_GAS_PRICE_WEI, 100_000_000_000n);
    assert.equal(MAX_ALLOWED_GAS_PRICE_WEI, 10_000_000_000_000n);

    // 1. Strict validation of maxGasPriceWei and maxTotalFeeWei at construction
    for (const badGasPrice of [0n, -1n, MAX_ALLOWED_GAS_PRICE_WEI + 1n, 100 as unknown as bigint]) {
      assert.throws(
        () => new ForgeEscrowRelayer({ rpcUrl: 'http://127.0.0.1:8545', escrowAddress: ESCROW, maxGasPriceWei: badGasPrice }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
    }
    for (const badTotalFee of [0n, -5n, 500 as unknown as bigint]) {
      assert.throws(
        () => new ForgeEscrowRelayer({ rpcUrl: 'http://127.0.0.1:8545', escrowAddress: ESCROW, maxTotalFeeWei: badTotalFee }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
    }

    const jobId = `0x${'44'.repeat(32)}`;
    const slotHash = `0x${'55'.repeat(32)}`;
    const artifactHash = `0x${'66'.repeat(32)}`;
    const validReceipt: VerifySlotReceipt = {
      jobId, slotHash, artifactHash, payoutRecipient: RECIPIENT, amountUsdc: 250_000n, expiry: 1_900_000_000,
    };
    const digest = computeVerifySlotDigest({ chainId: 31337, verifyingContract: ESCROW }, validReceipt);
    const sig1 = signEvmDigestSecp256k1(digest, VERIFIER1_PK);
    const sig2 = signEvmDigestSecp256k1(digest, VERIFIER2_PK);

    let chainIdHex = '0x7a69';
    let gasPriceHex = '0x3b9aca00'; // 1 gwei
    let estimateGasHex = '0x186a0'; // 100,000 -> buffered 130,000
    let receiptMode: 'match' | 'wrong_hash' | 'missing_hash' | 'transient_recover' | 'always_503' = 'match';
    let sendRawTxCount = 0;
    let pollAttempt = 0;
    let lastSubmittedHash = '';
    const heldRes: http.ServerResponse[] = [];

    const rpcServer = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { id: number; method: string; params: unknown[] };
        if (body.method === 'eth_getTransactionReceipt') {
          pollAttempt++;
          if (receiptMode === 'always_503') {
            res.writeHead(503, { 'content-type': 'text/plain' });
            res.end('temporarily unavailable');
            return;
          }
          if (receiptMode === 'transient_recover') {
            if (pollAttempt === 1) {
              res.writeHead(503, { 'content-type': 'text/plain' });
              res.end('upstream 503');
              return;
            }
            if (pollAttempt === 2) {
              res.writeHead(200, { 'content-type': 'application/json' });
              res.end(JSON.stringify({ jsonrpc: '2.0', id: body.id, error: { code: -32000, message: 'node syncing' } }));
              return;
            }
            if (pollAttempt === 3) {
              heldRes.push(res); // triggers per-request timeoutMs while remaining < deadline
              return;
            }
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({
              jsonrpc: '2.0',
              id: body.id,
              result: {
                transactionHash: lastSubmittedHash.toUpperCase().replace(/^0X/, '0x'),
                blockNumber: '0x2a',
                status: '0x1',
                gasUsed: '0x15f90',
              },
            }));
            return;
          }
          const recResult = receiptMode === 'wrong_hash'
            ? { transactionHash: `0x${'ab'.repeat(32)}`, blockNumber: '0x10', status: '0x1', gasUsed: '0x15f90' }
            : receiptMode === 'missing_hash'
              ? { blockNumber: '0x10', status: '0x1', gasUsed: '0x15f90' }
              : { transactionHash: lastSubmittedHash, blockNumber: '0x10', status: '0x1', gasUsed: '0x15f90' };
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ jsonrpc: '2.0', id: body.id, result: recResult }));
          return;
        }
        let result: unknown = null;
        if (body.method === 'eth_chainId') result = chainIdHex;
        else if (body.method === 'eth_getTransactionCount') result = '0x3';
        else if (body.method === 'eth_gasPrice') result = gasPriceHex;
        else if (body.method === 'eth_estimateGas') result = estimateGasHex;
        else if (body.method === 'eth_sendRawTransaction') {
          sendRawTxCount++;
          const rawHex = body.params[0] as string;
          lastSubmittedHash = keccak256Hex(new Uint8Array(Buffer.from(rawHex.slice(2), 'hex')));
          result = lastSubmittedHash;
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: body.id, result }));
      });
    });
    await new Promise<void>((r) => rpcServer.listen(0, '127.0.0.1', r));
    const port = (rpcServer.address() as { port: number }).port;
    const baseOpts = {
      rpcUrl: `http://127.0.0.1:${port}`,
      escrowAddress: ESCROW,
      privateKey: ANVIL_PK0,
      expectedChainId: 31337,
      allowPrivateRpc: true,
      pollIntervalMs: 15,
      receiptTimeoutMs: 2_000,
    };

    try {
      // 2. Reject RPC eth_gasPrice exceeding default maxGasPriceWei (100 gwei) BEFORE signing/broadcasting
      gasPriceHex = `0x${(DEFAULT_MAX_GAS_PRICE_WEI + 1n).toString(16)}`;
      const relDefaultCap = new ForgeEscrowRelayer(baseOpts);
      try {
        await assert.rejects(
          () => relDefaultCap.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('gasPrice exceeds maxGasPriceWei cap'),
        );
        assert.equal(sendRawTxCount, 0);

        // Explicit options.gasPrice exceeding maxGasPriceWei also rejected BEFORE signing
        gasPriceHex = '0x3b9aca00';
        await assert.rejects(
          () => relDefaultCap.submitPayoutReceipt(validReceipt, [sig2, sig1], { gasPrice: DEFAULT_MAX_GAS_PRICE_WEI + 1n }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('gasPrice exceeds maxGasPriceWei cap'),
        );
        assert.equal(sendRawTxCount, 0);

        // Per-call maxGasPriceWei override cannot loosen configured cap, but CAN tighten it
        await assert.rejects(
          () => relDefaultCap.submitPayoutReceipt(validReceipt, [sig2, sig1], { maxGasPriceWei: DEFAULT_MAX_GAS_PRICE_WEI + 1n }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
        await assert.rejects(
          () => relDefaultCap.submitPayoutReceipt(validReceipt, [sig2, sig1], { maxGasPriceWei: 500_000_000n }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('gasPrice exceeds maxGasPriceWei cap'),
        );
        assert.equal(sendRawTxCount, 0);
      } finally {
        relDefaultCap.destroy();
      }

      // 3. Reject gasLimit * gasPrice > maxTotalFeeWei BEFORE signing/broadcasting
      gasPriceHex = `0x${(5_000_000_000n).toString(16)}`; // 5 gwei (< 100 gwei cap)
      estimateGasHex = '0x186a0'; // 100,000 -> buffered 130,000 -> total fee = 650,000,000,000,000 wei
      const relFeeCap = new ForgeEscrowRelayer({ ...baseOpts, maxTotalFeeWei: 100_000_000_000_000n });
      try {
        await assert.rejects(
          () => relFeeCap.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('maxTotalFeeWei'),
        );
        assert.equal(sendRawTxCount, 0);

        // Explicit gasLimit * gasPrice exceeding maxTotalFeeWei rejected BEFORE signing
        await assert.rejects(
          () => relFeeCap.submitPayoutReceipt(validReceipt, [sig2, sig1], { gasLimit: 100_000n, gasPrice: 2_000_000_000n }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('maxTotalFeeWei'),
        );
        // Per-call maxTotalFeeWei cannot loosen configured maxTotalFeeWei
        await assert.rejects(
          () => relFeeCap.submitPayoutReceipt(validReceipt, [sig2, sig1], { maxTotalFeeWei: 1_000_000_000_000_000n }),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
        assert.equal(sendRawTxCount, 0);
      } finally {
        relFeeCap.destroy();
      }

      // 4. Reject mismatched RPC eth_chainId BEFORE signing/broadcasting
      chainIdHex = '0x1';
      gasPriceHex = '0x3b9aca00';
      const relWrongChain = new ForgeEscrowRelayer(baseOpts);
      try {
        await assert.rejects(
          () => relWrongChain.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
        );
        assert.equal(sendRawTxCount, 0);
      } finally {
        relWrongChain.destroy();
      }
      chainIdHex = '0x7a69';

      // 5. Reject receipt with mismatched or missing transactionHash (fail closed immediately)
      const relReceipt = new ForgeEscrowRelayer({ ...baseOpts, timeoutMs: 80 });
      try {
        receiptMode = 'wrong_hash';
        await assert.rejects(
          () => relReceipt.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('transactionHash'),
        );
        receiptMode = 'missing_hash';
        await assert.rejects(
          () => relReceipt.submitPayoutReceipt(validReceipt, [sig2, sig1]),
          (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput' && e.message.includes('transactionHash'),
        );

        // 6. Recover cleanly across transient HTTP 503 + JSON-RPC error + per-call timeout before deadline
        receiptMode = 'transient_recover';
        pollAttempt = 0;
        const tx = await relReceipt.submitPayoutReceipt(validReceipt, [sig2, sig1]);
        assert.equal(tx.txHash, lastSubmittedHash.toLowerCase());
        assert.equal(tx.blockNumber, 42n);
        assert.equal(tx.status, 'success');
        assert.equal(tx.gasUsed, 90_000n);
        assert.equal(pollAttempt, 4);

        // 7. Caller AbortSignal still aborts cleanly during transient poll retries
        receiptMode = 'always_503';
        const callerAc = new AbortController();
        setTimeout(() => callerAc.abort(), 50);
        const t0 = Date.now();
        await assert.rejects(
          () => relReceipt.submitPayoutReceipt(validReceipt, [sig2, sig1], { signal: callerAc.signal }),
          (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
        );
        assert.ok(Date.now() - t0 < 1_000, 'Caller signal abort must stop transient poll retries promptly');
      } finally {
        relReceipt.destroy();
      }
    } finally {
      for (const r of heldRes) r.destroy();
      await new Promise<void>((r) => rpcServer.close(() => r()));
    }
  });
});
