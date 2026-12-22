import { ZeroLogLogger, zeroize, type LookupFn } from '@tensorfold/core';
import type { VerifySlotReceipt } from './eip712-encoding.js';
import {
  DEFAULT_MAX_GAS_PRICE_WEI,
  HEX_TXHASH_RE,
  MAX_ALLOWED_GAS_PRICE_WEI,
  MAX_GAS_LIMIT,
  callJsonRpc,
  isNonRetryablePollError,
  parseExpectedChainId,
  parseHexQuantity,
  parsePrivateKeyBytes,
  parseRpcUrl,
  parseValidatedReceipt,
  resolveSubmitFeeCaps,
  sleepAbortable,
  validateGasLimit,
  validateMaxGasPriceWei,
  validateMaxTotalFeeWei,
  validateNonNegativeUint256,
} from './escrow-relayer-rpc.js';
import {
  decodeBoolResult, decodeGetJobResult, decodeUint256Result, encodeBalanceOfCalldata,
  encodeClaimSlotPayoutCalldata, encodeClaimedSlotsCalldata, encodeGetJobCalldata,
  signLegacyEip155Transaction, type ForgeEscrowJobInfo,
} from './escrow-rlp.js';
import { ForgeError, isNonZeroEvmAddress } from './types.js';

export { DEFAULT_MAX_GAS_PRICE_WEI, MAX_ALLOWED_GAS_PRICE_WEI };
export {
  decodeBoolResult, decodeGetJobResult, decodeUint256Result, encodeBalanceOfCalldata,
  encodeClaimSlotPayoutCalldata, encodeClaimedSlotsCalldata, encodeGetJobCalldata,
  encodeUintMinimal, rlpEncode, signLegacyEip155Transaction,
  type EncodeClaimSlotPayoutOptions, type ForgeEscrowJobInfo, type RlpInput,
  type SignLegacyTxParams, type SignedRawTransaction,
} from './escrow-rlp.js';

export interface ForgeEscrowRelayerOptions {
  readonly rpcUrl: string;
  readonly escrowAddress: string;
  readonly privateKey?: Uint8Array | string;
  readonly expectedChainId?: number | bigint;
  readonly maxGasPriceWei?: bigint;
  readonly maxTotalFeeWei?: bigint;
  readonly allowPrivateRpc?: boolean;
  readonly lookup?: LookupFn;
  readonly timeoutMs?: number;
  readonly pollIntervalMs?: number;
  readonly receiptTimeoutMs?: number;
  readonly maxResponseBytes?: number;
  readonly logger?: ZeroLogLogger;
}

export interface SubmitPayoutReceiptOptions {
  readonly gasLimit?: bigint;
  readonly gasPrice?: bigint;
  readonly nonce?: bigint;
  readonly maxGasPriceWei?: bigint;
  readonly maxTotalFeeWei?: bigint;
  readonly signal?: AbortSignal;
}

export interface ForgeEscrowTxReceipt {
  readonly txHash: string;
  readonly blockNumber: bigint;
  readonly status: 'success' | 'reverted';
  readonly gasUsed: bigint;
}

const DEFAULT_TIMEOUT_MS = 15_000;
const DEFAULT_POLL_INTERVAL_MS = 250;
const DEFAULT_RECEIPT_TIMEOUT_MS = 60_000;
const DEFAULT_MAX_RESPONSE_BYTES = 1024 * 1024;

export class ForgeEscrowRelayer {
  readonly escrowAddress: string;
  readonly relayerAddress?: string;
  private readonly rpcUrl: URL;
  private readonly privateKeyBytes?: Uint8Array;
  private readonly expectedChainId?: bigint;
  private readonly maxGasPriceWei: bigint;
  private readonly maxTotalFeeWei?: bigint;
  private readonly allowPrivateRpc: boolean;
  private readonly lookup?: LookupFn;
  private readonly timeoutMs: number;
  private readonly pollIntervalMs: number;
  private readonly receiptTimeoutMs: number;
  private readonly maxResponseBytes: number;
  private readonly logger: ZeroLogLogger;
  private readonly destroyController = new AbortController();
  private rpcSeq = 0;
  private destroyed = false;

  constructor(options: ForgeEscrowRelayerOptions) {
    if (!options || typeof options !== 'object') throw new ForgeError('InvalidInput', 'Missing ForgeEscrowRelayer options');
    if (!isNonZeroEvmAddress(options.escrowAddress)) throw new ForgeError('InvalidInput', 'escrowAddress must be a non-zero EVM address');
    this.rpcUrl = parseRpcUrl(options.rpcUrl);
    this.escrowAddress = options.escrowAddress.toLowerCase();
    this.allowPrivateRpc = options.allowPrivateRpc ?? false;
    this.lookup = options.lookup;
    const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    const pollMs = options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;
    const receiptTimeoutMs = options.receiptTimeoutMs ?? DEFAULT_RECEIPT_TIMEOUT_MS;
    const maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new ForgeError('InvalidInput', 'timeoutMs must be finite > 0');
    if (!Number.isSafeInteger(pollMs) || pollMs < 10) throw new ForgeError('InvalidInput', 'pollIntervalMs must be >= 10');
    if (!Number.isFinite(receiptTimeoutMs) || receiptTimeoutMs <= 0) throw new ForgeError('InvalidInput', 'receiptTimeoutMs must be finite > 0');
    if (!Number.isSafeInteger(maxResponseBytes) || maxResponseBytes < 1024) throw new ForgeError('InvalidInput', 'maxResponseBytes must be >= 1024');
    this.timeoutMs = timeoutMs;
    this.pollIntervalMs = pollMs;
    this.receiptTimeoutMs = receiptTimeoutMs;
    this.maxResponseBytes = maxResponseBytes;
    this.maxGasPriceWei = options.maxGasPriceWei !== undefined
      ? validateMaxGasPriceWei(options.maxGasPriceWei, 'maxGasPriceWei')
      : DEFAULT_MAX_GAS_PRICE_WEI;
    if (options.maxTotalFeeWei !== undefined) {
      this.maxTotalFeeWei = validateMaxTotalFeeWei(options.maxTotalFeeWei, 'maxTotalFeeWei');
    }
    if (options.expectedChainId !== undefined) {
      this.expectedChainId = parseExpectedChainId(options.expectedChainId);
    }
    if (options.privateKey !== undefined) {
      if (this.expectedChainId === undefined) {
        throw new ForgeError('InvalidConfig', 'expectedChainId is required when privateKey is configured');
      }
      const parsed = parsePrivateKeyBytes(options.privateKey);
      this.privateKeyBytes = parsed.bytes;
      this.relayerAddress = parsed.address;
    }
    this.logger = options.logger ?? new ZeroLogLogger({ service: 'forge-escrow-relayer', minLevel: 'error', onForbiddenKey: 'throw', sink: () => {} });
  }

  get isDestroyed(): boolean { return this.destroyed; }

  destroy(): void {
    if (!this.destroyed) {
      this.destroyed = true;
      this.destroyController.abort();
    }
    if (this.privateKeyBytes) zeroize(this.privateKeyBytes);
  }

  private assertActive(): void {
    if (this.destroyed) throw new ForgeError('InvalidInput', 'ForgeEscrowRelayer has been destroyed');
  }

  private linkSignal(external?: AbortSignal): { readonly signal: AbortSignal; readonly dispose: () => void } {
    const ac = new AbortController();
    const onAbort = (): void => ac.abort();
    if (this.destroyController.signal.aborted || external?.aborted) {
      ac.abort();
      return { signal: ac.signal, dispose: () => {} };
    }
    this.destroyController.signal.addEventListener('abort', onAbort, { once: true });
    external?.addEventListener('abort', onAbort, { once: true });
    return {
      signal: ac.signal,
      dispose: () => {
        this.destroyController.signal.removeEventListener('abort', onAbort);
        external?.removeEventListener('abort', onAbort);
      },
    };
  }

  async getChainId(signal?: AbortSignal): Promise<bigint> {
    this.assertActive();
    return parseHexQuantity(await this.rpcCall('eth_chainId', [], signal), 'eth_chainId');
  }

  async getJob(jobIdHex: string, signal?: AbortSignal): Promise<ForgeEscrowJobInfo> {
    this.assertActive();
    return decodeGetJobResult(await this.ethCall(this.escrowAddress, encodeGetJobCalldata(jobIdHex), signal));
  }

  async isSlotClaimed(jobIdHex: string, slotHashHex: string, signal?: AbortSignal): Promise<boolean> {
    this.assertActive();
    return decodeBoolResult(await this.ethCall(this.escrowAddress, encodeClaimedSlotsCalldata(jobIdHex, slotHashHex), signal));
  }

  async isReceiptClaimed(
    receiptOrJobId: Pick<VerifySlotReceipt, 'jobId' | 'slotHash'> | string,
    slotHashHex?: string,
    signal?: AbortSignal,
  ): Promise<boolean> {
    if (typeof receiptOrJobId === 'string') {
      if (typeof slotHashHex !== 'string') {
        throw new ForgeError('InvalidInput', 'isReceiptClaimed requires { jobId, slotHash } or (jobIdHex, slotHashHex)');
      }
      return this.isSlotClaimed(receiptOrJobId, slotHashHex, signal);
    }
    if (!receiptOrJobId || typeof receiptOrJobId !== 'object') throw new ForgeError('InvalidInput', 'Invalid receipt reference');
    return this.isSlotClaimed(receiptOrJobId.jobId, receiptOrJobId.slotHash, signal);
  }

  async getErc20Balance(tokenAddress: string, accountAddress: string, signal?: AbortSignal): Promise<bigint> {
    this.assertActive();
    if (!isNonZeroEvmAddress(tokenAddress)) throw new ForgeError('InvalidInput', 'Invalid ERC-20 token address');
    return decodeUint256Result(await this.ethCall(tokenAddress.toLowerCase(), encodeBalanceOfCalldata(accountAddress), signal));
  }

  async submitPayoutReceipt(
    receipt: VerifySlotReceipt,
    evmSignatures: readonly string[],
    options: SubmitPayoutReceiptOptions = {},
  ): Promise<ForgeEscrowTxReceipt> {
    this.assertActive();
    if (!this.privateKeyBytes || !this.relayerAddress || this.expectedChainId === undefined) {
      throw new ForgeError('InvalidConfig', 'ForgeEscrowRelayer requires privateKey and expectedChainId to submit transactions');
    }
    const caps = resolveSubmitFeeCaps(
      { maxGasPriceWei: this.maxGasPriceWei, ...(this.maxTotalFeeWei !== undefined ? { maxTotalFeeWei: this.maxTotalFeeWei } : {}) },
      options,
    );
    const explicitNonce = options.nonce !== undefined ? validateNonNegativeUint256(options.nonce, 'nonce') : undefined;
    const explicitGasPrice = options.gasPrice !== undefined ? validateNonNegativeUint256(options.gasPrice, 'gasPrice') : undefined;
    if (explicitGasPrice !== undefined && explicitGasPrice > caps.maxGasPriceWei) {
      throw new ForgeError('InvalidInput', 'gasPrice exceeds maxGasPriceWei cap');
    }
    const explicitGasLimit = options.gasLimit !== undefined ? validateGasLimit(options.gasLimit) : undefined;
    if (explicitGasPrice !== undefined && explicitGasLimit !== undefined && caps.maxTotalFeeWei !== undefined) {
      if (explicitGasLimit * explicitGasPrice > caps.maxTotalFeeWei) {
        throw new ForgeError('InvalidInput', 'Transaction total fee exceeds maxTotalFeeWei cap');
      }
    }
    const calldata = encodeClaimSlotPayoutCalldata(receipt, evmSignatures, {
      escrowAddress: this.escrowAddress,
      chainId: this.expectedChainId,
    });
    const chainId = await this.getChainId(options.signal);
    if (chainId !== this.expectedChainId) {
      throw new ForgeError('InvalidInput', `RPC chainId ${chainId} does not match expectedChainId ${this.expectedChainId}`);
    }
    const calldataHex = `0x${Buffer.from(calldata).toString('hex')}`;
    const nonce = explicitNonce ?? parseHexQuantity(
      await this.rpcCall('eth_getTransactionCount', [this.relayerAddress, 'pending'], options.signal), 'nonce',
    );
    const gasPrice = explicitGasPrice ?? parseHexQuantity(await this.rpcCall('eth_gasPrice', [], options.signal), 'gasPrice');
    if (gasPrice > caps.maxGasPriceWei) {
      throw new ForgeError('InvalidInput', 'gasPrice exceeds maxGasPriceWei cap');
    }
    let gasLimit = explicitGasLimit;
    if (gasLimit === undefined) {
      const est = parseHexQuantity(
        await this.rpcCall('eth_estimateGas', [{ from: this.relayerAddress, to: this.escrowAddress, data: calldataHex }], options.signal),
        'gasEstimate',
      );
      if (est > MAX_GAS_LIMIT) {
        throw new ForgeError('InvalidInput', `Estimated gas ${est} exceeds MAX_GAS_LIMIT (${MAX_GAS_LIMIT})`);
      }
      gasLimit = (est * 120n) / 100n + 10_000n;
      if (gasLimit > MAX_GAS_LIMIT) {
        throw new ForgeError('InvalidInput', `Buffered gas limit ${gasLimit} exceeds MAX_GAS_LIMIT (${MAX_GAS_LIMIT})`);
      }
    }
    if (caps.maxTotalFeeWei !== undefined && gasLimit * gasPrice > caps.maxTotalFeeWei) {
      throw new ForgeError('InvalidInput', 'Transaction total fee exceeds maxTotalFeeWei cap');
    }
    this.assertActive();
    const signed = signLegacyEip155Transaction({
      chainId, nonce, gasPrice, gasLimit, to: this.escrowAddress, value: 0n, data: calldata,
      privateKeyBytes: this.privateKeyBytes,
    });
    const broadcastHash = await this.rpcCall('eth_sendRawTransaction', [signed.rawTxHex], options.signal);
    if (typeof broadcastHash !== 'string' || !HEX_TXHASH_RE.test(broadcastHash)) {
      throw new ForgeError('InvalidInput', 'RPC returned malformed transaction hash');
    }
    const txHash = broadcastHash.toLowerCase();
    if (txHash !== signed.txHash.toLowerCase()) {
      throw new ForgeError('InvalidInput', 'RPC returned mismatched transaction hash');
    }
    const deadline = Date.now() + this.receiptTimeoutMs;
    while (true) {
      this.assertActive();
      const remaining = deadline - Date.now();
      if (remaining <= 0) break;
      const pollTimeoutMs = Math.min(this.timeoutMs, Math.max(1, remaining));
      let rawReceipt: unknown = null;
      try {
        rawReceipt = await this.rpcCall('eth_getTransactionReceipt', [txHash], options.signal, pollTimeoutMs);
      } catch (err) {
        this.assertActive();
        if (options.signal?.aborted || isNonRetryablePollError(err)) throw err;
        if (Date.now() >= deadline) break;
        rawReceipt = null;
      }
      this.assertActive();
      if (rawReceipt !== null) {
        const parsed = parseValidatedReceipt(rawReceipt, signed.txHash);
        this.logger.info('escrow_payout_mined', { txHash: parsed.txHash, blockNumber: parsed.blockNumber.toString(), status: parsed.status });
        return parsed;
      }
      const sleepRemaining = deadline - Date.now();
      if (sleepRemaining <= 0) break;
      const sleepMs = Math.min(this.pollIntervalMs, Math.max(1, sleepRemaining));
      const linked = this.linkSignal(options.signal);
      try {
        await sleepAbortable(sleepMs, linked.signal);
      } catch (err) {
        this.assertActive();
        throw err;
      } finally {
        linked.dispose();
      }
    }
    this.assertActive();
    throw new ForgeError('Timeout', `Timed out waiting for transaction receipt ${txHash}`);
  }

  private async ethCall(to: string, data: Uint8Array, signal?: AbortSignal): Promise<string> {
    const res = await this.rpcCall('eth_call', [{ to, data: `0x${Buffer.from(data).toString('hex')}` }, 'latest'], signal);
    if (typeof res !== 'string' || !res.startsWith('0x')) throw new ForgeError('InvalidInput', 'eth_call returned non-hex result');
    return res;
  }

  private async rpcCall(
    method: string,
    rpcParams: readonly unknown[],
    signal?: AbortSignal,
    timeoutOverrideMs?: number,
  ): Promise<unknown> {
    this.assertActive();
    const linked = this.linkSignal(signal);
    try {
      return await callJsonRpc({
        rpcUrl: this.rpcUrl,
        allowPrivateRpc: this.allowPrivateRpc,
        lookup: this.lookup,
        timeoutMs: timeoutOverrideMs ?? this.timeoutMs,
        maxResponseBytes: this.maxResponseBytes,
        id: ++this.rpcSeq,
        method,
        rpcParams,
        signal: linked.signal,
      });
    } catch (err) {
      this.assertActive();
      throw err;
    } finally {
      linked.dispose();
    }
  }
}
