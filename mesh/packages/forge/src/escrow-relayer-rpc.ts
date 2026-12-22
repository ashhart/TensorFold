import * as http from 'node:http';
import * as https from 'node:https';
import { isIP } from 'node:net';
import {
  BlockedAddressError,
  assertPublicAddress,
  createPinnedLookup,
  normalizeHost,
  safeHeaders,
  sanitizeErrorMessage,
  stripHostBrackets,
  zeroize,
  type LookupFn,
  type ResolvedAddress,
} from '@tensorfold/core';
import { MAX_U256 } from './eip712-encoding.js';
import { deriveEvmAddressFromSecp256k1PrivateKey } from './secp256k1.js';
import { ForgeError, parseJsonStrict } from './types.js';

export const BLOCKED_RPC_MSG = 'RPC origin address blocked by egress policy';
export const DEFAULT_MAX_GAS_PRICE_WEI = 100_000_000_000n;
export const MAX_ALLOWED_GAS_PRICE_WEI = 10_000_000_000_000n;
export const MAX_GAS_LIMIT = 5_000_000n;
export const HEX_TXHASH_RE = /^0x[0-9a-fA-F]{64}$/;

const HEX_QTY_RE = /^0x[0-9a-fA-F]+$/;
const PRIVKEY_HEX_RE = /^(?:0x)?([0-9a-fA-F]{64})$/;

export function parseHexQuantity(val: unknown, field: string): bigint {
  if (typeof val !== 'string' || !HEX_QTY_RE.test(val)) {
    throw new ForgeError('InvalidInput', `Malformed hex quantity for ${field}`);
  }
  return BigInt(val);
}

export function parseExpectedChainId(value: number | bigint): bigint {
  let cid: bigint;
  if (typeof value === 'bigint') {
    cid = value;
  } else if (typeof value === 'number' && Number.isSafeInteger(value)) {
    cid = BigInt(value);
  } else {
    throw new ForgeError('InvalidInput', 'expectedChainId must be a positive safe integer or bigint');
  }
  if (cid < 1n || cid > MAX_U256) throw new ForgeError('InvalidInput', 'expectedChainId must be >= 1');
  return cid;
}

export function validateMaxGasPriceWei(value: unknown, field: string): bigint {
  if (typeof value !== 'bigint' || value <= 0n || value > MAX_ALLOWED_GAS_PRICE_WEI) {
    throw new ForgeError('InvalidInput', `${field} must be a bigint in 1..${MAX_ALLOWED_GAS_PRICE_WEI}`);
  }
  return value;
}

export function validateMaxTotalFeeWei(value: unknown, field: string): bigint {
  if (typeof value !== 'bigint' || value <= 0n || value > MAX_U256) {
    throw new ForgeError('InvalidInput', `${field} must be a positive uint256 bigint`);
  }
  return value;
}

export function validateNonNegativeUint256(value: unknown, field: string): bigint {
  if (typeof value !== 'bigint' || value < 0n || value > MAX_U256) {
    throw new ForgeError('InvalidInput', `${field} must be a non-negative uint256 bigint`);
  }
  return value;
}

export function validateGasLimit(value: unknown): bigint {
  if (typeof value !== 'bigint' || value < 21_000n || value > MAX_GAS_LIMIT) {
    throw new ForgeError('InvalidInput', `gasLimit must be a bigint in 21000..${MAX_GAS_LIMIT}`);
  }
  return value;
}

export function parsePrivateKeyBytes(key: Uint8Array | string): { readonly bytes: Uint8Array; readonly address: string } {
  let bytes: Uint8Array;
  if (key instanceof Uint8Array) {
    if (key.byteLength !== 32) throw new ForgeError('InvalidInput', 'privateKey Uint8Array must be 32 bytes');
    bytes = key.slice();
  } else if (typeof key === 'string') {
    const m = PRIVKEY_HEX_RE.exec(key);
    if (!m) throw new ForgeError('InvalidInput', 'privateKey must be 32-byte hex');
    bytes = new Uint8Array(Buffer.from(m[1]!, 'hex'));
  } else {
    throw new ForgeError('InvalidInput', 'privateKey must be Uint8Array or hex string');
  }
  const tmpBuf = Buffer.from(bytes);
  try {
    return { bytes, address: deriveEvmAddressFromSecp256k1PrivateKey(`0x${tmpBuf.toString('hex')}`) };
  } catch (err) {
    zeroize(bytes);
    throw err;
  } finally {
    zeroize(tmpBuf);
  }
}

export function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new ForgeError('Timeout', 'Escrow receipt polling aborted'));
  return new Promise<void>((resolve, reject) => {
    const onAbort = (): void => { clearTimeout(t); reject(new ForgeError('Timeout', 'Escrow receipt polling aborted')); };
    const t = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve(); }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export function resolveSubmitFeeCaps(
  configured: { readonly maxGasPriceWei: bigint; readonly maxTotalFeeWei?: bigint },
  overrides: { readonly maxGasPriceWei?: bigint; readonly maxTotalFeeWei?: bigint },
): { readonly maxGasPriceWei: bigint; readonly maxTotalFeeWei?: bigint } {
  let maxGasPriceWei = configured.maxGasPriceWei;
  if (overrides.maxGasPriceWei !== undefined) {
    const callCap = validateMaxGasPriceWei(overrides.maxGasPriceWei, 'maxGasPriceWei');
    if (callCap > configured.maxGasPriceWei) {
      throw new ForgeError('InvalidInput', 'Per-call maxGasPriceWei cannot exceed configured maxGasPriceWei cap');
    }
    maxGasPriceWei = callCap;
  }
  let maxTotalFeeWei = configured.maxTotalFeeWei;
  if (overrides.maxTotalFeeWei !== undefined) {
    const callFeeCap = validateMaxTotalFeeWei(overrides.maxTotalFeeWei, 'maxTotalFeeWei');
    if (configured.maxTotalFeeWei !== undefined && callFeeCap > configured.maxTotalFeeWei) {
      throw new ForgeError('InvalidInput', 'Per-call maxTotalFeeWei cannot exceed configured maxTotalFeeWei cap');
    }
    maxTotalFeeWei = callFeeCap;
  }
  return { maxGasPriceWei, ...(maxTotalFeeWei !== undefined ? { maxTotalFeeWei } : {}) };
}

export function isNonRetryablePollError(err: unknown): boolean {
  return err instanceof ForgeError && (
    err.code === 'BlockedOrigin' ||
    err.code === 'InvalidOriginUrl' ||
    err.code === 'PrototypePollution' ||
    err.code === 'ResponseTooLarge'
  );
}

export function parseValidatedReceipt(
  rawReceipt: unknown,
  expectedTxHash: string,
): { readonly txHash: string; readonly blockNumber: bigint; readonly status: 'success' | 'reverted'; readonly gasUsed: bigint } {
  if (!rawReceipt || typeof rawReceipt !== 'object' || Array.isArray(rawReceipt)) {
    throw new ForgeError('InvalidInput', 'RPC returned malformed transaction receipt');
  }
  const rec = rawReceipt as Record<string, unknown>;
  if (typeof rec.transactionHash !== 'string' || !HEX_TXHASH_RE.test(rec.transactionHash)) {
    throw new ForgeError('InvalidInput', 'RPC receipt missing or malformed transactionHash');
  }
  const expectedLower = expectedTxHash.toLowerCase();
  if (rec.transactionHash.toLowerCase() !== expectedLower) {
    throw new ForgeError('InvalidInput', 'RPC receipt transactionHash does not match signed transaction hash');
  }
  const blockNumber = parseHexQuantity(rec.blockNumber, 'blockNumber');
  const gasUsed = parseHexQuantity(rec.gasUsed, 'gasUsed');
  const status = parseHexQuantity(rec.status, 'status') === 1n ? 'success' : 'reverted';
  return { txHash: expectedLower, blockNumber, status, gasUsed };
}

export function parseRpcUrl(raw: string): URL {
  let parsed: URL;
  try { parsed = new URL(raw); } catch { throw new ForgeError('InvalidOriginUrl', 'Malformed rpcUrl'); }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.username || parsed.password) {
    throw new ForgeError('InvalidOriginUrl', 'rpcUrl must be http(s) without credentials');
  }
  if (parsed.port) {
    const p = Number(parsed.port);
    if (!Number.isInteger(p) || p < 1 || p > 65_535) throw new ForgeError('InvalidOriginUrl', 'Invalid rpcUrl port');
  }
  return parsed;
}

function sendJsonRpcHttp(params: {
  rpcUrl: URL;
  bodyBytes: Uint8Array;
  resolved: readonly ResolvedAddress[];
  maxResponseBytes: number;
  signal: AbortSignal;
  isTimedOut: () => boolean;
}): Promise<Uint8Array> {
  const { rpcUrl, bodyBytes, resolved, maxResponseBytes, signal, isTimedOut } = params;
  if (signal.aborted) return Promise.reject(new ForgeError('Timeout', 'RPC request timed out or aborted'));
  const transport = rpcUrl.protocol === 'https:' ? https : http;
  const pinnedLookup = resolved.length > 0 ? createPinnedLookup(rpcUrl.hostname, resolved) : undefined;
  return new Promise<Uint8Array>((resolve, reject) => {
    let settled = false;
    const chunks: Uint8Array[] = [];
    const done = (err: Error | null, data?: Uint8Array): void => {
      if (settled) return;
      settled = true;
      signal.removeEventListener('abort', onAbort);
      if (err) { for (const c of chunks) zeroize(c); chunks.length = 0; reject(err); }
      else { resolve(data!); }
    };
    const req = transport.request(
      {
        protocol: rpcUrl.protocol,
        hostname: stripHostBrackets(rpcUrl.hostname),
        port: rpcUrl.port || undefined,
        path: `${rpcUrl.pathname}${rpcUrl.search}`,
        method: 'POST',
        headers: safeHeaders({
          'content-type': 'application/json',
          accept: 'application/json',
          'content-length': String(bodyBytes.byteLength),
        }),
        agent: false,
        ...(pinnedLookup ? { lookup: pinnedLookup } : {}),
      },
      (res) => {
        const status = res.statusCode ?? 0;
        if (status >= 300 && status < 400) { res.destroy(); done(new ForgeError('BlockedOrigin', 'RPC redirect rejected')); return; }
        if (status < 200 || status >= 300) { res.destroy(); done(new ForgeError('InvalidInput', `RPC HTTP ${status}`)); return; }
        let total = 0;
        res.on('data', (chunk: Buffer | string) => {
          const b = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          total += b.byteLength;
          if (total > maxResponseBytes) {
            res.destroy();
            zeroize(b);
            done(new ForgeError('ResponseTooLarge', 'RPC response exceeds byte cap'));
            return;
          }
          chunks.push(b);
        });
        res.on('end', () => {
          const out = new Uint8Array(total);
          let off = 0;
          for (const c of chunks) { out.set(c, off); off += c.byteLength; zeroize(c); }
          chunks.length = 0;
          done(null, out);
        });
        res.on('error', (err) => done(new ForgeError('InvalidInput', sanitizeErrorMessage(err))));
      },
    );
    const onAbort = (): void => { req.destroy(); done(new ForgeError('Timeout', 'RPC request timed out or aborted')); };
    signal.addEventListener('abort', onAbort, { once: true });
    req.on('error', (err) => {
      if (isTimedOut() || signal.aborted) { done(new ForgeError('Timeout', 'RPC request timed out or aborted')); return; }
      if (err instanceof BlockedAddressError || (err as NodeJS.ErrnoException)?.code === 'ERR_PINNED_LOOKUP_REJECTED') {
        done(new ForgeError('BlockedOrigin', BLOCKED_RPC_MSG));
        return;
      }
      done(new ForgeError('InvalidInput', sanitizeErrorMessage(err)));
    });
    req.write(bodyBytes);
    req.end();
  });
}

export async function callJsonRpc(params: {
  readonly rpcUrl: URL;
  readonly allowPrivateRpc: boolean;
  readonly lookup?: LookupFn;
  readonly timeoutMs: number;
  readonly maxResponseBytes: number;
  readonly id: number;
  readonly method: string;
  readonly rpcParams: readonly unknown[];
  readonly signal?: AbortSignal;
}): Promise<unknown> {
  const controller = new AbortController();
  let timedOut = false;
  const onExternal = (): void => controller.abort();
  if (params.signal) {
    if (params.signal.aborted) throw new ForgeError('Timeout', 'RPC request aborted');
    params.signal.addEventListener('abort', onExternal, { once: true });
  }
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, params.timeoutMs);
  try {
    let resolved: readonly ResolvedAddress[] = [];
    if (!params.allowPrivateRpc) {
      try {
        resolved = await assertPublicAddress(params.rpcUrl.hostname, params.lookup);
      } catch {
        throw new ForgeError('BlockedOrigin', BLOCKED_RPC_MSG);
      }
    } else if (params.lookup && !isIP(stripHostBrackets(params.rpcUrl.hostname))) {
      resolved = await params.lookup(normalizeHost(params.rpcUrl.hostname));
      if (resolved.length === 0) throw new ForgeError('InvalidOriginUrl', 'RPC DNS lookup returned no addresses');
    }
    const bodyBytes = Buffer.from(
      JSON.stringify({ jsonrpc: '2.0', id: params.id, method: params.method, params: params.rpcParams }),
      'utf8',
    );
    const rawBytes = await sendJsonRpcHttp({
      rpcUrl: params.rpcUrl,
      bodyBytes,
      resolved,
      maxResponseBytes: params.maxResponseBytes,
      signal: controller.signal,
      isTimedOut: () => timedOut,
    });
    let parsed: unknown;
    try {
      parsed = parseJsonStrict(Buffer.from(rawBytes).toString('utf8'));
    } finally {
      zeroize(rawBytes);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new ForgeError('InvalidInput', 'Malformed JSON-RPC response');
    }
    const obj = parsed as Record<string, unknown>;
    if (obj.error !== undefined && obj.error !== null) {
      const errMsg = typeof (obj.error as Record<string, unknown>).message === 'string'
        ? sanitizeErrorMessage((obj.error as Record<string, unknown>).message, 120)
        : 'JSON-RPC error';
      throw new ForgeError('InvalidInput', `RPC ${params.method} failed: ${errMsg}`);
    }
    if (!Object.hasOwn(obj, 'result')) throw new ForgeError('InvalidInput', 'JSON-RPC response missing result');
    return obj.result;
  } catch (err) {
    if (err instanceof ForgeError) throw err;
    throw new ForgeError(timedOut || controller.signal.aborted ? 'Timeout' : 'InvalidInput', sanitizeErrorMessage(err));
  } finally {
    clearTimeout(timer);
    if (params.signal) params.signal.removeEventListener('abort', onExternal);
  }
}
