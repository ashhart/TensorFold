import { isLowerHex, safeHeaders, sanitizeErrorMessage } from '@tensorfold/core';
import type { HashcashChallenge } from '@tensorfold/privacy';
import type {
  ForgeClaimRequest,
  ForgeJobProgress,
  ForgeLeaseReceiptRecord,
  ForgeRoundCheckpoint,
  ForgeSlotLease,
  ForgeSubmissionOutcome,
} from './coordinator.js';
import {
  parseHttpUrl,
  sendClientRequest,
  type ClientNetConfig,
  type ForgeHttpClientOptions,
  type ForgeObliviousRelayConfig,
  type ParsedRelayConfig,
  type RawClientResponse,
} from './http-transport-client-net.js';
import {
  assertValidWorkerAnonId,
  parseResponseObject,
  rehydrateAttestationAmountUsdc,
  validateLeaseReceiptResponse,
  validateSlotLeaseResponse,
  validateSubmitOutcomeResponse,
  type ForgeHealthResponse,
} from './http-transport-client-rpc.js';
import {
  FORGE_DEFAULT_HTTP_TIMEOUT_MS,
  FORGE_HTTP_MAX_BINARY_BYTES,
  FORGE_HTTP_MAX_JSON_BYTES,
  ForgeTransportError,
  decodeRoundCheckpointFrame,
  serializeVoucherForJson,
} from './http-transport-io.js';
import { parseForgeManifest, type ForgeJobManifest } from './manifest.js';
import { secureZero } from './types.js';
import type { ForgeWorkerClient } from './worker.js';

export type { ForgeHealthResponse, ForgeHttpClientOptions, ForgeObliviousRelayConfig };

const UTF8_ENCODER = new TextEncoder();

export class ForgeHttpClient implements ForgeWorkerClient {
  private readonly netCfg: ClientNetConfig;
  private readonly timeoutMs: number;

  constructor(options: ForgeHttpClientOptions) {
    const hasUnix = typeof options.unixSocketPath === 'string' && options.unixSocketPath.length > 0;
    const hasBase = typeof options.baseUrl === 'string' && options.baseUrl.length > 0;
    const hasRelay = options.obliviousRelay !== undefined;
    if (!hasUnix && !hasBase && !hasRelay) {
      throw new ForgeTransportError('InvalidConfig', 'Specify baseUrl, unixSocketPath, or obliviousRelay');
    }
    if (hasUnix && (hasBase || hasRelay)) {
      throw new ForgeTransportError('InvalidConfig', 'unixSocketPath cannot be combined with baseUrl or obliviousRelay');
    }
    const baseUrl = hasBase ? parseHttpUrl(options.baseUrl!, 'baseUrl') : undefined;
    let relay: ParsedRelayConfig | undefined;
    if (hasRelay) {
      const r = options.obliviousRelay!;
      if (!isLowerHex(r.hop1PubKeyHex, 64) || !isLowerHex(r.hop2PubKeyHex, 64)) {
        throw new ForgeTransportError('InvalidConfig', 'Relay public keys must be 64-char lowercase hex');
      }
      const hop1Url = parseHttpUrl(r.hop1Url, 'obliviousRelay.hop1Url');
      const targetStr = r.hop2TargetUrl ?? (baseUrl ? `${baseUrl.href.replace(/\/+$/, '')}/v1/forge/relay` : '');
      if (!targetStr) throw new ForgeTransportError('InvalidConfig', 'obliviousRelay requires baseUrl or hop2TargetUrl');
      relay = {
        hop1Url,
        hop1Pub: new Uint8Array(Buffer.from(r.hop1PubKeyHex, 'hex')),
        hop2Pub: new Uint8Array(Buffer.from(r.hop2PubKeyHex, 'hex')),
        hop2TargetUrl: parseHttpUrl(targetStr, 'obliviousRelay.hop2TargetUrl'),
      };
    }
    const timeout = options.timeoutMs ?? FORGE_DEFAULT_HTTP_TIMEOUT_MS;
    if (!Number.isFinite(timeout) || timeout <= 0) {
      throw new ForgeTransportError('InvalidConfig', 'timeoutMs must be finite > 0');
    }
    this.timeoutMs = timeout;
    this.netCfg = {
      baseUrl,
      unixSocketPath: hasUnix ? options.unixSocketPath : undefined,
      allowPrivateAddresses: options.allowPrivateAddresses ?? false,
      lookup: options.lookup,
      fetchImpl: options.fetchImpl,
      relay,
    };
  }

  async health(signal?: AbortSignal): Promise<ForgeHealthResponse> {
    return this.requestJson<ForgeHealthResponse>('GET', '/v1/forge/health', undefined, signal);
  }

  async listManifests(signal?: AbortSignal): Promise<readonly ForgeJobManifest[]> {
    const data = await this.requestJson<{ readonly manifests?: readonly unknown[] }>('GET', '/v1/forge/manifests', undefined, signal);
    if (!Array.isArray(data.manifests)) throw new ForgeTransportError('InvalidResponse', 'Expected manifests array');
    return data.manifests.map((m) => parseForgeManifest(m as Record<string, unknown>));
  }

  async getPowChallenge(signal?: AbortSignal): Promise<HashcashChallenge | null> {
    const res = await this.send('GET', '/v1/forge/pow/challenge', {}, new Uint8Array(0), FORGE_HTTP_MAX_JSON_BYTES, signal);
    try {
      if (res.status === 404) return null;
      if (res.status < 200 || res.status >= 300) throw new ForgeTransportError('HttpError', `HTTP ${res.status}`, res.status);
      return parseResponseObject(res.body) as unknown as HashcashChallenge;
    } finally {
      secureZero(res.body);
    }
  }

  async claimSlot(request: ForgeClaimRequest, signal?: AbortSignal): Promise<ForgeSlotLease | null> {
    const wire: Record<string, unknown> = {
      jobHash: request.jobHash,
      workerAnonId: request.workerAnonId,
      backend: request.backend,
      freeMemMib: request.freeMemMib,
      claimRequestId: request.claimRequestId,
      ...(request.privacyTier !== undefined ? { privacyTier: request.privacyTier } : {}),
      ...(request.teeAttestation !== undefined ? { teeAttestation: request.teeAttestation } : {}),
      ...(request.leaseMs !== undefined ? { leaseMs: request.leaseMs } : {}),
      ...(request.pow !== undefined ? { pow: request.pow } : {}),
      ...(request.voucher !== undefined ? { voucher: serializeVoucherForJson(request.voucher) } : {}),
    };
    const data = await this.requestJson<{ readonly lease?: unknown }>('POST', '/v1/forge/claims', wire, signal);
    if (data.lease === null) return null;
    return validateSlotLeaseResponse(data.lease);
  }

  async heartbeatLease(leaseId: string, workerAnonId: string, signal?: AbortSignal): Promise<ForgeSlotLease> {
    const data = await this.requestJson<{ readonly lease?: unknown }>(
      'POST', '/v1/forge/claims/heartbeat', { leaseId, workerAnonId }, signal,
    );
    return validateSlotLeaseResponse(data.lease);
  }

  async releaseLease(leaseId: string, workerAnonId: string, signal?: AbortSignal): Promise<boolean> {
    const data = await this.requestJson<{ readonly released: boolean }>(
      'POST', '/v1/forge/claims/release', { leaseId, workerAnonId }, signal,
    );
    return Boolean(data.released);
  }

  async submitArtifact(
    leaseId: string,
    workerAnonId: string,
    artifactBytes: Uint8Array,
    signal?: AbortSignal,
  ): Promise<ForgeSubmissionOutcome> {
    if (artifactBytes.byteLength > FORGE_HTTP_MAX_BINARY_BYTES) {
      throw new ForgeTransportError('PayloadTooLarge', 'Artifact exceeds 16 MiB cap', 413);
    }
    const headers = safeHeaders({
      'content-type': 'application/octet-stream',
      'x-forge-lease-id': leaseId,
      'x-forge-worker-id': workerAnonId,
    });
    const res = await this.send('POST', '/v1/forge/submit', headers, artifactBytes, FORGE_HTTP_MAX_JSON_BYTES, signal);
    try {
      if (res.status < 200 || res.status >= 300) {
        throw new ForgeTransportError('HttpError', `Submit failed with HTTP ${res.status}`, res.status);
      }
      return validateSubmitOutcomeResponse(parseResponseObject(res.body));
    } finally {
      secureZero(res.body);
    }
  }

  async getRoundCheckpoint(
    jobHash: string,
    roundIndex?: number,
    signal?: AbortSignal,
    leaseAuth?: { readonly leaseId: string; readonly workerAnonId: string },
  ): Promise<ForgeRoundCheckpoint | null> {
    if (!isLowerHex(jobHash, 64)) throw new ForgeTransportError('InvalidConfig', 'Invalid jobHash');
    if (
      roundIndex !== undefined &&
      (typeof roundIndex !== 'number' || !Number.isSafeInteger(roundIndex) || roundIndex < 0 || roundIndex > 0xffffffff)
    ) {
      throw new ForgeTransportError('InvalidConfig', 'Invalid roundIndex');
    }
    if (leaseAuth !== undefined) {
      if (!isLowerHex(leaseAuth.leaseId, 32)) throw new ForgeTransportError('InvalidConfig', 'Invalid leaseId');
      assertValidWorkerAnonId(leaseAuth.workerAnonId);
    }
    const path = roundIndex !== undefined ? `/v1/forge/checkpoints/${jobHash}/${roundIndex}` : `/v1/forge/checkpoints/${jobHash}`;
    const headers = safeHeaders({
      accept: 'application/octet-stream',
      ...(leaseAuth !== undefined ? { 'x-forge-lease-id': leaseAuth.leaseId, 'x-forge-worker-id': leaseAuth.workerAnonId } : {}),
    });
    const res = await this.send('GET', path, headers, new Uint8Array(0), FORGE_HTTP_MAX_BINARY_BYTES, signal);
    try {
      if (res.status === 404) return null;
      if (res.status < 200 || res.status >= 300) throw new ForgeTransportError('HttpError', `HTTP ${res.status}`, res.status);
      const ckpt = decodeRoundCheckpointFrame(jobHash, res.body);
      if (roundIndex !== undefined && ckpt.roundIndex !== roundIndex) {
        secureZero(ckpt.weights);
        throw new ForgeTransportError('InvalidResponse', 'Round checkpoint roundIndex mismatch');
      }
      return ckpt;
    } finally {
      secureZero(res.body);
    }
  }

  async getLeaseReceipt(leaseId: string, workerAnonId: string, signal?: AbortSignal): Promise<ForgeLeaseReceiptRecord> {
    if (!isLowerHex(leaseId, 32)) throw new ForgeTransportError('InvalidConfig', 'Invalid leaseId');
    assertValidWorkerAnonId(workerAnonId);
    const headers = safeHeaders({ accept: 'application/json', 'x-forge-worker-id': workerAnonId });
    const res = await this.send('GET', `/v1/forge/receipts/${leaseId}`, headers, new Uint8Array(0), FORGE_HTTP_MAX_JSON_BYTES, signal);
    try {
      if (res.status < 200 || res.status >= 300) throw new ForgeTransportError('HttpError', `HTTP ${res.status}`, res.status);
      const parsed = parseResponseObject(res.body);
      rehydrateAttestationAmountUsdc(parsed);
      const receipt = validateLeaseReceiptResponse(parsed);
      if (receipt.leaseId !== leaseId || receipt.workerAnonId !== workerAnonId) {
        throw new ForgeTransportError('InvalidResponse', 'Receipt leaseId or workerAnonId mismatch');
      }
      return receipt;
    } finally {
      secureZero(res.body);
    }
  }

  async getJobProgress(jobHash: string, signal?: AbortSignal): Promise<ForgeJobProgress> {
    if (!isLowerHex(jobHash, 64)) throw new ForgeTransportError('InvalidConfig', 'Invalid jobHash');
    return this.requestJson<ForgeJobProgress>('GET', `/v1/forge/status/${jobHash}`, undefined, signal);
  }

  private async requestJson<T>(
    method: 'GET' | 'POST',
    path: string,
    payload: Record<string, unknown> | undefined,
    signal?: AbortSignal,
  ): Promise<T> {
    const body = payload !== undefined ? UTF8_ENCODER.encode(JSON.stringify(payload)) : new Uint8Array(0);
    const headers = payload !== undefined ? safeHeaders({ 'content-type': 'application/json' }) : safeHeaders({ accept: 'application/json' });
    try {
      const res = await this.send(method, path, headers, body, FORGE_HTTP_MAX_JSON_BYTES, signal);
      try {
        if (res.status < 200 || res.status >= 300) {
          throw new ForgeTransportError('HttpError', `HTTP ${res.status}`, res.status);
        }
        return parseResponseObject(res.body) as T;
      } finally {
        secureZero(res.body);
      }
    } finally {
      secureZero(body);
    }
  }

  private async send(
    method: 'GET' | 'POST',
    path: string,
    headers: Record<string, string>,
    body: Uint8Array,
    maxResponseBytes: number,
    externalSignal?: AbortSignal,
  ): Promise<RawClientResponse> {
    const controller = new AbortController();
    let timedOut = false;
    const onExternal = (): void => controller.abort();
    if (externalSignal) {
      if (externalSignal.aborted) throw new ForgeTransportError('Timeout', 'Request aborted');
      externalSignal.addEventListener('abort', onExternal, { once: true });
    }
    const timer = setTimeout(() => { timedOut = true; controller.abort(); }, this.timeoutMs);
    try {
      return await sendClientRequest(this.netCfg, method, path, headers, body, maxResponseBytes, controller.signal);
    } catch (err) {
      if (err instanceof ForgeTransportError) throw err;
      throw new ForgeTransportError(timedOut || controller.signal.aborted ? 'Timeout' : 'HttpError', sanitizeErrorMessage(err));
    } finally {
      clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener('abort', onExternal);
    }
  }
}
