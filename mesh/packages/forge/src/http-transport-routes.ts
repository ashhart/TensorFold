import { isLowerHex } from '@tensorfold/core';
import type { ForgeClaimRequest, ForgeCoordinator } from './coordinator.js';
import {
  FORGE_HTTP_MAX_JSON_BYTES,
  deserializeVoucherFromJson,
  encodeRoundCheckpointFrame,
  isJsonContentType,
  mapErrorToHttpStatus,
  parseJsonObjectStrict,
  sanitizeTransportError,
  type RelayRpcResponse,
} from './http-transport-io.js';
import { serializeForgeManifest } from './manifest.js';
import { STAGE_ACTIVE, STAGE_DRAINING } from './preemption.js';
import { ForgeError, parseJsonStrict, secureZero } from './types.js';

export interface ForgeRouteContext {
  readonly coordinator: ForgeCoordinator;
  readonly relayEnabled: boolean;
  readonly maxHttpLeaseMs: number;
}

const JSON_CT = 'application/json; charset=utf-8';
const BIN_CT = 'application/octet-stream';
const CANONICAL_UINT_RE = /^(?:0|[1-9]\d{0,9})$/;
const UTF8_ENCODER = new TextEncoder();
const STATIC_LOGGED_PATHS = new Set<string>([
  '/v1/forge/health',
  '/v1/forge/manifests',
  '/v1/forge/pow/challenge',
  '/v1/forge/claims',
  '/v1/forge/claims/heartbeat',
  '/v1/forge/claims/release',
  '/v1/forge/submit',
  '/v1/forge/relay',
]);

export function sanitizeLoggedPath(path: string): string {
  if (STATIC_LOGGED_PATHS.has(path)) return path;
  if (path.startsWith('/v1/forge/receipts/')) return '/v1/forge/receipts/:leaseId';
  if (path.startsWith('/v1/forge/checkpoints/')) return '/v1/forge/checkpoints/:jobHash/:round';
  if (path.startsWith('/v1/forge/status/')) return '/v1/forge/status/:jobHash';
  return '/v1/forge/unknown';
}

export function jsonResp(
  status: number,
  body: unknown,
  headers?: Record<string, string>,
): RelayRpcResponse {
  const serialized = JSON.stringify(body, (_key, value: unknown) =>
    typeof value === 'bigint' ? value.toString(10) : value,
  );
  return {
    status,
    contentType: JSON_CT,
    ...(headers ? { headers } : {}),
    body: UTF8_ENCODER.encode(serialized),
  };
}

function handleHealth(ctx: ForgeRouteContext): RelayRpcResponse {
  const stageState = ctx.coordinator.getStageState();
  const isActive = stageState === STAGE_ACTIVE;
  const status = isActive ? 200 : 503;
  const healthStatus = isActive ? 'ok' : stageState === STAGE_DRAINING ? 'draining' : 'paused';
  return jsonResp(
    status,
    {
      status: healthStatus,
      stageState,
      jobs: ctx.coordinator.listManifests().length,
      powEnabled: ctx.coordinator.hasPowEnabled,
      voucherEnabled: ctx.coordinator.hasVoucherEnabled,
      relayEnabled: ctx.relayEnabled,
    },
    { 'x-tensorfold-stage-state': stageState },
  );
}

function handleCheckpointGet(
  ctx: ForgeRouteContext,
  path: string,
  headers: Record<string, string>,
): RelayRpcResponse {
  const rest = path.slice('/v1/forge/checkpoints/'.length);
  const parts = rest.split('/');
  if (parts.length !== 1 && parts.length !== 2) return jsonResp(400, { error: 'Invalid checkpoint path' });
  const jobHash = parts[0]!;
  if (!isLowerHex(jobHash, 64)) return jsonResp(400, { error: 'Invalid jobHash' });
  let roundIndex: number | undefined;
  if (parts.length === 2) {
    const roundStr = parts[1]!;
    if (!CANONICAL_UINT_RE.test(roundStr)) return jsonResp(400, { error: 'Invalid roundIndex' });
    roundIndex = Number(roundStr);
    if (!Number.isSafeInteger(roundIndex) || roundIndex > 0xffffffff) {
      return jsonResp(400, { error: 'Invalid roundIndex' });
    }
  }
  const leaseId = headers['x-forge-lease-id'];
  const workerAnonId = headers['x-forge-worker-id'];
  if (!leaseId || !workerAnonId) {
    return jsonResp(401, { error: 'Missing x-forge-lease-id or x-forge-worker-id' });
  }
  if (typeof ctx.coordinator.getRoundCheckpointFrameForLease === 'function') {
    return {
      status: 200,
      contentType: BIN_CT,
      body: ctx.coordinator.getRoundCheckpointFrameForLease(leaseId, workerAnonId, jobHash, roundIndex),
    };
  }
  const ckpt = ctx.coordinator.getRoundCheckpointForLease(leaseId, workerAnonId, jobHash, roundIndex);
  try {
    return { status: 200, contentType: BIN_CT, body: encodeRoundCheckpointFrame(ckpt) };
  } finally {
    secureZero(ckpt.weights);
  }
}

function handleClaimsPost(
  ctx: ForgeRouteContext,
  path: string,
  headers: Record<string, string>,
  body: Uint8Array,
): RelayRpcResponse {
  if (body.byteLength > FORGE_HTTP_MAX_JSON_BYTES) {
    return jsonResp(413, { error: 'Payload exceeds JSON byte limit' });
  }
  if (!isJsonContentType(headers)) {
    return jsonResp(415, { error: 'Content-Type must be application/json' });
  }
  const raw = parseJsonObjectStrict(body);
  if (path === '/v1/forge/claims') {
    let cappedLeaseMs: number | undefined;
    if (raw.leaseMs !== undefined) {
      if (typeof raw.leaseMs !== 'number' || !Number.isSafeInteger(raw.leaseMs) || raw.leaseMs < 1) {
        throw new ForgeError('InvalidInput', 'leaseMs must be a positive safe integer');
      }
      cappedLeaseMs = Math.min(raw.leaseMs, ctx.maxHttpLeaseMs);
    }
    const voucher = raw.voucher !== undefined ? deserializeVoucherFromJson(raw.voucher) : undefined;
    try {
      const claimReq: ForgeClaimRequest = {
        jobHash: raw.jobHash as string,
        workerAnonId: raw.workerAnonId as string,
        backend: raw.backend as ForgeClaimRequest['backend'],
        freeMemMib: raw.freeMemMib as number,
        claimRequestId: raw.claimRequestId as string,
        ...(raw.privacyTier !== undefined ? { privacyTier: raw.privacyTier as ForgeClaimRequest['privacyTier'] } : {}),
        ...(raw.teeAttestation !== undefined ? { teeAttestation: raw.teeAttestation as ForgeClaimRequest['teeAttestation'] } : {}),
        ...(cappedLeaseMs !== undefined ? { leaseMs: cappedLeaseMs } : {}),
        ...(raw.pow !== undefined ? { pow: raw.pow as ForgeClaimRequest['pow'] } : {}),
        ...(voucher !== undefined ? { voucher } : {}),
      };
      return jsonResp(200, { lease: ctx.coordinator.claimSlot(claimReq) });
    } finally {
      if (voucher) secureZero(voucher.token);
    }
  }
  if (path === '/v1/forge/claims/heartbeat') {
    let cappedExtendMs: number | undefined;
    if (raw.extendMs !== undefined) {
      if (typeof raw.extendMs !== 'number' || !Number.isSafeInteger(raw.extendMs) || raw.extendMs < 1) {
        throw new ForgeError('InvalidInput', 'extendMs must be a positive safe integer');
      }
      cappedExtendMs = Math.min(raw.extendMs, ctx.maxHttpLeaseMs);
    }
    const lease = ctx.coordinator.heartbeatLease(
      raw.leaseId as string, raw.workerAnonId as string, undefined, cappedExtendMs,
    );
    return jsonResp(200, { lease });
  }
  if (path === '/v1/forge/claims/release') {
    return jsonResp(200, { released: ctx.coordinator.releaseLease(raw.leaseId as string, raw.workerAnonId as string) });
  }
  return jsonResp(404, { error: 'Not found' });
}

export async function dispatchForgeRequest(
  ctx: ForgeRouteContext,
  method: string,
  path: string,
  headers: Record<string, string>,
  body: Uint8Array,
): Promise<RelayRpcResponse> {
  try {
    if (method === 'GET' && path === '/v1/forge/health') return handleHealth(ctx);
    if (method === 'GET' && path === '/v1/forge/manifests') {
      const manifests = ctx.coordinator.listManifests().map((m) => parseJsonStrict(serializeForgeManifest(m)));
      return jsonResp(200, { manifests });
    }
    if (method === 'GET' && path === '/v1/forge/pow/challenge') {
      if (!ctx.coordinator.hasPowEnabled) return jsonResp(404, { error: 'Hashcash PoW not enabled' });
      return jsonResp(200, ctx.coordinator.issuePowChallenge());
    }
    if (method === 'GET' && path.startsWith('/v1/forge/status/')) {
      const jobHash = path.slice('/v1/forge/status/'.length);
      if (!isLowerHex(jobHash, 64)) return jsonResp(400, { error: 'Invalid jobHash' });
      return jsonResp(200, ctx.coordinator.getJobProgress(jobHash));
    }
    if (method === 'GET' && path.startsWith('/v1/forge/checkpoints/')) {
      return handleCheckpointGet(ctx, path, headers);
    }
    if (method === 'GET' && path.startsWith('/v1/forge/receipts/')) {
      const leaseId = path.slice('/v1/forge/receipts/'.length);
      if (!isLowerHex(leaseId, 32)) return jsonResp(400, { error: 'Invalid leaseId' });
      const workerAnonId = headers['x-forge-worker-id'];
      if (!workerAnonId) return jsonResp(400, { error: 'Missing x-forge-worker-id' });
      return jsonResp(200, ctx.coordinator.getLeaseReceipt(leaseId, workerAnonId));
    }
    if (method === 'POST' && path.startsWith('/v1/forge/claims')) {
      return handleClaimsPost(ctx, path, headers, body);
    }
    if (method === 'POST' && path === '/v1/forge/submit') {
      const leaseId = headers['x-forge-lease-id'];
      const workerAnonId = headers['x-forge-worker-id'];
      if (!leaseId || !workerAnonId) return jsonResp(400, { error: 'Missing x-forge-lease-id or x-forge-worker-id' });
      const outcome = await ctx.coordinator.submitArtifact({ leaseId, workerAnonId, artifactBytes: body });
      return jsonResp(200, {
        ...outcome,
        ...(typeof outcome.infraFailure === 'boolean' ? { infraFailure: outcome.infraFailure } : {}),
        ...(typeof outcome.nonPenalizing === 'boolean' ? { nonPenalizing: outcome.nonPenalizing } : {}),
      });
    }
    return jsonResp(404, { error: 'Not found' });
  } catch (err) {
    return jsonResp(mapErrorToHttpStatus(err), { error: sanitizeTransportError(err) });
  }
}
