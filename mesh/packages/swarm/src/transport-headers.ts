import type * as http from 'node:http';
import { isLowerHex, parseJsonStrict, type LogitEntry, type LookupFn } from '@tensorfold/core';
import type { SwarmPeerDescriptor, SwarmStageState } from './placement.js';

export const DEFAULT_SWARM_HOP_PATH = '/v1/swarm/hop';
const MAX_HEADER_JSON_BYTES = 64 * 1024;

export type StageHopErrorCode =
  | 'InvalidEndpoint'
  | 'Timeout'
  | 'Aborted'
  | 'StageDraining'
  | 'StagePaused'
  | 'CircuitStateEvicted'
  | 'HttpError'
  | 'RedirectNotAllowed'
  | 'ResponseTooLarge'
  | 'InvalidResponse'
  | 'RequestFailed';

export class StageHopError extends Error {
  readonly code: StageHopErrorCode;
  readonly statusCode?: number;
  constructor(code: StageHopErrorCode, message: string, statusCode?: number) {
    super(message);
    this.name = 'StageHopError';
    this.code = code;
    this.statusCode = statusCode;
  }
}

export interface HopResult {
  readonly frame: Uint8Array;
  readonly emittedTokens?: readonly string[];
  readonly emittedTokenIds?: readonly number[];
  readonly topkLogits?: readonly LogitEntry[];
  readonly witnessReceiptHex?: string;
  readonly witnessDigestHex?: string;
  readonly instanceHex?: string;
  readonly epoch?: number;
  readonly stageDraining?: boolean;
  readonly stageState?: SwarmStageState;
  readonly promptTokens?: number;
  readonly completionTokens?: number;
}

export interface StageHopRequest {
  readonly promptTokens?: number;
}

export interface StageTransport {
  executeHop(
    peer: SwarmPeerDescriptor,
    encodedFrame: Uint8Array,
    timeoutMs: number,
    signal?: AbortSignal,
    request?: StageHopRequest,
  ): Promise<HopResult>;
}

export interface HttpStageTransportOptions {
  readonly allowPrivateAddresses?: boolean;
  readonly lookup?: LookupFn;
  readonly maxResponseBytes?: number;
  readonly apiKey?: string;
  readonly hopPath?: string;
}

export function encodeSwarmHopHeaderJson(value: unknown): string {
  return Buffer.from(JSON.stringify(value), 'utf8').toString('base64url');
}

export function headerStr(headers: http.IncomingHttpHeaders, name: string): string | undefined {
  const val = headers[name];
  if (typeof val === 'string') return val.trim();
  if (Array.isArray(val) && val.length === 1 && typeof val[0] === 'string') return val[0].trim();
  return undefined;
}

function normalizeStageStateToken(token: string): SwarmStageState | null {
  const norm = token.trim().toLowerCase();
  if (norm === 'active' || norm === 'stage_active') return 'active';
  if (norm === 'draining' || norm === 'stage_draining') return 'draining';
  if (norm === 'paused' || norm === 'stage_paused') return 'paused';
  return null;
}

export function parseStageStateHeader(headers: http.IncomingHttpHeaders): SwarmStageState | undefined {
  const raw = headers['x-tf-stage-state'];
  if (raw === undefined) return undefined;
  const rawList = Array.isArray(raw) ? raw : [raw];
  if (rawList.length === 0) {
    throw new StageHopError('InvalidResponse', 'Empty x-tf-stage-state header');
  }
  let resolved: SwarmStageState | undefined;
  let tokenCount = 0;
  for (const item of rawList) {
    if (typeof item !== 'string') {
      throw new StageHopError('InvalidResponse', 'Invalid x-tf-stage-state header type');
    }
    const parts = item.split(',');
    for (const part of parts) {
      const normalized = normalizeStageStateToken(part);
      if (normalized === null) {
        throw new StageHopError('InvalidResponse', 'Invalid value in x-tf-stage-state header');
      }
      tokenCount += 1;
      if (resolved !== undefined && resolved !== normalized) {
        throw new StageHopError('InvalidResponse', 'Conflicting duplicate x-tf-stage-state headers');
      }
      resolved = normalized;
    }
  }
  if (tokenCount === 0) {
    throw new StageHopError('InvalidResponse', 'Empty x-tf-stage-state header');
  }
  return resolved;
}

export function parseOptionalIntHeader(headers: http.IncomingHttpHeaders, name: string): number | undefined {
  const raw = headerStr(headers, name);
  if (raw === undefined || raw.length === 0) return undefined;
  if (!/^\d+$/.test(raw)) throw new StageHopError('InvalidResponse', `Invalid integer header ${name}`);
  const num = Number(raw);
  if (!Number.isSafeInteger(num) || num < 0) {
    throw new StageHopError('InvalidResponse', `Unsafe integer header ${name}`);
  }
  return num;
}

function decodeBase64UrlJson(raw: string, headerName: string): unknown {
  if (raw.length === 0 || raw.length > MAX_HEADER_JSON_BYTES * 2 || !/^[A-Za-z0-9_-]+={0,2}$/.test(raw)) {
    throw new StageHopError('InvalidResponse', `Invalid length or encoding for ${headerName}`);
  }
  const buf = Buffer.from(raw, 'base64url');
  if (buf.byteLength > MAX_HEADER_JSON_BYTES) {
    throw new StageHopError('InvalidResponse', `Decoded ${headerName} too large`);
  }
  try {
    return parseJsonStrict(buf, 16);
  } catch {
    throw new StageHopError('InvalidResponse', `Invalid JSON in ${headerName}`);
  }
}

function parseEmittedTokens(headers: http.IncomingHttpHeaders): string[] | undefined {
  if (headers['x-tf-emitted-tokens'] === undefined) return undefined;
  const raw = headerStr(headers, 'x-tf-emitted-tokens');
  if (raw === undefined) throw new StageHopError('InvalidResponse', 'Invalid x-tf-emitted-tokens header');
  const parsed = decodeBase64UrlJson(raw, 'x-tf-emitted-tokens');
  if (!Array.isArray(parsed) || !parsed.every((t) => typeof t === 'string')) {
    throw new StageHopError('InvalidResponse', 'x-tf-emitted-tokens must be a string array');
  }
  return parsed as string[];
}

export function validateEmittedTokenIds(
  emittedTokens: readonly string[] | undefined,
  emittedTokenIds: readonly number[],
): number[] {
  if (emittedTokens === undefined) {
    throw new StageHopError('InvalidResponse', 'x-tf-emitted-token-ids requires x-tf-emitted-tokens');
  }
  if (!Array.isArray(emittedTokenIds) || emittedTokenIds.length !== emittedTokens.length) {
    throw new StageHopError('InvalidResponse', 'x-tf-emitted-token-ids length mismatch');
  }
  const out: number[] = [];
  for (const id of emittedTokenIds) {
    if (typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id > 0xffffffff) {
      throw new StageHopError('InvalidResponse', 'Invalid tokenId in x-tf-emitted-token-ids');
    }
    out.push(id);
  }
  return out;
}

function parseEmittedTokenIds(
  headers: http.IncomingHttpHeaders,
  emittedTokens: readonly string[] | undefined,
): number[] | undefined {
  if (headers['x-tf-emitted-token-ids'] === undefined) return undefined;
  const raw = headerStr(headers, 'x-tf-emitted-token-ids');
  if (raw === undefined) throw new StageHopError('InvalidResponse', 'Invalid x-tf-emitted-token-ids header');
  if (emittedTokens === undefined) throw new StageHopError('InvalidResponse', 'x-tf-emitted-token-ids requires x-tf-emitted-tokens');
  const parsed = decodeBase64UrlJson(raw, 'x-tf-emitted-token-ids');
  if (!Array.isArray(parsed)) throw new StageHopError('InvalidResponse', 'x-tf-emitted-token-ids must be a uint32 array');
  return validateEmittedTokenIds(emittedTokens, parsed as readonly number[]);
}

function parseTopkLogits(headers: http.IncomingHttpHeaders): LogitEntry[] | undefined {
  const raw = headerStr(headers, 'x-tf-topk-logits');
  if (raw === undefined) return undefined;
  const parsed = decodeBase64UrlJson(raw, 'x-tf-topk-logits');
  if (!Array.isArray(parsed)) throw new StageHopError('InvalidResponse', 'x-tf-topk-logits must be an array');
  const out: LogitEntry[] = [];
  for (const item of parsed) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) {
      throw new StageHopError('InvalidResponse', 'Invalid entry in x-tf-topk-logits');
    }
    const o = item as Record<string, unknown>;
    if (
      typeof o.tokenId !== 'number' || !Number.isInteger(o.tokenId) || o.tokenId < 0 || o.tokenId > 0xffffffff ||
      typeof o.logit !== 'number' || !Number.isFinite(o.logit)
    ) {
      throw new StageHopError('InvalidResponse', 'Invalid tokenId or logit in x-tf-topk-logits');
    }
    out.push({ tokenId: o.tokenId, logit: o.logit });
  }
  return out;
}

export function parseHopResponseHeaders(
  headers: http.IncomingHttpHeaders,
  frame: Uint8Array,
): HopResult {
  const witnessReceiptHex = headerStr(headers, 'x-tf-witness-receipt');
  const witnessDigestHex = headerStr(headers, 'x-tf-witness-digest');
  const instanceHex = headerStr(headers, 'x-tf-witness-instance');
  if (witnessReceiptHex !== undefined && !isLowerHex(witnessReceiptHex, 128)) {
    throw new StageHopError('InvalidResponse', 'Invalid x-tf-witness-receipt header');
  }
  if (witnessDigestHex !== undefined && !isLowerHex(witnessDigestHex, 64)) {
    throw new StageHopError('InvalidResponse', 'Invalid x-tf-witness-digest header');
  }
  if (instanceHex !== undefined && !isLowerHex(instanceHex, 32)) {
    throw new StageHopError('InvalidResponse', 'Invalid x-tf-witness-instance header');
  }
  const stageState = parseStageStateHeader(headers);
  const emittedTokens = parseEmittedTokens(headers);
  const emittedTokenIds = parseEmittedTokenIds(headers, emittedTokens);
  return {
    frame,
    emittedTokens,
    emittedTokenIds,
    topkLogits: parseTopkLogits(headers),
    witnessReceiptHex,
    witnessDigestHex,
    instanceHex,
    epoch: parseOptionalIntHeader(headers, 'x-tf-witness-epoch'),
    promptTokens: parseOptionalIntHeader(headers, 'x-tf-prompt-tokens'),
    completionTokens: parseOptionalIntHeader(headers, 'x-tf-completion-tokens'),
    stageDraining: stageState === 'draining',
    stageState,
  };
}
