import type { KeyObject } from 'node:crypto';
import type * as http from 'node:http';
import {
  TF_ACT_DIGEST_OFFSET, TF_ACT_HEADER_BYTES, TF_ACT_MAX_FRAME_BYTES, ZERO_TOPK_HEX,
  decodeActivationFrame, dequantizeFramePayload, hashEmittedTokens, hashTopkLogits, signWitnessReceipt, zeroize,
  type ActivationFrame, type LogitEntry, type WitnessKeyPair,
} from '@tensorfold/core';
import {
  buildAllowedHostSet, extractMediaType, isBearerAuthorized, isHostAllowed,
  readBoundedRequestBody, sendJsonResponse, sendJsonResponseAndClose,
} from './http-utils.js';
import type { SwarmStageState } from './placement.js';
import { encodeTensorToFrame } from './pipeline-failover.js';
import { ComputeWindowScheduler, evaluateComputeWindows, type ComputeWindowRule } from './scheduler.js';
import {
  DEFAULT_SWARM_HOP_PATH, encodeSwarmHopHeaderJson, parseOptionalIntHeader, validateEmittedTokenIds,
} from './transport-headers.js';

export interface SwarmStageExecutionInput {
  readonly frame: ActivationFrame;
  readonly activations: Float32Array;
  readonly stageIndex: number;
  readonly circuitIdHex: string;
  readonly promptTokens?: number;
}

export interface SwarmStageExecutionOutput {
  readonly activations: Float32Array;
  readonly emittedTokens?: readonly string[];
  readonly emittedTokenIds?: readonly number[];
  readonly topkLogits?: readonly LogitEntry[];
  readonly promptTokens?: number;
  readonly completionTokens?: number;
}

export type SwarmStageExecutor = (
  input: SwarmStageExecutionInput,
) => SwarmStageExecutionOutput | Promise<SwarmStageExecutionOutput>;

export interface SwarmHopWitnessConfig {
  readonly signer: WitnessKeyPair | KeyObject;
  readonly witnessDigestHex: string;
  readonly instanceHex: string;
  readonly epoch: number | (() => number);
}

export interface SwarmHopHandlerOptions {
  readonly stageIndex: number;
  readonly executor: SwarmStageExecutor;
  readonly path?: string;
  readonly allowedHosts?: readonly string[];
  readonly apiKey?: string;
  readonly maxFrameBytes?: number;
  readonly circuitTtlMs?: number;
  readonly stageState?: SwarmStageState | (() => SwarmStageState);
  readonly scheduler?: ComputeWindowScheduler | readonly ComputeWindowRule[];
  readonly rejectDrainingInFlight?: boolean;
  readonly witness?: SwarmHopWitnessConfig;
  readonly nowMs?: () => number;
}

export type SwarmHopRouteHandler = (req: http.IncomingMessage, res: http.ServerResponse) => Promise<void>;

export interface ReferenceStageExecutorOptions {
  readonly stageGain?: number;
  readonly isFinalStage?: boolean;
  readonly tokenPrefix?: string;
  readonly emitTokenIds?: boolean;
}

const MAX_TRACKED_CIRCUITS = 1024;
const DEFAULT_CIRCUIT_TTL_MS = 300_000;

function resolveLiveStageState(options: SwarmHopHandlerOptions, nowMs: number): SwarmStageState {
  if (options.scheduler) {
    const date = new Date(nowMs);
    return options.scheduler instanceof ComputeWindowScheduler
      ? options.scheduler.currentStageState(date)
      : evaluateComputeWindows(options.scheduler, date).stageState;
  }
  if (typeof options.stageState === 'function') return options.stageState();
  return options.stageState ?? 'active';
}

export function createReferenceStageExecutor(options: ReferenceStageExecutorOptions = {}): SwarmStageExecutor {
  const isFinal = options.isFinalStage ?? false;
  const prefix = options.tokenPrefix ?? 'tok_';
  const emitTokenIds = options.emitTokenIds ?? false;
  return ({ frame, activations, stageIndex }) => {
    const gain = options.stageGain ?? 1 + (stageIndex + 1) * 0.05;
    const out = new Float32Array(activations.length);
    for (let i = 0; i < activations.length; i++) out[i] = Math.fround(activations[i]! * gain);
    if (!isFinal) return { activations: out };
    const emittedTokens = Array.from({ length: frame.seqLen }, (_, i) =>
      emitTokenIds ? String(frame.posOffset + i) : `${prefix}${frame.posOffset + i}`,
    );
    const seed = out.length > 0 ? out[0]! : 0;
    const topkLogits: LogitEntry[] = [
      { tokenId: 101, logit: Math.fround(5.0 + seed) },
      { tokenId: 202, logit: Math.fround(2.0 - seed * 0.25) },
    ];
    return { activations: out, emittedTokens, topkLogits };
  };
}

export function createSwarmHopHandler(options: SwarmHopHandlerOptions): SwarmHopRouteHandler {
  if (!Number.isSafeInteger(options.stageIndex) || options.stageIndex < 0) throw new Error('stageIndex must be a non-negative safe integer');
  const maxFrameBytes = options.maxFrameBytes ?? TF_ACT_MAX_FRAME_BYTES;
  if (!Number.isSafeInteger(maxFrameBytes) || maxFrameBytes < TF_ACT_HEADER_BYTES || maxFrameBytes > TF_ACT_MAX_FRAME_BYTES) {
    throw new Error(`maxFrameBytes must be a safe integer in ${TF_ACT_HEADER_BYTES}..${TF_ACT_MAX_FRAME_BYTES}`);
  }
  const circuitTtlMs = options.circuitTtlMs ?? DEFAULT_CIRCUIT_TTL_MS;
  if (!Number.isSafeInteger(circuitTtlMs) || circuitTtlMs < 1) throw new Error('circuitTtlMs must be a positive safe integer');
  if (options.apiKey !== undefined && (typeof options.apiKey !== 'string' || options.apiKey.length === 0)) {
    throw new Error('apiKey must be a non-empty string when provided');
  }
  const hopPath = options.path ?? DEFAULT_SWARM_HOP_PATH;
  const allowedSet = buildAllowedHostSet(options.allowedHosts);
  const nowMsFn = options.nowMs ?? Date.now;
  const circuitPromptTokens = new Map<string, { promptTokens: number; expiresAtMs: number }>();
  const pruneExpiredCircuits = (now: number): void => {
    for (const [k, v] of circuitPromptTokens) if (now >= v.expiresAtMs) circuitPromptTokens.delete(k);
  };

  return async (req, res): Promise<void> => {
    const reqPath = (req.url ?? '').split('?')[0] ?? '';
    if (reqPath !== hopPath) { sendJsonResponse(res, 404, { error: 'Not found' }); return; }
    if (req.method !== 'POST') { sendJsonResponse(res, 405, { error: 'Method not allowed' }, { allow: 'POST' }); return; }
    if (!isHostAllowed(req, allowedSet)) { sendJsonResponse(res, 403, { error: 'Forbidden Host header' }); return; }
    if (options.apiKey !== undefined && !isBearerAuthorized(req.headers.authorization, options.apiKey)) {
      sendJsonResponse(res, 401, { error: 'Unauthorized' }); return;
    }
    if (resolveLiveStageState(options, nowMsFn()) === 'paused') {
      sendJsonResponse(res, 503, { error: 'Stage paused' }, { 'x-tf-stage-state': 'paused' }); return;
    }
    if (extractMediaType(req.headers['content-type']) !== 'application/octet-stream') {
      sendJsonResponse(res, 415, { error: 'Content-Type must be application/octet-stream' }); return;
    }

    let rawBody: Buffer | null = null;
    let decoded: ActivationFrame | null = null;
    let inputActivations: Float32Array | null = null;
    let outputActivations: Float32Array | null = null;
    let outFrame: Uint8Array | null = null;
    try {
      const readRes = await readBoundedRequestBody(req, maxFrameBytes);
      if (readRes === 'too_large') { sendJsonResponseAndClose(req, res, 413, { error: 'TF-ACT frame exceeds maximum size' }); return; }
      rawBody = readRes;
      try { decoded = decodeActivationFrame(new Uint8Array(rawBody.buffer, rawBody.byteOffset, rawBody.byteLength)); } catch {
        sendJsonResponse(res, 400, { error: 'Invalid TF-ACT/v1 frame' }); return;
      }
      const liveNowMs = nowMsFn();
      const liveState = resolveLiveStageState(options, liveNowMs);
      if (liveState === 'paused') {
        sendJsonResponse(res, 503, { error: 'Stage paused' }, { 'x-tf-stage-state': 'paused' }); return;
      }
      if (decoded.stageTo !== options.stageIndex) { sendJsonResponse(res, 400, { error: 'TF-ACT frame stage mismatch' }); return; }
      let headerPromptTokens: number | undefined;
      try { headerPromptTokens = parseOptionalIntHeader(req.headers, 'x-tf-prompt-tokens'); } catch {
        sendJsonResponse(res, 400, { error: 'Invalid x-tf-prompt-tokens header' }); return;
      }
      if (headerPromptTokens !== undefined && headerPromptTokens < 1) {
        sendJsonResponse(res, 400, { error: 'Invalid x-tf-prompt-tokens header' }); return;
      }
      pruneExpiredCircuits(liveNowMs);
      const circuitIdHex = Buffer.from(decoded.circuitId).toString('hex');
      const existingCircuit = circuitPromptTokens.get(circuitIdHex);
      const isKnownCircuit = existingCircuit !== undefined;
      if (liveState === 'draining' && (options.rejectDrainingInFlight || decoded.posOffset === 0 || !isKnownCircuit)) {
        sendJsonResponse(res, 503, { error: 'Stage draining' }, { 'x-tf-stage-state': 'draining' }); return;
      }
      if (decoded.posOffset > 0 && !isKnownCircuit) {
        sendJsonResponse(res, 409, {
          error: { code: 'circuit_state_evicted', message: 'Circuit KV state evicted; replay from position 0' },
        }, { 'x-tf-stage-state': liveState });
        return;
      }
      let trackedPromptTokens: number;
      if (decoded.posOffset === 0) {
        if (headerPromptTokens !== undefined && headerPromptTokens < decoded.seqLen) {
          sendJsonResponse(res, 400, { error: 'x-tf-prompt-tokens smaller than initial frame seqLen' }); return;
        }
        trackedPromptTokens = headerPromptTokens ?? decoded.seqLen;
      } else {
        if (headerPromptTokens !== undefined && headerPromptTokens !== existingCircuit!.promptTokens) {
          sendJsonResponse(res, 400, { error: 'x-tf-prompt-tokens does not match circuit state' }); return;
        }
        trackedPromptTokens = existingCircuit!.promptTokens;
      }
      if (isKnownCircuit) circuitPromptTokens.delete(circuitIdHex);
      else if (circuitPromptTokens.size >= MAX_TRACKED_CIRCUITS) {
        const oldestKey = circuitPromptTokens.keys().next().value;
        if (oldestKey !== undefined) circuitPromptTokens.delete(oldestKey);
      }
      circuitPromptTokens.set(circuitIdHex, { promptTokens: trackedPromptTokens, expiresAtMs: liveNowMs + circuitTtlMs });

      inputActivations = dequantizeFramePayload(decoded);
      const output = await options.executor({
        frame: decoded, activations: inputActivations, stageIndex: options.stageIndex,
        circuitIdHex, promptTokens: trackedPromptTokens,
      });
      outputActivations = output.activations;
      outFrame = encodeTensorToFrame({
        circuitId: decoded.circuitId, stageFrom: options.stageIndex, stageTo: options.stageIndex + 1,
        posOffset: decoded.posOffset, seqLen: decoded.seqLen, dModel: decoded.dModel,
        dtype: decoded.dtype, activations: output.activations, treeMask: decoded.treeMask,
      });
      const promptTokens = output.promptTokens ?? trackedPromptTokens;
      const completionTokens = output.completionTokens ?? output.emittedTokens?.length ?? 0;
      const headers: Record<string, string> = {
        'content-type': 'application/octet-stream', 'content-length': String(outFrame.byteLength),
        'cache-control': 'no-store', 'x-tf-stage-state': liveState,
        'x-tf-prompt-tokens': String(promptTokens), 'x-tf-completion-tokens': String(completionTokens),
      };
      if (output.emittedTokens !== undefined) headers['x-tf-emitted-tokens'] = encodeSwarmHopHeaderJson(output.emittedTokens);
      const validTokenIds = output.emittedTokenIds !== undefined ? validateEmittedTokenIds(output.emittedTokens, output.emittedTokenIds) : undefined;
      if (validTokenIds !== undefined) headers['x-tf-emitted-token-ids'] = encodeSwarmHopHeaderJson(validTokenIds);
      if (output.topkLogits !== undefined) headers['x-tf-topk-logits'] = encodeSwarmHopHeaderJson(output.topkLogits);
      if (options.witness) {
        const epoch = typeof options.witness.epoch === 'function' ? options.witness.epoch() : options.witness.epoch;
        const bindingHex = Buffer.from(outFrame.subarray(TF_ACT_DIGEST_OFFSET, TF_ACT_HEADER_BYTES)).toString('hex');
        const topkLogitSha256 =
          output.topkLogits && output.topkLogits.length > 0 ? hashTopkLogits([output.topkLogits]) : ZERO_TOPK_HEX;
        const emittedTokensSha256 =
          output.emittedTokens !== undefined ? hashEmittedTokens(output.emittedTokens, validTokenIds) : undefined;
        headers['x-tf-witness-receipt'] = signWitnessReceipt(options.witness.signer, {
          witnessHex: options.witness.witnessDigestHex, bindingHex, promptTokens, completionTokens,
          topkLogitSha256, instanceHex: options.witness.instanceHex, epoch,
          ...(emittedTokensSha256 !== undefined ? { emittedTokensSha256 } : {}),
        });
        headers['x-tf-witness-digest'] = options.witness.witnessDigestHex;
        headers['x-tf-witness-instance'] = options.witness.instanceHex;
        headers['x-tf-witness-epoch'] = String(epoch);
      }
      const wireBuf = Buffer.from(outFrame);
      res.once('close', () => zeroize(wireBuf));
      res.writeHead(200, headers);
      res.end(wireBuf, () => zeroize(wireBuf));
    } catch {
      if (!res.headersSent) sendJsonResponse(res, 500, { error: 'Stage execution failed' });
    } finally {
      if (rawBody) zeroize(rawBody);
      if (decoded) zeroize(decoded.payload);
      if (inputActivations) zeroize(inputActivations);
      if (outputActivations) zeroize(outputActivations);
      if (outFrame) zeroize(outFrame);
    }
  };
}
