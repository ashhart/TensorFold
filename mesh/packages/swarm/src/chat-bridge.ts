import { randomBytes } from 'node:crypto';
import type * as http from 'node:http';
import {
  TF_ACT_CIRCUIT_ID_BYTES,
  parseJsonStrict,
  sanitizeErrorMessage,
  zeroize,
  type ZeroLogLogger,
} from '@tensorfold/core';
import {
  buildAllowedHostSet,
  extractMediaType,
  isBearerAuthorized,
  isHostAllowed,
  readBoundedRequestBody,
  sendJsonResponse,
  sendJsonResponseAndClose,
} from './http-utils.js';
import { SwarmPipelineCoordinator, SwarmPipelineError } from './pipeline.js';
import { SwarmRouterError } from './router.js';

export interface ChatMessage {
  readonly role: string;
  readonly content: string;
}

export interface EncodedPrompt {
  readonly tokenIds?: readonly number[];
  readonly promptTokens: number;
  readonly initialActivations: Float32Array;
}

export interface SwarmChatBridgeOptions {
  readonly coordinator: SwarmPipelineCoordinator;
  readonly modelId: string;
  readonly encodePrompt: (messages: readonly ChatMessage[], model: string) => EncodedPrompt | Promise<EncodedPrompt>;
  readonly decodeToken?: (tokenId: number) => string;
  readonly path?: string;
  readonly defaultMaxTokens?: number;
  readonly maxAllowedTokens?: number;
  readonly maxBodyBytes?: number;
  readonly allowedHosts?: readonly string[];
  readonly apiKey?: string;
  readonly logger?: ZeroLogLogger;
  readonly nowMs?: () => number;
}

export type SwarmChatBridgeHandler = (req: http.IncomingMessage, res: http.ServerResponse) => Promise<void>;

const DEFAULT_CHAT_PATH = '/v1/chat/completions';
const DEFAULT_MAX_TOKENS = 256;
const DEFAULT_MAX_ALLOWED_TOKENS = 4096;
const DEFAULT_MAX_BODY_BYTES = 1024 * 1024;
const UINT_RE = /^\d+$/;

function parseChatBody(
  raw: unknown,
  defaultModel: string,
  defaultMaxTokens: number,
  maxAllowedTokens: number,
): { model: string; messages: ChatMessage[]; maxTokens: number; stream: boolean } | string {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return 'Request body must be a JSON object';
  const obj = raw as Record<string, unknown>;
  const model = obj.model === undefined ? defaultModel : obj.model;
  if (typeof model !== 'string' || model.length === 0) return 'Invalid model';
  if (model !== defaultModel) return 'Unsupported model';
  if (!Array.isArray(obj.messages) || obj.messages.length === 0) return 'messages must be a non-empty array';
  const messages: ChatMessage[] = [];
  for (const m of obj.messages) {
    if (m === null || typeof m !== 'object' || Array.isArray(m)) return 'Invalid message entry';
    const rec = m as Record<string, unknown>;
    if (typeof rec.role !== 'string' || rec.role.length === 0 || typeof rec.content !== 'string') {
      return 'Each message must include string role and content';
    }
    messages.push({ role: rec.role, content: rec.content });
  }
  const rawMax = obj.max_completion_tokens ?? obj.max_tokens ?? defaultMaxTokens;
  if (typeof rawMax !== 'number' || !Number.isSafeInteger(rawMax) || rawMax < 1 || rawMax > maxAllowedTokens) {
    return `max_tokens must be an integer in 1..${maxAllowedTokens}`;
  }
  const stream = obj.stream ?? false;
  if (typeof stream !== 'boolean') return 'stream must be a boolean';
  return { model, messages, maxTokens: rawMax, stream };
}

function decodeTokenValue(rawToken: string, decodeToken?: (tokenId: number) => string): string {
  if (!decodeToken || !UINT_RE.test(rawToken)) return rawToken;
  const id = Number(rawToken);
  return Number.isSafeInteger(id) ? decodeToken(id) : rawToken;
}

function mapSwarmErrorStatus(err: unknown): { status: number; code: string } {
  if (err instanceof SwarmRouterError && err.code === 'NoEligiblePeer') return { status: 503, code: err.code };
  if (err instanceof SwarmPipelineError) {
    if (err.code === 'NoReplacementPeer' || err.code === 'FailoverBudgetExhausted') return { status: 503, code: err.code };
    if (err.code === 'InvalidRequest') return { status: 400, code: err.code };
    return { status: 502, code: err.code };
  }
  return { status: 500, code: 'InternalError' };
}

function sendErr(res: http.ServerResponse, status: number, message: string, type = 'invalid_request_error', extra?: Record<string, string>): void {
  sendJsonResponse(res, status, { error: { message, type } }, extra);
}

export function createSwarmChatBridge(options: SwarmChatBridgeOptions): SwarmChatBridgeHandler {
  if (typeof options.modelId !== 'string' || options.modelId.length === 0) {
    throw new Error('modelId must be a non-empty string');
  }
  const endpointPath = options.path ?? DEFAULT_CHAT_PATH;
  const defaultMaxTokens = options.defaultMaxTokens ?? DEFAULT_MAX_TOKENS;
  const maxAllowedTokens = options.maxAllowedTokens ?? DEFAULT_MAX_ALLOWED_TOKENS;
  const maxBodyBytes = options.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;
  if (!Number.isSafeInteger(maxAllowedTokens) || maxAllowedTokens < 1) {
    throw new Error('maxAllowedTokens must be a positive safe integer');
  }
  if (!Number.isSafeInteger(defaultMaxTokens) || defaultMaxTokens < 1 || defaultMaxTokens > maxAllowedTokens) {
    throw new Error('defaultMaxTokens must be a safe integer in 1..maxAllowedTokens');
  }
  if (!Number.isSafeInteger(maxBodyBytes) || maxBodyBytes < 1) {
    throw new Error('maxBodyBytes must be a positive safe integer');
  }
  if (options.apiKey !== undefined && (typeof options.apiKey !== 'string' || options.apiKey.length === 0)) {
    throw new Error('apiKey must be a non-empty string when provided');
  }
  const allowedSet = buildAllowedHostSet(options.allowedHosts);
  const nowMsFn = options.nowMs ?? Date.now;

  return async (req, res): Promise<void> => {
    const reqPath = (req.url ?? '').split('?')[0] ?? '';
    if (reqPath !== endpointPath) { sendErr(res, 404, 'Not found'); return; }
    if (req.method !== 'POST') { sendErr(res, 405, 'Method not allowed', 'invalid_request_error', { allow: 'POST' }); return; }
    if (!isHostAllowed(req, allowedSet)) { sendErr(res, 403, 'Forbidden Host header'); return; }
    if (options.apiKey !== undefined && !isBearerAuthorized(req.headers.authorization, options.apiKey)) {
      sendErr(res, 401, 'Unauthorized', 'authentication_error');
      return;
    }
    if (extractMediaType(req.headers['content-type']) !== 'application/json') {
      sendErr(res, 415, 'Content-Type must be application/json');
      return;
    }

    let rawBody: Buffer | null = null;
    let initialActivations: Float32Array | null = null;
    const ac = new AbortController();
    const onClose = (): void => { if (!res.writableEnded) ac.abort(); };
    res.on('close', onClose);
    req.on('aborted', onClose);
    try {
      const bodyOrLimit = await readBoundedRequestBody(req, maxBodyBytes);
      if (bodyOrLimit === 'too_large') {
        sendJsonResponseAndClose(req, res, 413, { error: { message: 'Request body too large', type: 'invalid_request_error' } });
        return;
      }
      rawBody = bodyOrLimit;
      let parsedJson: unknown;
      try { parsedJson = parseJsonStrict(rawBody); } catch { sendErr(res, 400, 'Invalid JSON request body'); return; }
      const parsed = parseChatBody(parsedJson, options.modelId, defaultMaxTokens, maxAllowedTokens);
      if (typeof parsed === 'string') { sendErr(res, 400, parsed); return; }

      const encoded = await options.encodePrompt(parsed.messages, parsed.model);
      initialActivations = encoded.initialActivations;
      const circuitId = new Uint8Array(randomBytes(TF_ACT_CIRCUIT_ID_BYTES));
      const circuitIdHex = Buffer.from(circuitId).toString('hex');
      const completionId = `chatcmpl-${circuitIdHex}`;
      const created = Math.floor(nowMsFn() / 1000);
      const stageHeader = String(options.coordinator.stageCount);

      if (parsed.stream) {
        let sseStarted = false;
        const startSse = (): void => {
          if (sseStarted) return;
          sseStarted = true;
          res.writeHead(200, {
            'content-type': 'text/event-stream; charset=utf-8',
            'cache-control': 'no-cache, no-transform',
            'x-tensorfold-swarm-stages': stageHeader,
            'x-tensorfold-swarm-circuit': circuitIdHex,
          });
          const headChunk = {
            id: completionId, object: 'chat.completion.chunk', created, model: parsed.model,
            choices: [{ index: 0, delta: { role: 'assistant', content: '' }, finish_reason: null }],
          };
          res.write(`data: ${JSON.stringify(headChunk)}\n\n`);
        };
        const result = await options.coordinator.execute({
          circuitId, initialActivations: encoded.initialActivations, promptTokens: encoded.promptTokens,
          maxTokens: parsed.maxTokens, signal: ac.signal,
          onToken: (rawTok) => {
            startSse();
            const chunk = {
              id: completionId, object: 'chat.completion.chunk', created, model: parsed.model,
              choices: [{ index: 0, delta: { content: decodeTokenValue(rawTok, options.decodeToken) }, finish_reason: null }],
            };
            res.write(`data: ${JSON.stringify(chunk)}\n\n`);
          },
        });
        startSse();
        const endChunk = {
          id: completionId, object: 'chat.completion.chunk', created, model: parsed.model,
          choices: [{ index: 0, delta: {}, finish_reason: result.tokens.length >= parsed.maxTokens ? 'length' : 'stop' }],
        };
        res.write(`data: ${JSON.stringify(endChunk)}\n\ndata: [DONE]\n\n`);
        res.end();
        options.logger?.info('swarm_chat_complete', {
          model: parsed.model, stream: true, stages: result.activePeerIdsByStage.length,
          promptTokens: encoded.promptTokens, completionTokens: result.tokens.length,
          wavesExecuted: result.wavesExecuted, failovers: result.failovers.length,
        });
        return;
      }

      const result = await options.coordinator.execute({
        circuitId, initialActivations: encoded.initialActivations, promptTokens: encoded.promptTokens,
        maxTokens: parsed.maxTokens, signal: ac.signal,
      });
      const text = result.tokens.map((t) => decodeTokenValue(t, options.decodeToken)).join('');
      sendJsonResponse(res, 200, {
        id: completionId, object: 'chat.completion', created, model: parsed.model,
        choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: result.tokens.length >= parsed.maxTokens ? 'length' : 'stop' }],
        usage: { prompt_tokens: encoded.promptTokens, completion_tokens: result.tokens.length, total_tokens: encoded.promptTokens + result.tokens.length },
      }, {
        'x-tensorfold-swarm-stages': String(result.activePeerIdsByStage.length),
        'x-tensorfold-swarm-circuit': result.circuitIdHex,
      });
      options.logger?.info('swarm_chat_complete', {
        model: parsed.model, stream: false, stages: result.activePeerIdsByStage.length,
        promptTokens: encoded.promptTokens, completionTokens: result.tokens.length,
        wavesExecuted: result.wavesExecuted, failovers: result.failovers.length,
      });
    } catch (err) {
      const { status, code } = mapSwarmErrorStatus(err);
      options.logger?.warn('swarm_chat_failed', { status, code, error: err });
      if (!res.headersSent) {
        sendJsonResponse(res, status, { error: { message: sanitizeErrorMessage(err), type: 'swarm_error', code } });
      } else if (!res.writableEnded) {
        res.write(`event: error\ndata: ${JSON.stringify({ error: { code, message: sanitizeErrorMessage(err) } })}\n\n`);
        res.end();
      }
    } finally {
      res.removeListener('close', onClose);
      req.removeListener('aborted', onClose);
      if (rawBody) zeroize(rawBody);
      if (initialActivations) zeroize(initialActivations);
    }
  };
}
