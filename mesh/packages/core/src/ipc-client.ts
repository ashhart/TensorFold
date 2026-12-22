import * as http from 'node:http';
import * as https from 'node:https';
import { BlockedAddressError, createGuardedLookup, isBlockedHost, type LookupFn } from './address-guard.js';
import { parseCapabilities, type TensorFoldCapabilities } from './capabilities.js';
import type { EngineE2eKeyAnnouncement } from './e2e-v4.js';
import {
  EngineIpcError,
  consumeSseStream,
  createRequestDeadline,
  drainBoundedErrorBody,
  parseJsonSafe,
  readBoundedBody,
  verifyOwnerOnlySocket,
  type ChatCompletionStreamChunk,
  type ChatCompletionStreamResult,
  type RequestDeadline,
} from './ipc-sse.js';
import { stripHostBrackets } from './net-utils.js';
import { safeHeaders, sanitizeErrorMessage } from './zero-log.js';

export {
  EngineIpcError,
  verifyOwnerOnlySocket,
  type ChatCompletionStreamChunk,
  type ChatCompletionStreamResult,
  type EngineIpcErrorCode,
} from './ipc-sse.js';

export interface TensorFoldEngineClientOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowPrivateAddresses?: boolean;
  readonly apiKey?: string;
  readonly timeoutMs?: number;
  readonly maxResponseBytes?: number;
  readonly maxStreamBytes?: number;
  readonly lookup?: LookupFn;
}

const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024;
const DEFAULT_MAX_STREAM_BYTES = 32 * 1024 * 1024;
const MAX_ERROR_BODY_BYTES = 4_096;

export class TensorFoldEngineClient {
  private readonly socketPath?: string;
  private readonly baseUrl?: URL;
  private readonly allowPrivateAddresses: boolean;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private readonly maxResponseBytes: number;
  private readonly maxStreamBytes: number;
  private readonly lookup?: LookupFn;

  constructor(options: TensorFoldEngineClientOptions) {
    const hasSocket = typeof options.socketPath === 'string' && options.socketPath.length > 0;
    const hasUrl = typeof options.baseUrl === 'string' && options.baseUrl.length > 0;
    if (hasSocket === hasUrl) {
      throw new EngineIpcError('InvalidConfig', 'Specify exactly one of socketPath or baseUrl');
    }
    if (hasUrl) {
      let parsed: URL;
      try { parsed = new URL(options.baseUrl!); } catch {
        throw new EngineIpcError('InvalidConfig', 'Invalid baseUrl');
      }
      if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.username || parsed.password) {
        throw new EngineIpcError('InvalidConfig', 'baseUrl must be http(s) without credentials');
      }
      this.baseUrl = parsed;
    } else {
      this.socketPath = options.socketPath;
    }
    this.allowPrivateAddresses = options.allowPrivateAddresses ?? false;
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    if (!Number.isFinite(this.timeoutMs) || this.timeoutMs <= 0) {
      throw new EngineIpcError('InvalidConfig', 'timeoutMs must be a positive finite number');
    }
    this.maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
    this.maxStreamBytes = options.maxStreamBytes ?? DEFAULT_MAX_STREAM_BYTES;
    this.lookup = options.lookup;
  }

  private buildHeaders(extra?: Record<string, string>): Record<string, string> {
    const raw: Record<string, string> = { accept: 'application/json', ...extra };
    if (this.apiKey) raw.authorization = `Bearer ${this.apiKey}`;
    return safeHeaders(raw);
  }

  private resolvePath(endpointPath: string): string {
    if (!this.baseUrl) return endpointPath;
    const prefix = this.baseUrl.pathname.replace(/\/+$/, '');
    return `${prefix}${endpointPath}`;
  }

  private async openRequest(
    method: 'GET' | 'POST',
    endpointPath: string,
    headers: Record<string, string>,
    body: string | undefined,
    deadline: RequestDeadline,
  ): Promise<http.IncomingMessage> {
    if (deadline.signal.aborted) throw deadline.abortError();
    let reqOptions: http.RequestOptions;
    let transport: typeof http | typeof https = http;
    if (this.socketPath) {
      await verifyOwnerOnlySocket(this.socketPath);
      if (deadline.signal.aborted) throw deadline.abortError();
      reqOptions = { socketPath: this.socketPath, path: endpointPath, method, headers, agent: false };
    } else {
      const target = this.baseUrl!;
      if (!this.allowPrivateAddresses && isBlockedHost(target.hostname)) {
        throw new BlockedAddressError(target.hostname, 'Host or literal IP is forbidden');
      }
      transport = target.protocol === 'https:' ? https : http;
      reqOptions = {
        protocol: target.protocol,
        hostname: stripHostBrackets(target.hostname),
        port: target.port || undefined,
        path: this.resolvePath(endpointPath),
        method,
        headers,
        agent: false,
        ...(this.allowPrivateAddresses ? {} : { lookup: createGuardedLookup(this.lookup) }),
      };
    }
    return new Promise<http.IncomingMessage>((resolve, reject) => {
      const req = transport.request(reqOptions, (res) => {
        deadline.signal.removeEventListener('abort', onAbort);
        const status = res.statusCode ?? 0;
        if (status >= 300 && status < 400) {
          res.destroy();
          reject(new EngineIpcError('RedirectNotAllowed', `HTTP redirect ${status} rejected`, status));
          return;
        }
        resolve(res);
      });
      const onAbort = (): void => { req.destroy(deadline.abortError()); };
      deadline.signal.addEventListener('abort', onAbort, { once: true });
      req.on('error', (err) => {
        deadline.signal.removeEventListener('abort', onAbort);
        const outErr = err instanceof EngineIpcError || err instanceof BlockedAddressError
          ? err
          : new EngineIpcError('RequestFailed', sanitizeErrorMessage(err));
        reject(outErr);
      });
      req.on('close', () => { deadline.signal.removeEventListener('abort', onAbort); });
      if (body !== undefined) req.write(body);
      req.end();
    });
  }

  private mapRequestError(err: unknown, deadline: RequestDeadline, signal?: AbortSignal): never {
    if (deadline.didTimeout()) throw deadline.abortError();
    if (signal?.aborted) throw new EngineIpcError('Aborted', 'Request aborted');
    if (err instanceof EngineIpcError || err instanceof BlockedAddressError) throw err;
    throw new EngineIpcError('RequestFailed', sanitizeErrorMessage(err));
  }

  private async requestJson(endpointPath: string, signal?: AbortSignal): Promise<unknown> {
    const deadline = createRequestDeadline(this.timeoutMs, signal);
    let res: http.IncomingMessage | undefined;
    const onAbort = (): void => { res?.destroy(deadline.abortError()); };
    deadline.signal.addEventListener('abort', onAbort, { once: true });
    try {
      res = await this.openRequest('GET', endpointPath, this.buildHeaders(), undefined, deadline);
      if (deadline.signal.aborted) throw deadline.abortError();
      const status = res.statusCode ?? 0;
      if (status < 200 || status >= 300) {
        await drainBoundedErrorBody(res, MAX_ERROR_BODY_BYTES);
        if (deadline.didTimeout()) throw deadline.abortError();
        throw new EngineIpcError('HttpError', `Engine returned HTTP ${status}`, status);
      }
      const body = await readBoundedBody(res, this.maxResponseBytes);
      if (deadline.signal.aborted) throw deadline.abortError();
      return parseJsonSafe(body.toString('utf8'));
    } catch (err) {
      res?.destroy();
      this.mapRequestError(err, deadline, signal);
    } finally {
      deadline.signal.removeEventListener('abort', onAbort);
      deadline.cleanup();
    }
  }

  async getCapabilities(signal?: AbortSignal): Promise<TensorFoldCapabilities> {
    return parseCapabilities(await this.requestJson('/v1/capabilities', signal));
  }

  async getExecutionWitness(signal?: AbortSignal): Promise<Record<string, unknown>> {
    const raw = await this.requestJson('/v1/execution/witness', signal);
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new EngineIpcError('InvalidJson', 'Witness response must be a JSON object');
    }
    return raw as Record<string, unknown>;
  }

  async getE2eKey(signal?: AbortSignal): Promise<EngineE2eKeyAnnouncement> {
    const raw = await this.requestJson('/v1/e2e/key', signal);
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new EngineIpcError('InvalidJson', 'E2E key response must be a JSON object');
    }
    return raw as EngineE2eKeyAnnouncement;
  }

  async streamChatCompletion(
    body: Record<string, unknown>,
    onChunk: (chunk: ChatCompletionStreamChunk) => void | Promise<void>,
    signal?: AbortSignal,
  ): Promise<ChatCompletionStreamResult> {
    const payload = JSON.stringify({ ...body, stream: true });
    const headers = this.buildHeaders({
      'content-type': 'application/json',
      accept: 'text/event-stream',
      'content-length': String(Buffer.byteLength(payload, 'utf8')),
    });
    const deadline = createRequestDeadline(this.timeoutMs, signal);
    let res: http.IncomingMessage | undefined;
    try {
      res = await this.openRequest('POST', '/v1/chat/completions', headers, payload, deadline);
      const status = res.statusCode ?? 0;
      if (status < 200 || status >= 300) {
        res.destroy();
        throw new EngineIpcError('HttpError', `Engine stream returned HTTP ${status}`, status);
      }
      return await consumeSseStream(res, this.maxStreamBytes, onChunk, deadline.signal);
    } catch (err) {
      res?.destroy();
      this.mapRequestError(err, deadline, signal);
    } finally {
      deadline.cleanup();
    }
  }
}
