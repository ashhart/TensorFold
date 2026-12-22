import * as http from 'node:http';
import * as https from 'node:https';
import type { LookupFunction } from 'node:net';
import {
  BlockedAddressError,
  TF_ACT_MAX_FRAME_BYTES,
  assertPublicAddress,
  createPinnedLookup,
  isBlockedHost,
  safeHeaders,
  sanitizeErrorMessage,
  stripHostBrackets,
  type LookupFn,
} from '@tensorfold/core';
import type { SwarmPeerDescriptor, SwarmStageState } from './placement.js';
import {
  DEFAULT_SWARM_HOP_PATH,
  StageHopError,
  parseHopResponseHeaders,
  parseStageStateHeader,
  type HopResult,
  type HttpStageTransportOptions,
  type StageHopRequest,
  type StageTransport,
} from './transport-headers.js';

export {
  DEFAULT_SWARM_HOP_PATH,
  StageHopError,
  encodeSwarmHopHeaderJson,
  parseStageStateHeader,
  type HopResult,
  type HttpStageTransportOptions,
  type StageHopErrorCode,
  type StageHopRequest,
  type StageTransport,
} from './transport-headers.js';

function raceWithDeadline<T>(promise: Promise<T>, timeoutMs: number, signal?: AbortSignal): Promise<T> {
  if (signal?.aborted) return Promise.reject(new StageHopError('Aborted', 'Hop request aborted'));
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const finish = (err?: unknown, val?: T): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (signal) signal.removeEventListener('abort', onAbort);
      if (err !== undefined) reject(err);
      else resolve(val!);
    };
    const onAbort = (): void => finish(new StageHopError('Aborted', 'Hop request aborted'));
    const timer = setTimeout(() => finish(new StageHopError('Timeout', `Hop timed out after ${timeoutMs}ms`)), timeoutMs);
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    promise.then((v) => finish(undefined, v), (e) => finish(e));
  });
}

export class HttpStageTransport implements StageTransport {
  private readonly allowPrivateAddresses: boolean;
  private readonly lookup?: LookupFn;
  private readonly maxResponseBytes: number;
  private readonly apiKey?: string;
  private readonly hopPath: string;

  constructor(options: HttpStageTransportOptions = {}) {
    this.allowPrivateAddresses = options.allowPrivateAddresses ?? false;
    this.lookup = options.lookup;
    this.maxResponseBytes = options.maxResponseBytes ?? TF_ACT_MAX_FRAME_BYTES;
    this.apiKey = options.apiKey;
    this.hopPath = options.hopPath ?? DEFAULT_SWARM_HOP_PATH;
    if (!this.hopPath.startsWith('/')) {
      throw new StageHopError('InvalidEndpoint', 'hopPath must start with /');
    }
  }

  async executeHop(
    peer: SwarmPeerDescriptor,
    encodedFrame: Uint8Array,
    timeoutMs: number,
    signal?: AbortSignal,
    request?: StageHopRequest,
  ): Promise<HopResult> {
    if (signal?.aborted) throw new StageHopError('Aborted', 'Hop request aborted');
    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
      throw new StageHopError('Timeout', 'timeoutMs must be positive');
    }
    const deadlineAt = Date.now() + timeoutMs;
    let parsed: URL;
    try {
      parsed = new URL(peer.endpoint);
    } catch {
      throw new StageHopError('InvalidEndpoint', 'Invalid peer endpoint URL');
    }
    if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.username || parsed.password) {
      throw new StageHopError('InvalidEndpoint', 'Endpoint must be http(s) without credentials');
    }
    const hostname = stripHostBrackets(parsed.hostname);
    let pinnedLookup: LookupFunction | undefined;
    if (!this.allowPrivateAddresses) {
      if (isBlockedHost(parsed.hostname)) {
        throw new BlockedAddressError(parsed.hostname, 'Host or literal IP is forbidden');
      }
      const resolved = await raceWithDeadline(
        assertPublicAddress(parsed.hostname, this.lookup),
        timeoutMs,
        signal,
      );
      pinnedLookup = createPinnedLookup(hostname, resolved);
    }

    const remainingMs = Math.max(1, deadlineAt - Date.now());
    if (signal?.aborted) throw new StageHopError('Aborted', 'Hop request aborted');
    const prefix = parsed.pathname.replace(/\/+$/, '');
    const rawHeaders: Record<string, string> = {
      'content-type': 'application/octet-stream',
      accept: 'application/octet-stream',
      'content-length': String(encodedFrame.byteLength),
    };
    if (this.apiKey) rawHeaders.authorization = `Bearer ${this.apiKey}`;
    if (request?.promptTokens !== undefined) {
      if (!Number.isSafeInteger(request.promptTokens) || request.promptTokens < 0) {
        throw new StageHopError('RequestFailed', 'Invalid promptTokens in StageHopRequest');
      }
      rawHeaders['x-tf-prompt-tokens'] = String(request.promptTokens);
    }
    const headers = safeHeaders(rawHeaders);

    const transport = parsed.protocol === 'https:' ? https : http;
    const reqOptions: http.RequestOptions = {
      protocol: parsed.protocol,
      hostname,
      port: parsed.port || undefined,
      path: `${prefix}${this.hopPath}`,
      method: 'POST',
      headers,
      agent: false,
      timeout: remainingMs,
      ...(pinnedLookup ? { lookup: pinnedLookup } : {}),
    };

    return new Promise<HopResult>((resolve, reject) => {
      let settled = false;
      const done = (err?: Error, value?: HopResult): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (signal) signal.removeEventListener('abort', onAbort);
        if (err) reject(err);
        else resolve(value!);
      };

      const req = transport.request(reqOptions, (res) => {
        const status = res.statusCode ?? 0;
        let stageState: SwarmStageState | undefined;
        try {
          stageState = parseStageStateHeader(res.headers);
        } catch (err) {
          res.destroy();
          done(err instanceof Error ? err : new StageHopError('InvalidResponse', 'Invalid x-tf-stage-state header'));
          return;
        }
        if (status >= 300 && status < 400) {
          res.destroy();
          done(new StageHopError('RedirectNotAllowed', `HTTP redirect ${status} rejected`, status));
          return;
        }
        if (status === 503 && stageState === 'draining') {
          res.destroy();
          done(new StageHopError('StageDraining', 'Peer reported STAGE_DRAINING', 503));
          return;
        }
        if (status === 503 && stageState === 'paused') {
          res.destroy();
          done(new StageHopError('StagePaused', 'Peer reported STAGE_PAUSED', 503));
          return;
        }
        if (status === 409) {
          res.destroy();
          done(new StageHopError('CircuitStateEvicted', 'Peer reported circuit KV state evicted; replay from position 0', 409));
          return;
        }
        if (status < 200 || status >= 300) {
          res.destroy();
          done(new StageHopError('HttpError', `Peer returned HTTP ${status}`, status));
          return;
        }
        const contentLen = Number(res.headers['content-length'] ?? '0');
        if (Number.isFinite(contentLen) && contentLen > this.maxResponseBytes) {
          res.destroy();
          done(new StageHopError('ResponseTooLarge', 'Response Content-Length exceeds limit'));
          return;
        }
        const chunks: Buffer[] = [];
        let total = 0;
        res.on('data', (chunk: Buffer | Uint8Array) => {
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          total += buf.byteLength;
          if (total > this.maxResponseBytes) {
            res.destroy();
            done(new StageHopError('ResponseTooLarge', 'Response body exceeds maxResponseBytes'));
            return;
          }
          chunks.push(buf);
        });
        res.on('error', (err) => done(new StageHopError('RequestFailed', sanitizeErrorMessage(err))));
        res.on('end', () => {
          try {
            const body = Buffer.concat(chunks);
            const frame = new Uint8Array(body.buffer, body.byteOffset, body.byteLength);
            done(undefined, parseHopResponseHeaders(res.headers, frame));
          } catch (err) {
            done(err instanceof Error ? err : new StageHopError('InvalidResponse', 'Failed to parse hop response'));
          }
        });
      });

      const onAbort = (): void => {
        const err = new StageHopError('Aborted', 'Hop request aborted');
        req.destroy(err);
        done(err);
      };
      const timer = setTimeout(() => {
        const err = new StageHopError('Timeout', `Hop timed out after ${timeoutMs}ms`);
        req.destroy(err);
        done(err);
      }, remainingMs);
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
      req.on('timeout', () => {
        const err = new StageHopError('Timeout', `Hop timed out after ${timeoutMs}ms`);
        req.destroy(err);
        done(err);
      });
      req.on('error', (err) => {
        done(
          err instanceof StageHopError || err instanceof BlockedAddressError
            ? err
            : new StageHopError('RequestFailed', sanitizeErrorMessage(err)),
        );
      });
      req.write(encodedFrame);
      req.end();
    });
  }
}
