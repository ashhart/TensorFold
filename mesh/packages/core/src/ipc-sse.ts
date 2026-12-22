import { lstat } from 'node:fs/promises';
import type * as http from 'node:http';
import { dirname } from 'node:path';
import { isForbiddenKey } from './json-strict.js';
import { sanitizeErrorMessage } from './zero-log.js';

export type EngineIpcErrorCode =
  | 'InvalidConfig'
  | 'NotASocket'
  | 'InsecureSocketPermissions'
  | 'SocketOwnerMismatch'
  | 'RedirectNotAllowed'
  | 'ResponseTooLarge'
  | 'HttpError'
  | 'InvalidJson'
  | 'RequestFailed'
  | 'Aborted';

export class EngineIpcError extends Error {
  readonly code: EngineIpcErrorCode;
  readonly statusCode?: number;
  constructor(code: EngineIpcErrorCode, message: string, statusCode?: number) {
    super(message);
    this.name = 'EngineIpcError';
    this.code = code;
    this.statusCode = statusCode;
  }
}

export type ChatCompletionStreamChunk = Record<string, unknown>;

export interface ChatCompletionStreamResult {
  readonly chunks: number;
  readonly done: boolean;
}

const MAX_SSE_LINE_BYTES = 1024 * 1024;

export function parseJsonSafe(raw: string): unknown {
  try {
    return JSON.parse(raw, (key, value: unknown) => {
      if (isForbiddenKey(key)) return undefined;
      return value;
    });
  } catch {
    throw new EngineIpcError('InvalidJson', 'Invalid JSON response from TensorFold engine');
  }
}

export async function verifyOwnerOnlySocket(socketPath: string): Promise<void> {
  const uid = typeof process.getuid === 'function' ? process.getuid() : undefined;
  let parentStat;
  try {
    parentStat = await lstat(dirname(socketPath));
  } catch (err) {
    throw new EngineIpcError('NotASocket', `Cannot stat Unix socket parent directory: ${sanitizeErrorMessage(err)}`);
  }
  if (!parentStat.isDirectory()) {
    throw new EngineIpcError('NotASocket', 'Unix socket parent must be a real directory (symlinks forbidden)');
  }
  if (uid !== undefined && parentStat.uid !== uid) {
    throw new EngineIpcError('SocketOwnerMismatch', 'Unix socket parent directory owner UID does not match current process');
  }
  if ((parentStat.mode & 0o022) !== 0) {
    throw new EngineIpcError(
      'InsecureSocketPermissions',
      'Unix socket parent directory must not be group- or world-writable',
    );
  }
  let st;
  try {
    st = await lstat(socketPath);
  } catch (err) {
    throw new EngineIpcError('NotASocket', `Cannot stat Unix socket: ${sanitizeErrorMessage(err)}`);
  }
  if (!st.isSocket()) {
    throw new EngineIpcError('NotASocket', 'IPC path is not a Unix domain socket');
  }
  if ((st.mode & 0o077) !== 0) {
    throw new EngineIpcError(
      'InsecureSocketPermissions',
      `Unix socket permissions 0${(st.mode & 0o777).toString(8)} must be owner-only (0600)`,
    );
  }
  if (uid !== undefined && st.uid !== uid) {
    throw new EngineIpcError('SocketOwnerMismatch', 'Unix socket owner UID does not match current process');
  }
}

export interface RequestDeadline {
  readonly signal: AbortSignal;
  readonly didTimeout: () => boolean;
  readonly abortError: () => EngineIpcError;
  readonly cleanup: () => void;
}

export function createRequestDeadline(timeoutMs: number, externalSignal?: AbortSignal): RequestDeadline {
  const ac = new AbortController();
  let timedOut = false;
  const onExternalAbort = (): void => { ac.abort(); };
  if (externalSignal) {
    if (externalSignal.aborted) ac.abort();
    else externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }
  const timer = setTimeout(() => { timedOut = true; ac.abort(); }, timeoutMs);
  timer.unref?.();
  return {
    signal: ac.signal,
    didTimeout: () => timedOut,
    abortError: () =>
      timedOut
        ? new EngineIpcError('RequestFailed', 'Engine IPC request timed out')
        : new EngineIpcError('Aborted', 'Request aborted'),
    cleanup: () => {
      clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
    },
  };
}

export async function drainBoundedErrorBody(res: http.IncomingMessage, maxBytes: number): Promise<void> {
  let read = 0;
  try {
    for await (const chunk of res) {
      read += Buffer.isBuffer(chunk) ? chunk.byteLength : Buffer.byteLength(String(chunk));
      if (read >= maxBytes) {
        res.destroy();
        break;
      }
    }
  } catch {
    res.destroy();
  }
}

export async function readBoundedBody(res: http.IncomingMessage, maxBytes: number): Promise<Buffer> {
  const contentLength = Number(res.headers['content-length'] ?? '0');
  if (Number.isFinite(contentLength) && contentLength > maxBytes) {
    res.destroy();
    throw new EngineIpcError('ResponseTooLarge', 'Response Content-Length exceeds limit');
  }
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of res) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.byteLength;
    if (total > maxBytes) {
      res.destroy();
      throw new EngineIpcError('ResponseTooLarge', 'Response body exceeds maxResponseBytes');
    }
    chunks.push(buf);
  }
  return Buffer.concat(chunks);
}

export async function consumeSseStream(
  res: http.IncomingMessage,
  maxStreamBytes: number,
  onChunk: (chunk: ChatCompletionStreamChunk) => void | Promise<void>,
  signal?: AbortSignal,
): Promise<ChatCompletionStreamResult> {
  if (signal?.aborted) {
    res.destroy();
    throw new EngineIpcError('Aborted', 'Request aborted');
  }
  const decoder = new TextDecoder('utf-8');
  let pending = '';
  let totalBytes = 0;
  let chunks = 0;
  let done = false;
  const handleLine = async (rawLine: string): Promise<void> => {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    if (line.length === 0 || line.startsWith(':') || !line.startsWith('data:')) return;
    const data = line.slice(5).trim();
    if (data === '[DONE]') { done = true; return; }
    const parsed = parseJsonSafe(data);
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new EngineIpcError('InvalidJson', 'SSE chunk must be a JSON object');
    }
    chunks += 1;
    await onChunk(parsed as ChatCompletionStreamChunk);
  };
  const onAbort = (): void => { res.destroy(new EngineIpcError('Aborted', 'Request aborted')); };
  if (signal) signal.addEventListener('abort', onAbort, { once: true });
  try {
    for await (const rawChunk of res) {
      if (signal?.aborted) throw new EngineIpcError('Aborted', 'Request aborted');
      const buf = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk);
      totalBytes += buf.byteLength;
      if (totalBytes > maxStreamBytes) {
        res.destroy();
        throw new EngineIpcError('ResponseTooLarge', 'SSE stream exceeds maxStreamBytes');
      }
      pending += decoder.decode(buf, { stream: true });
      let start = 0;
      let nl = pending.indexOf('\n', start);
      while (nl !== -1) {
        if (nl - start > MAX_SSE_LINE_BYTES) {
          res.destroy();
          throw new EngineIpcError('ResponseTooLarge', 'SSE line exceeds maximum buffer size');
        }
        const line = pending.slice(start, nl);
        start = nl + 1;
        if (Buffer.byteLength(line, 'utf8') > MAX_SSE_LINE_BYTES) {
          res.destroy();
          throw new EngineIpcError('ResponseTooLarge', 'SSE line exceeds maximum buffer size');
        }
        await handleLine(line);
        if (done) { res.destroy(); return { chunks, done }; }
        nl = pending.indexOf('\n', start);
      }
      if (start > 0) pending = pending.slice(start);
      if (Buffer.byteLength(pending, 'utf8') > MAX_SSE_LINE_BYTES) {
        res.destroy();
        throw new EngineIpcError('ResponseTooLarge', 'SSE line exceeds maximum buffer size');
      }
    }
    const tail = pending + decoder.decode();
    if (Buffer.byteLength(tail, 'utf8') > MAX_SSE_LINE_BYTES) {
      throw new EngineIpcError('ResponseTooLarge', 'SSE line exceeds maximum buffer size');
    }
    if (tail.length > 0 && !done) await handleLine(tail);
    return { chunks, done };
  } catch (err) {
    if (signal?.aborted) throw new EngineIpcError('Aborted', 'Request aborted');
    if (err instanceof EngineIpcError) throw err;
    throw new EngineIpcError('RequestFailed', sanitizeErrorMessage(err));
  } finally {
    if (signal) signal.removeEventListener('abort', onAbort);
  }
}
