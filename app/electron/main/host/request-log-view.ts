// Read-only view of TENSORFOLD_REQUEST_LOG(_REPLIES) records: request and reply lines joined by id.
import { constants } from 'node:fs'
import { open } from 'node:fs/promises'
import type { RequestLogEntry, RequestLogSnapshot } from '../../../shared/request-log-view'

// The view keeps the newest entries only, and reads the tail of a log that may have rotated.
export const defaultLimit = 100
export const maxLimit = 500
export const defaultMaxBytes = 4 << 20
// A single record may be up to the server's 8 MiB record limit, so a window widens to cover it.
const maxWindowBytes = 16 << 20

function finite(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function asText(value: unknown): string | null {
  return typeof value === 'string' ? value : null
}

function asObject(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : null
}

function reasonsFor(error: unknown): string {
  const code = (error as { code?: string })?.code
  if (code === 'ENOENT') return 'The request log file does not exist.'
  if (code === 'EACCES' || code === 'EPERM') return 'The request log is not readable by this user.'
  if (code === 'EISDIR') return 'The request log path names a directory.'
  const message = error instanceof Error ? error.message : String(error)
  return `The request log could not be read: ${message}`
}

function failed(path: string, error: unknown): RequestLogSnapshot {
  return { path, read: false, reason: reasonsFor(error), truncated: false, entries: [] }
}

// A request with no reply yet is listed by its id, so an in-flight request is visible, not missing.
function pendingEntry(request: Record<string, unknown>, id: string): RequestLogEntry {
  const body = asObject(request.body)
  const fields = body ?? request
  return {
    id,
    model: asText(fields.model),
    status: 0,
    stream: false,
    finishReason: null,
    error: null,
    text: '',
    reasoning: null,
    promptTokens: null,
    cachedTokens: null,
    completionTokens: null,
    queueMs: null,
    ttftMs: null,
    decodeTps: null,
    truncated: false,
  }
}

// The reply line the server writes once a reply has gone: a refusal keeps only its message.
function replyEntry(reply: Record<string, unknown>, request: Record<string, unknown> | null, id: string): RequestLogEntry {
  const usage = asObject(reply.usage)
  const timings = asObject(reply.timings)
  const body = asObject(request?.body)
  return {
    id,
    model: asText(body?.model),
    status: asNumber(reply.status) ?? 0,
    stream: reply.stream === true,
    finishReason: asText(reply.finish_reason),
    error: asText(reply.error),
    text: asText(reply.text) ?? '',
    reasoning: asText(reply.reasoning),
    promptTokens: asNumber(usage?.prompt_tokens),
    cachedTokens: asNumber(usage?.cached_tokens),
    completionTokens: asNumber(usage?.completion_tokens),
    queueMs: asNumber(timings?.queue_ms),
    ttftMs: asNumber(timings?.ttft_ms),
    decodeTps: asNumber(timings?.decode_tps),
    truncated: reply.truncated === true,
  }
}

// A body written without the typing flags (TENSORFOLD_REQUEST_LOG alone) carries no type and no id.
function isBareRequest(record: Record<string, unknown>): boolean {
  if (record.type !== undefined) return false
  return record.messages !== undefined || record.prompt !== undefined || record.model !== undefined
}

// Join request and reply records by id; a later reply for the same id replaces an earlier one.
export function parseRequestLog(text: string, limit: number = defaultLimit): { entries: RequestLogEntry[]; truncated: boolean; unpaired: number } {
  const cap = Math.max(Math.trunc(finite(limit, defaultLimit)), 1)
  const requests = new Map<string, Record<string, unknown>>()
  const replies = new Map<string, Record<string, unknown>>()
  const order: string[] = []
  const seen = new Set<string>()
  const mark = (id: string) => {
    if (seen.has(id)) return
    seen.add(id)
    order.push(id)
  }
  let index = 0
  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    let record: Record<string, unknown> | null
    try {
      record = asObject(JSON.parse(trimmed))
    } catch {
      continue
    }
    if (!record) continue
    index += 1
    if (record.type === 'request') {
      const id = asText(record.id) ?? `request-${index}`
      requests.set(id, record)
      mark(id)
    } else if (record.type === 'reply') {
      const id = asText(record.id)
      if (!id) continue
      replies.set(id, record)
      mark(id)
    } else if (isBareRequest(record)) {
      const id = `request-${index}`
      requests.set(id, record)
      mark(id)
    }
  }
  const kept = order.slice(Math.max(order.length - cap, 0))
  // A reply whose request is not in the text is half a record: the window may have cut the request off.
  let unpaired = 0
  const entries = kept.map((id) => {
    const reply = replies.get(id)
    const request = requests.get(id) ?? null
    if (reply && !request) unpaired += 1
    return reply ? replyEntry(reply, request, id) : pendingEntry(request ?? {}, id)
  })
  return { entries, truncated: order.length > kept.length, unpaired }
}

// Read the tail of the log, so a long file still shows its newest requests.
export async function readRequestLog(path: string, options: { limit?: number; maxBytes?: number } = {}): Promise<RequestLogSnapshot> {
  const limit = Math.min(Math.max(Math.trunc(finite(options.limit, defaultLimit)), 1), maxLimit)
  const maxBytes = Math.max(Math.trunc(finite(options.maxBytes, defaultMaxBytes)), 1)
  let handle
  try {
    // O_NONBLOCK keeps a FIFO from pinning a worker; the stat below then refuses anything but a file.
    handle = await open(path, constants.O_RDONLY | constants.O_NONBLOCK)
  } catch (error) {
    return failed(path, error)
  }
  try {
    const info = await handle.stat()
    if (!info.isFile()) return { path, read: false, reason: 'The request log is not a regular file.', truncated: false, entries: [] }
    const size = info.size
    // A record can be wider than the first window: widen until one whole record appears or the file is covered.
    let window = maxBytes
    for (;;) {
      // Read one byte before the window: a window that happens to start on a record boundary keeps it.
      const from = size > window ? size - window - 1 : 0
      const buffer = Buffer.alloc(size - from)
      let read = 0
      while (read < buffer.length) {
        const { bytesRead } = await handle.read(buffer, read, buffer.length - read, from + read)
        if (bytesRead === 0) break
        read += bytesRead
      }
      let text = buffer.subarray(0, read).toString('utf8')
      if (from > 0) {
        if (text.startsWith('\n')) text = text.slice(1)
        else {
          const newline = text.indexOf('\n')
          text = newline >= 0 ? text.slice(newline + 1) : ''
        }
      }
      const parsed = parseRequestLog(text, limit)
      // Widening stops on nothing but a whole log: a retained reply whose request is still outside the window keeps it
      // going, so a small reply in the tail never hides the larger request it belongs to.
      if (from === 0 || (parsed.entries.length > 0 && parsed.unpaired === 0) || window >= maxWindowBytes) {
        return { path, read: true, reason: null, truncated: from > 0 || parsed.truncated, entries: parsed.entries }
      }
      window = Math.min(window * 2, maxWindowBytes)
    }
  } catch (error) {
    return failed(path, error)
  } finally {
    await handle.close().catch(() => {})
  }
}
