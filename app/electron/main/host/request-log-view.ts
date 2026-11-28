// Read-only view of TENSORFOLD_REQUEST_LOG(_REPLIES) records: request and reply lines joined by id.
import { open } from 'node:fs/promises'
import type { RequestLogEntry, RequestLogSnapshot } from '../../../shared/request-log-view'

// The view keeps the newest entries only, and reads the tail of a log that may have rotated.
export const defaultLimit = 100
export const maxLimit = 500
export const defaultMaxBytes = 4 << 20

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
  const message = error instanceof Error ? error.message : String(error)
  return `The request log could not be read: ${message}`
}

// A request with no reply yet is listed by its id, so an in-flight request is visible, not missing.
function pendingEntry(request: Record<string, unknown>): RequestLogEntry {
  const body = asObject(request.body)
  return {
    id: String(request.id ?? ''),
    model: asText(body?.model),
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

// The reply line the server writes once a reply has gone: refusal messages replace the text fields.
function replyEntry(reply: Record<string, unknown>, request: Record<string, unknown> | null): RequestLogEntry {
  const usage = asObject(reply.usage)
  const timings = asObject(reply.timings)
  const body = asObject(request?.body)
  return {
    id: String(reply.id ?? ''),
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

// Join request and reply records by id; a later reply for the same id replaces an earlier one.
export function parseRequestLog(text: string, limit: number = defaultLimit): { entries: RequestLogEntry[]; truncated: boolean } {
  const requests = new Map<string, Record<string, unknown>>()
  const replies = new Map<string, Record<string, unknown>>()
  const order: string[] = []
  const seen = new Set<string>()
  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    let record: Record<string, unknown>
    try {
      record = JSON.parse(trimmed) as Record<string, unknown>
    } catch {
      continue
    }
    if (!asObject(record)) continue
    const id = asText(record.id)
    if (!id) continue
    if (record.type === 'request') {
      requests.set(id, record)
    } else if (record.type === 'reply') {
      replies.set(id, record)
    } else {
      continue
    }
    if (!seen.has(id)) {
      seen.add(id)
      order.push(id)
    }
  }
  const kept = order.slice(Math.max(order.length - limit, 0))
  const entries = kept.map((id) => {
    const reply = replies.get(id)
    return reply ? replyEntry(reply, requests.get(id) ?? null) : pendingEntry(requests.get(id) ?? { id })
  })
  return { entries, truncated: order.length > kept.length }
}

// Read the tail of the log, so a rotated or long file still shows its newest requests.
export async function readRequestLog(path: string, options: { limit?: number; maxBytes?: number } = {}): Promise<RequestLogSnapshot> {
  const limit = Math.min(Math.max(options.limit ?? defaultLimit, 1), maxLimit)
  const maxBytes = Math.max(options.maxBytes ?? defaultMaxBytes, 1)
  let handle
  try {
    handle = await open(path, 'r')
  } catch (error) {
    return { path, read: false, reason: reasonsFor(error), truncated: false, entries: [] }
  }
  try {
    const size = (await handle.stat()).size
    const from = size > maxBytes ? size - maxBytes : 0
    const buffer = Buffer.alloc(size - from)
    if (buffer.length > 0) await handle.read(buffer, 0, buffer.length, from)
    let text = buffer.toString('utf8')
    // A tail read starts mid-line: drop the torn first line rather than parse half a record.
    if (from > 0) {
      const newline = text.indexOf('\n')
      text = newline >= 0 ? text.slice(newline + 1) : ''
    }
    const parsed = parseRequestLog(text, limit)
    return { path, read: true, reason: null, truncated: parsed.truncated, entries: parsed.entries }
  } catch (error) {
    return { path, read: false, reason: reasonsFor(error), truncated: false, entries: [] }
  } finally {
    await handle.close()
  }
}
