import { readBoundedJsonResponse } from './bounded-response'
import { credentialChunkStream, scrubProviderCredential } from './provider-credential-privacy'
import type { CodexAppServerChunk } from './codex-app-server'
import type { ClaudeCliChunk } from './claude-cli'
import type { OpenCodeStreamChunk } from './opencode-engine'
import type { PiCliChunk } from './pi-cli'
import type { CursorCliChunk } from './cursor-agent-cli'
import type { Provider, ToolCall } from './types'
import type { StreamChunk } from './openai-types'
const DELEGATED_CLI_HEARTBEAT_MS = 15_000
// After finish_reason, how long a stream that asked for usage may wait for the usage frame.
export const USAGE_TAIL_MS = 1_000
export const PROVIDER_SSE_IDLE_TIMEOUT_MS = 60_000
export const PROVIDER_JSON_MAX_BYTES = 4 * 1024 * 1024
export const PROVIDER_ERROR_MAX_BYTES = 64 * 1024
// Above the tool-argument cap: a backend may send one call's whole arguments in a single frame.
export const PROVIDER_SSE_FRAME_MAX_CHARS = 2 * 1024 * 1024
export const PROVIDER_TOOL_ARGUMENTS_MAX_CHARS = 1024 * 1024
export const PROVIDER_STREAM_OUTPUT_MAX_CHARS = 8 * 1024 * 1024
export const PROVIDER_MAX_TOOL_CALLS = 128

/** A provider's error payload (string or `{ message }`) as one bounded line. */
export function providerErrorText(error: unknown, credential?: string): string {
  const raw = typeof error === 'string' ? error : (error as { message?: unknown } | null)?.message
  const text = typeof raw === 'string' && raw.trim() ? raw : JSON.stringify(error ?? null)
  return scrubProviderCredential(text, credential).replace(/\s+/g, ' ').slice(0, 400)
}

export function chatCompletionsReasoningEffort(value?: string | null, provider?: Provider | null, model?: string | null): string | null {
  const normalized = (value ?? '').trim().toLowerCase()
  const target = `${provider?.id ?? ''} ${provider?.name ?? ''} ${provider?.source ?? ''} ${provider?.baseUrl ?? ''} ${model ?? ''}`.toLowerCase()
  if (/gemini|google/.test(target)) return null
  if (!normalized || normalized === 'medium' || normalized === 'none' || normalized === 'dynamic' || normalized === '512') return null
  if (normalized === 'xhigh' || normalized === 'max' || normalized === 'ultrathink' || normalized === 'ultracode') return 'high'
  if (normalized === 'minimal' || normalized === 'low' || normalized === 'high') return normalized
  return null
}

export function joinUrl(base: string, path: string): string {
  return base.replace(/\/+$/, '') + path
}

function delegatedCliLabel(provider?: Pick<Provider, 'transport' | 'name'>): string | null {
  if (provider?.transport === 'codex-cli') return 'Codex'
  if (provider?.transport === 'claude-cli') return 'Claude'
  if (provider?.transport === 'opencode') return 'OpenCode'
  if (provider?.transport === 'kilo') return 'Kilo'
  if (provider?.transport === 'pi-cli') return 'Pi'
  if (provider?.transport === 'cursor-cli') return 'Cursor'
  if (provider?.transport === 'gemini-cli') return 'Gemini'
  return null
}

function shortDuration(ms: number): string {
  const seconds = Math.max(1, Math.round(ms / 1000))
  if (seconds < 60) return `${seconds}s`
  const minutes = Math.floor(seconds / 60)
  const rest = seconds % 60
  return rest ? `${minutes}m ${rest}s` : `${minutes}m`
}

export function delegatedCliHeartbeatText(label: string, elapsedMs: number, idleMs: number): string {
  return `${label} is still working (${shortDuration(elapsedMs)} elapsed; no live CLI event for ${shortDuration(idleMs)}).\n`
}

type NextOrTimer<T> =
  | { kind: 'next'; next: IteratorResult<T> }
  | { kind: 'timer' }
  | { kind: 'aborted' }
  | { kind: 'error'; error: unknown }

function nextOrTimer<T>(pending: Promise<IteratorResult<T>>, ms: number, signal?: AbortSignal): Promise<NextOrTimer<T>> {
  return new Promise((resolve) => {
    let settled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    const done = (value: NextOrTimer<T>) => {
      if (settled) return
      settled = true
      if (timer) clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      resolve(value)
    }
    const onAbort = () => done({ kind: 'aborted' })
    // The caller has already started reader.read()/iterator.next(). Observe its
    // rejection even if cancellation won before this wait began, otherwise Stop
    // can leak an unhandled AbortError from an ongoing HTTP response.
    pending.then(
      (next) => done({ kind: 'next', next }),
      (error) => done({ kind: 'error', error }),
    )
    if (signal?.aborted) { done({ kind: 'aborted' }); return }
    timer = setTimeout(() => done({ kind: 'timer' }), Math.max(0, ms))
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/** Bound a single provider stream read without blocking cancellation or the event loop. */
export async function readWithIdleTimeout<T>(read: () => Promise<T>, timeoutMs = PROVIDER_SSE_IDLE_TIMEOUT_MS, signal?: AbortSignal): Promise<T> {
  const result = await nextOrTimer(read() as Promise<IteratorResult<unknown>>, Math.max(1, timeoutMs), signal)
  if (result.kind === 'next') return result.next as T
  if (result.kind === 'error') throw result.error
  if (result.kind === 'aborted') {
    const error = new Error('Provider stream was aborted.')
    error.name = 'AbortError'
    throw error
  }
  throw new Error(`Provider event stream was idle for ${Math.max(1, timeoutMs)}ms and was cancelled.`)
}

export async function* withDelegatedCliHeartbeat(
  source: AsyncIterable<StreamChunk>,
  provider: Pick<Provider, 'transport' | 'name'> | undefined,
  opts: { signal?: AbortSignal; heartbeatMs?: number; now?: () => number } = {},
): AsyncGenerator<StreamChunk> {
  const label = delegatedCliLabel(provider)
  if (!label) {
    yield* source
    return
  }

  const heartbeatMs = Math.max(1, opts.heartbeatMs ?? DELEGATED_CLI_HEARTBEAT_MS)
  const now = opts.now ?? Date.now
  const iterator = source[Symbol.asyncIterator]()
  const startedAt = now()
  let lastCliEventAt = startedAt
  let nextHeartbeatAt = startedAt + heartbeatMs
  let closed = false
  let pending = iterator.next()

  try {
    while (true) {
      const waitMs = Math.max(0, nextHeartbeatAt - now())
      const result = await nextOrTimer(pending, waitMs, opts.signal)

      if (result.kind === 'aborted') return
      if (result.kind === 'error') throw result.error

      if (result.kind === 'next') {
        if (result.next.done) {
          closed = true
          return
        }
        lastCliEventAt = now()
        nextHeartbeatAt = lastCliEventAt + heartbeatMs
        yield result.next.value
        pending = iterator.next()
        continue
      }

      const at = now()
      yield { type: 'reasoning', text: delegatedCliHeartbeatText(label, at - startedAt, at - lastCliEventAt) }
      nextHeartbeatAt = at + heartbeatMs
    }
  } finally {
    if (!closed) await iterator.return?.()
  }
}

function contentToText(value: unknown): string {
  if (typeof value === 'string') return value
  if (Array.isArray(value)) {
    return value.map((part) => {
      if (typeof part === 'string') return part
      if (part && typeof part === 'object') {
        const record = part as Record<string, unknown>
        return typeof record.text === 'string' ? record.text : typeof record.content === 'string' ? record.content : ''
      }
      return ''
    }).join('')
  }
  return ''
}

function normalizeToolCalls(value: unknown): ToolCall[] {
  if (!Array.isArray(value)) return []
  return value
    .map((call, index) => {
      if (!call || typeof call !== 'object') return null
      const record = call as Record<string, any>
      const fn = record.function && typeof record.function === 'object' ? record.function : {}
      const name = typeof fn.name === 'string' ? fn.name : typeof record.name === 'string' ? record.name : ''
      const args = typeof fn.arguments === 'string'
        ? fn.arguments
        : typeof record.arguments === 'string'
          ? record.arguments
          : record.arguments ? JSON.stringify(record.arguments) : ''
      if (!name) return null
      return {
        id: typeof record.id === 'string' ? record.id : `call_${index}`,
        type: 'function' as const,
        function: { name, arguments: args },
      }
    })
    .filter((call): call is ToolCall => !!call)
}

export function providerFinishReason(value: unknown, credential?: string): string | null {
  if (value == null) return null
  if (typeof value !== 'string') throw new Error('Provider returned an invalid finish reason.')
  return scrubProviderCredential(value, credential)
}

export function assertCredentialFreeToolIdentifiers(calls: ToolCall[], credential?: string): void {
  if (calls.some((call) => scrubProviderCredential(call.id, credential) !== call.id || scrubProviderCredential(call.function.name, credential) !== call.function.name)) {
    throw new Error('Provider returned credential-bearing tool identifiers; the calls were not emitted.')
  }
}

export async function* streamJsonCompletion(res: Response, credential?: string, requireFinish = false): AsyncGenerator<StreamChunk> {
  let json: any
  try {
    json = await readBoundedJsonResponse(res, 'Provider completion', PROVIDER_JSON_MAX_BYTES)
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error
    throw new Error('Provider returned a non-streaming response that was not valid bounded JSON.')
  }
  const choice = json?.choices?.[0] ?? {}
  if (json?.error || choice.finish_reason === 'error' || json?.finish_reason === 'error') throw new Error(`Provider error: ${providerErrorText(json.error ?? choice.error ?? 'the response ended with finish_reason "error"', credential)}`)
  const message = choice.message ?? choice.delta ?? {}
  const reasoning = contentToText(message.reasoning_content ?? message.reasoning ?? choice.reasoning_content ?? choice.reasoning)
  const content = contentToText(message.content ?? choice.text ?? json.output_text)
  const toolCalls = normalizeToolCalls(message.tool_calls ?? choice.tool_calls)
  // The same caps the streaming path enforces in openai.ts, so a JSON reply cannot exceed them.
  if (toolCalls.length > PROVIDER_MAX_TOOL_CALLS) throw new Error('Provider emitted too many tool calls.')
  if (toolCalls.reduce((total, call) => total + call.function.arguments.length, 0) > PROVIDER_TOOL_ARGUMENTS_MAX_CHARS) {
    throw new Error('Provider tool-call arguments exceeded the safety limit.')
  }
  assertCredentialFreeToolIdentifiers(toolCalls, credential)
  const finishReason = providerFinishReason(choice.finish_reason ?? json.finish_reason, credential)
  const privacy = credentialChunkStream(credential)
  for (const chunk of [...privacy.push('reasoning', reasoning), ...privacy.push('content', content), ...privacy.finish()]) yield { type: chunk.kind, text: chunk.text }
  if (requireFinish && !finishReason) throw new Error('Provider response was unfinished: no explicit complete finish was reported.')
  if (toolCalls.length) yield { type: 'tool_calls', toolCalls }
  yield { type: 'finish', reason: finishReason ?? 'stop' }
}

// codex-app-server's chunk union carries an extra `resume_cursor` variant not in TensorFold's
// core StreamChunk (so it can't go through withDelegatedCliHeartbeat directly). Splits it
// off via the callback and passes everything else through untouched.
export async function* translateCodexAppServerChunks(
  source: AsyncGenerator<CodexAppServerChunk>,
  onResumeCursor: (threadId: string) => void,
  onRealChunk?: () => void,
): AsyncGenerator<StreamChunk> {
  for await (const chunk of source) {
    if (chunk.type === 'resume_cursor') {
      onResumeCursor(chunk.cursor.threadId)
      continue
    }
    if (chunk.type === 'rate_limits') {
      // Rate-limit updates are metadata, not model output — forward as a typed chunk but
      // do NOT count as a real chunk (they arrive independent of turn success).
      yield { type: 'provider_rate_limits', snapshot: chunk.snapshot }
      continue
    }
    // Counted BEFORE the heartbeat wrapper, so injected keep-alive reasoning chunks don't
    // get mistaken for genuine model output when deciding whether the one-shot fallback is safe.
    onRealChunk?.()
    yield chunk
  }
}

// Sibling of translateCodexAppServerChunks for the claude-cli transport: strip the terminal
// `resume_cursor` chunk into a callback (the caller re-emits it as a typed StreamChunk after
// the heartbeat wrapper) and forward everything else.
export async function* translateClaudeCliChunks(
  source: AsyncGenerator<ClaudeCliChunk>,
  onResumeCursor: (sessionId: string) => void,
): AsyncGenerator<StreamChunk> {
  for await (const chunk of source) {
    if (chunk.type === 'resume_cursor') {
      onResumeCursor(chunk.cursor.sessionId)
      continue
    }
    yield chunk
  }
}

// Sibling of translateClaudeCliChunks for the cursor-cli transport.
export async function* translateCursorCliChunks(
  source: AsyncGenerator<CursorCliChunk>,
  onResumeCursor: (sessionId: string) => void,
): AsyncGenerator<StreamChunk> {
  for await (const chunk of source) {
    if (chunk.type === 'resume_cursor') {
      onResumeCursor(chunk.cursor.sessionId)
      continue
    }
    yield chunk
  }
}

// Sibling of translateClaudeCliChunks for the pi-cli transport.
export async function* translatePiCliChunks(
  source: AsyncGenerator<PiCliChunk>,
  onResumeCursor: (sessionId: string) => void,
): AsyncGenerator<StreamChunk> {
  for await (const chunk of source) {
    if (chunk.type === 'resume_cursor') {
      onResumeCursor(chunk.cursor.sessionId)
      continue
    }
    yield chunk
  }
}

// Sibling of translateClaudeCliChunks for the opencode transport: forward content/reasoning
// chunks; strip the resume_cursor into a callback AND re-yield it as a typed StreamChunk so
// the caller can persist the session id after the heartbeat wrapper.
export async function* translateOpenCodeChunks(
  source: AsyncGenerator<OpenCodeStreamChunk>,
  onResumeCursor: (sessionId: string) => void,
): AsyncGenerator<StreamChunk> {
  for await (const chunk of source) {
    if (chunk.type === 'resume_cursor') {
      onResumeCursor(chunk.cursor.sessionId)
      yield { type: 'opencode_resume_cursor', sessionId: chunk.cursor.sessionId }
      continue
    }
    yield chunk
  }
}
