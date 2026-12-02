import { mcpOpenAiChatBody } from './mcp-images'
import { streamCodexCli } from './codex-cli'
import { streamClaudeCli } from './claude-cli'
import { streamCodexAppServer, latestUserMessageText } from './codex-app-server'
import { runOpenCodeTurn, createOpenCodeHttpTransport, isOpenCodeProtocol } from './opencode-engine'
import { streamPiCli } from './pi-cli'
import { streamCursorAgent } from './cursor-agent-cli'
import { streamGeminiCli } from './gemini-cli'
import { createLocalProviderFetch, createProviderFetch } from './secure-fetch'
import { engineRoute, recordEnginePerformance } from './engine/provider'
import { readBoundedJsonResponse, readBoundedResponseText } from './bounded-response'
import { credentialChunkStream, scrubProviderCredential, scrubProviderHeaders, scrubProviderFailure, scrubProviderErrorBody, scrubProviderResearchMetadata } from './provider-credential-privacy'
import { needsPlanningGuard, planningGuard } from './planning-guard'
import { classifyProvider } from '../../shared/provider-trust'
import { readCortheonReport, readEngineTimings, type CortheonReply, type EngineReplyTimings } from './turn-stats'
import type { ToolCall } from './types'
import type { ChatParams, StreamChunk } from './openai-types'
import { assertCredentialFreeToolIdentifiers, chatCompletionsReasoningEffort, joinUrl, PROVIDER_ERROR_MAX_BYTES, PROVIDER_JSON_MAX_BYTES, PROVIDER_MAX_TOOL_CALLS, PROVIDER_SSE_FRAME_MAX_CHARS, PROVIDER_SSE_IDLE_TIMEOUT_MS, PROVIDER_STREAM_OUTPUT_MAX_CHARS, PROVIDER_TOOL_ARGUMENTS_MAX_CHARS, providerErrorText, providerFinishReason, readWithIdleTimeout, streamJsonCompletion, translateClaudeCliChunks, translateCodexAppServerChunks, translateCursorCliChunks, translateOpenCodeChunks, translatePiCliChunks, USAGE_TAIL_MS, withDelegatedCliHeartbeat } from './openai-stream'
export { delegatedCliHeartbeatText, PROVIDER_ERROR_MAX_BYTES, PROVIDER_JSON_MAX_BYTES, PROVIDER_SSE_FRAME_MAX_CHARS, PROVIDER_SSE_IDLE_TIMEOUT_MS, PROVIDER_TOOL_ARGUMENTS_MAX_CHARS, providerErrorText, readWithIdleTimeout, translateClaudeCliChunks, translateCodexAppServerChunks, translateCursorCliChunks, translateOpenCodeChunks, translatePiCliChunks, withDelegatedCliHeartbeat } from './openai-stream'
export type { ChatParams, StreamChunk } from './openai-types'

// Streams an OpenAI-compatible /chat/completions response. Works against
// OpenAI, Ollama, LM Studio, vLLM, z.ai GLM, and any compatible endpoint.
export async function* streamChat(p: ChatParams): AsyncGenerator<StreamChunk> {
  const assertRequestAllowed = p.assertRequestAllowed
  assertRequestAllowed?.()
  // External providers plan only (no tools, redacted, confined); the built-in engine is trusted.
  const planned = planningGuard(p, streamChat)
  if (planned) { yield* planned; return }
  const engine = await engineRoute(p)
  try {
  if (engine) p = engine.params
  assertRequestAllowed?.()
  if (p.provider?.transport === 'codex-cli') {
    // Prefer the resumable `codex app-server` session over the one-shot `codex exec`: it
    // keeps codex's own thread alive across turns (no re-flattening the whole conversation
    // every time) and persists a resume cursor so a later turn — or a future app run — can
    // reattach to the SAME codex thread. Requires a stable threadId to key the session pool;
    // callers that don't pass one (or a too-old codex without `app-server` support) fall
    // back to the one-shot path below.
    if (p.threadId) {
      let realChunks = 0
      let resumedThreadId: string | null = null
      try {
        const raw = streamCodexAppServer({
          provider: p.provider,
          model: p.model,
          messages: p.messages,
          cwd: p.cwd,
          approvalMode: p.approvalMode,
          reasoningEffort: p.reasoningEffort,
          sessionKey: p.threadId,
          resumeCursor: p.codexResumeCursor ?? null,
          steering: p.steering,
          signal: p.signal,
        })
        const translated = translateCodexAppServerChunks(
          raw,
          (tid) => { resumedThreadId = tid },
          () => { realChunks++ },
        )
        for await (const chunk of withDelegatedCliHeartbeat(translated, p.provider, { signal: p.signal })) {
          yield chunk
        }
        if (resumedThreadId) yield { type: 'codex_resume_cursor', threadId: resumedThreadId }
        yield { type: 'finish', reason: 'stop' }
        return
      } catch (e) {
        // A failure with REAL output already yielded means the turn was genuinely in progress —
        // propagate it rather than silently re-running via a different transport (that could
        // duplicate side effects). A failure before any real output is most likely the
        // app-server session failing to even start (e.g. an older codex without `app-server`
        // support) — safe to fall through to the one-shot path below. We count only genuine
        // model chunks (`realChunks`), NOT the synthetic keep-alive heartbeats injected by
        // withDelegatedCliHeartbeat during a long silent window before any real output.
        if (realChunks > 0) throw e
      }
    }
    const source = streamCodexCli({
      provider: p.provider,
      model: p.model,
      messages: p.messages,
      cwd: p.cwd,
      approvalMode: p.approvalMode,
      reasoningEffort: p.reasoningEffort,
      serviceTier: p.serviceTier,
      signal: p.signal,
    })
    for await (const chunk of withDelegatedCliHeartbeat(source, p.provider, { signal: p.signal })) {
      yield chunk
    }
    yield { type: 'finish', reason: 'stop' }
    return
  }

  if (p.provider?.transport === 'claude-cli') {
    const source = streamClaudeCli({
      provider: p.provider,
      model: p.model,
      messages: p.messages,
      cwd: p.cwd,
      approvalMode: p.approvalMode,
      reasoningEffort: p.reasoningEffort,
      resumeCursor: p.claudeResumeCursor ?? null,
      steering: p.steering,
      signal: p.signal,
    })
    let resumedSessionId: string | null = null
    const translated = translateClaudeCliChunks(source, (sessionId) => { resumedSessionId = sessionId })
    for await (const chunk of withDelegatedCliHeartbeat(translated, p.provider, { signal: p.signal })) {
      yield chunk
    }
    if (resumedSessionId) yield { type: 'claude_resume_cursor', sessionId: resumedSessionId }
    yield { type: 'finish', reason: 'stop' }
    return
  }

  if (p.provider?.transport === 'cursor-cli') {
    const source = streamCursorAgent({
      provider: p.provider,
      model: p.model,
      messages: p.messages,
      cwd: p.cwd,
      approvalMode: p.approvalMode,
      resumeCursor: p.cursorResumeCursor ?? null,
      signal: p.signal,
    })
    let cursorSessionId: string | null = null
    const translated = translateCursorCliChunks(source, (sessionId) => { cursorSessionId = sessionId })
    for await (const chunk of withDelegatedCliHeartbeat(translated, p.provider, { signal: p.signal })) {
      yield chunk
    }
    if (cursorSessionId) yield { type: 'cursor_resume_cursor', sessionId: cursorSessionId }
    yield { type: 'finish', reason: 'stop' }
    return
  }

  if (p.provider?.transport === 'gemini-cli') {
    // One-shot json mode (gemini's stream-json event fields aren't documented with
    // examples); the heartbeat wrapper keeps the UI alive during the silent wait.
    const source = streamGeminiCli({
      provider: p.provider,
      model: p.model,
      messages: p.messages,
      cwd: p.cwd,
      approvalMode: p.approvalMode,
      signal: p.signal,
    })
    for await (const chunk of withDelegatedCliHeartbeat(source, p.provider, { signal: p.signal })) {
      yield chunk
    }
    yield { type: 'finish', reason: 'stop' }
    return
  }

  if (p.provider?.transport === 'pi-cli') {
    const source = streamPiCli({
      provider: p.provider,
      model: p.model,
      messages: p.messages,
      cwd: p.cwd,
      approvalMode: p.approvalMode,
      reasoningEffort: p.reasoningEffort,
      resumeCursor: p.piResumeCursor ?? null,
      steering: p.steering,
      signal: p.signal,
    })
    let piSessionId: string | null = null
    const translated = translatePiCliChunks(source, (sessionId) => { piSessionId = sessionId })
    for await (const chunk of withDelegatedCliHeartbeat(translated, p.provider, { signal: p.signal })) {
      yield chunk
    }
    if (piSessionId) yield { type: 'pi_resume_cursor', sessionId: piSessionId }
    yield { type: 'finish', reason: 'stop' }
    return
  }

  if (p.provider && isOpenCodeProtocol(p.provider.transport)) {
    // The OpenCode/Kilo server protocol currently has no per-turn permission bridge.
    // Sending a prompt in read-only mode would still let the server-side agent edit or
    // run commands, so fail before creating a transport or submitting any prompt.
    if (p.approvalMode === 'readonly') {
      throw new Error(`${p.provider.name || 'OpenCode'} does not support TensorFold Read-only mode yet. Choose a permission-aware provider.`)
    }
    // Kilo is an OpenCode fork on the identical server protocol, so both drive this engine.
    // Only the newest user message goes to the server-side session — opencode keeps the
    // conversation, so re-flattening the whole history would duplicate context (same
    // reasoning as the claude/codex resumable paths).
    const prompt = latestUserMessageText(p.messages)
    if (!prompt) { yield { type: 'finish', reason: 'stop' }; return }
    const transport = createOpenCodeHttpTransport({
      serverUrl: p.provider.serverUrl,
      serverPassword: p.provider.serverPassword,
      cwd: p.cwd,
    })
    const source = translateOpenCodeChunks(
      runOpenCodeTurn({ transport, prompt, model: p.model, resumeCursor: p.openCodeResumeCursor ?? null, signal: p.signal }),
      (sessionId) => { p.openCodeResumeCursor = { sessionId } },
    )
    let resumedSessionId: string | null = null
    for await (const chunk of withDelegatedCliHeartbeat(source, p.provider, { signal: p.signal })) {
      if (chunk.type === 'opencode_resume_cursor') { resumedSessionId = chunk.sessionId; continue }
      yield chunk
    }
    if (resumedSessionId) yield { type: 'opencode_resume_cursor', sessionId: resumedSessionId }
    yield { type: 'finish', reason: 'stop' }
    return
  }

  if (!p.baseUrl) throw new Error('Provider base URL is required.')
  const providerFetch = engine?.fetch ?? (p.provider ? createProviderFetch(p.provider, undefined, assertRequestAllowed) : createLocalProviderFetch(p.baseUrl, undefined, assertRequestAllowed))
  const reasoningEffort = p.serverReasoningEffort ?? chatCompletionsReasoningEffort(p.reasoningEffort, p.provider, p.model)
  // Only trusted local servers (the built-in engine, loopback oMLX/Ollama/LM Studio) are asked for usage.
  const wantUsage = classifyProvider(p.provider, p.baseUrl) === 'trusted-local'
  const requestAt = Date.now()
  const res = await providerFetch(joinUrl(p.baseUrl, '/chat/completions'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(p.apiKey ? { Authorization: `Bearer ${p.apiKey}` } : {}),
    },
    body: JSON.stringify(mcpOpenAiChatBody({
      model: p.model,
      messages: p.messages,
      wantUsage,
      modelSettings: engine ? p.modelSettings : undefined,
      maxOutputTokens: p.maxOutputTokens,
      modelPreview: engine ? p.modelPreview : undefined,
      modelComparisonOwner: p.modelComparisonOwner,
      disableThinking: engine ? p.reasoningEffort?.trim().toLowerCase() === 'none' : false,
      reasoningEffort,
      greedyOnly: engine ? p.greedyOnly : undefined,
      temperature: p.temperature,
      tools: p.tools,
    })),
    signal: p.signal,
  })

  if (!res.ok) {
    const detail = await readBoundedResponseText(res, 'Provider error', PROVIDER_ERROR_MAX_BYTES).catch(() => '')
    // Attach status + headers so the model router can honor a real Retry-After / X-RateLimit-Reset
    // window instead of falling back to a fixed cooldown.
    const detailText = detail ? `: ${providerErrorText(scrubProviderErrorBody(detail, p.apiKey), p.apiKey)}` : ''
    const httpMessage = `HTTP ${res.status} ${providerErrorText(res.statusText, p.apiKey)}${detailText}`
    const err = new Error(httpMessage) as Error & { status?: number; headers?: unknown }
    err.status = res.status
    err.headers = scrubProviderHeaders(res.headers, p.apiKey)
    throw err
  }
  if (!res.headers.get('content-type')?.toLowerCase().includes('text/event-stream')) {
    yield* streamJsonCompletion(res, p.apiKey, p.requireProviderFinish)
    return
  }
  if (!res.body) throw new Error('Provider response did not include a stream body.')

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  // Accumulate tool-call fragments by index across deltas.
  const toolAcc: Record<number, ToolCall> = {}
  let sawToolCalls = false
  let finished = false
  let sawDone = false
  let lastFinishReason: string | null = null

  // Some OpenAI-compatible backends (Ollama, vLLM, LM Studio) omit `index` on every tool_call
  // delta. Collapsing all of those onto index 0 would merge parallel tool calls (e.g. read_file +
  // write_file) into one garbled, unparseable call. When `index` is absent, treat a delta that
  // carries an `id` and/or a non-empty `function.name` as the START of a new call and assign it
  // the next unused auto-index; remember that as the "current" index-less call so that subsequent
  // index-less deltas which only carry `function.arguments` continuations (no id/name) keep
  // accumulating into the SAME call instead of starting another one.
  let nextAutoIndex = 0
  let currentAutoIndex: number | null = null
  const autoPositionIndexes: number[] = []
  const autoIdIndexes = new Map<string, number>()
  let toolCallCount = 0
  let toolArgumentChars = 0
  let streamedOutputChars = 0
  let firstTokenAt: number | null = null
  let lastTokenAt: number | null = null
  let completionTokens: number | null = null
  let promptTokens: number | null = null
  let cachedTokens: number | null = null
  let engineTimings: EngineReplyTimings | null = null
  let cortheonReport: CortheonReply | null = null
  const markToken = () => { const now = Date.now(); firstTokenAt ??= now; lastTokenAt = now }
  const usageCount = (value: unknown): number | null => {
    const n = typeof value === 'number' ? value : Number.NaN
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : null
  }
  const awaitingUsage = () => wantUsage && completionTokens == null && !sawDone

  const drainToolCalls = function* (): Generator<StreamChunk> {
    if (sawToolCalls && Object.keys(toolAcc).length) {
      const calls = Object.keys(toolAcc).sort((a, b) => +a - +b).map((k) => toolAcc[+k])
      assertCredentialFreeToolIdentifiers(calls, p.apiKey)
      yield { type: 'tool_calls', toolCalls: calls }
    }
  }

  const textPrivacy = credentialChunkStream(p.apiKey)
  const flushPrivateText = function* (): Generator<StreamChunk> {
    for (const chunk of textPrivacy.finish()) yield { type: chunk.kind, text: chunk.text }
  }
  const parseEventData = function* (raw: string): Generator<StreamChunk> {
    const data = raw.trim()
    if (data === '[DONE]') { sawDone = true; return }

    let json: any
    try { json = JSON.parse(data) } catch { return }
    // vLLM-style servers report a mid-stream failure as an error frame with no choices;
    // dropping it would end the turn as a blank "success".
    const choice = json?.choices?.[0]
    if (json?.error || choice?.finish_reason === 'error') throw new Error(`Provider error: ${providerErrorText(json.error ?? choice?.error ?? 'the stream ended with finish_reason "error"', p.apiKey)}`)
    if (json?.usage && typeof json.usage === 'object') {
      completionTokens = usageCount(json.usage.completion_tokens) ?? completionTokens
      promptTokens = usageCount(json.usage.prompt_tokens) ?? promptTokens
      cachedTokens = usageCount(json.usage.prompt_tokens_details?.cached_tokens) ?? cachedTokens
    }
    // The built-in engine puts its reply timings on the finish chunk.
    engineTimings = readEngineTimings(json?.tensorfold) ?? engineTimings
    // With --cortheon the engine also reports its research for the reply.
    cortheonReport = readCortheonReport(scrubProviderResearchMetadata(json?.cortheon, p.apiKey)) ?? cortheonReport
    // Frames after finish_reason only carry usage.
    if (finished) return
    if (!choice) return
    const finishReason = providerFinishReason(choice.finish_reason, p.apiKey)
    const delta = choice.delta ?? {}

    // Reasoning content (o-series, GLM, deepseek-style)
    const reasoning = delta.reasoning_content ?? delta.reasoning
    if (typeof reasoning === 'string' && reasoning) {
      markToken()
      streamedOutputChars += reasoning.length
      if (streamedOutputChars > PROVIDER_STREAM_OUTPUT_MAX_CHARS) throw new Error('Provider streamed output exceeded the safety limit.')
      for (const chunk of textPrivacy.push('reasoning', reasoning)) yield { type: chunk.kind, text: chunk.text }
    }

    if (typeof delta.content === 'string' && delta.content) {
      markToken()
      streamedOutputChars += delta.content.length
      if (streamedOutputChars > PROVIDER_STREAM_OUTPUT_MAX_CHARS) throw new Error('Provider streamed output exceeded the safety limit.')
      for (const chunk of textPrivacy.push('content', delta.content)) yield { type: chunk.kind, text: chunk.text }
    }

    if (Array.isArray(delta.tool_calls)) {
      if (delta.tool_calls.length) markToken()
      sawToolCalls = true
      const positionalIndexlessFrame = delta.tool_calls.length > 1 || autoPositionIndexes.length > 1
      for (let position = 0; position < delta.tool_calls.length; position++) {
        const tc = delta.tool_calls[position]
        let idx: number
        if (typeof tc.index === 'number') {
          // Backend sends real indices — trust them as-is.
          idx = tc.index
          if (!Number.isSafeInteger(idx) || idx < 0 || idx >= PROVIDER_MAX_TOOL_CALLS) {
            throw new Error('Provider emitted an invalid or excessive tool-call index.')
          }
          currentAutoIndex = null
        } else {
          // With multiple index-less calls in one delta, array position is the only stable
          // identity most compatible backends preserve across frames. Map each position once,
          // while retaining the sequential single-call fallback for backends that serialize A
          // completely before starting B.
          const startsNewCall = !!tc.id || !!tc.function?.name
          const knownById = tc.id ? autoIdIndexes.get(tc.id) : undefined
          const knownByPosition = positionalIndexlessFrame ? autoPositionIndexes[position] : undefined
          if (knownById != null) {
            idx = knownById
          } else if (!startsNewCall && knownByPosition != null) {
            idx = knownByPosition
          } else if (!startsNewCall && currentAutoIndex != null && !positionalIndexlessFrame) {
            idx = currentAutoIndex
          } else {
            if (nextAutoIndex >= PROVIDER_MAX_TOOL_CALLS) throw new Error('Provider emitted too many tool calls.')
            idx = nextAutoIndex++
          }
          currentAutoIndex = idx
          autoPositionIndexes[position] = idx
          if (tc.id) autoIdIndexes.set(tc.id, idx)
        }
        if (!toolAcc[idx]) {
          toolCallCount++
          if (toolCallCount > PROVIDER_MAX_TOOL_CALLS) throw new Error('Provider emitted too many tool calls.')
          toolAcc[idx] = { id: tc.id || `call_${idx}`, type: 'function', function: { name: '', arguments: '' } }
        }
        if (tc.id) toolAcc[idx].id = tc.id
        if (tc.function?.name) toolAcc[idx].function.name += tc.function.name
        if (tc.function?.arguments) {
          const fragment = String(tc.function.arguments)
          toolArgumentChars += fragment.length
          if (toolArgumentChars > PROVIDER_TOOL_ARGUMENTS_MAX_CHARS) {
            throw new Error('Provider tool-call arguments exceeded the safety limit.')
          }
          toolAcc[idx].function.arguments += fragment
        }
      }
    }

    if (choice.finish_reason) {
      yield* flushPrivateText()
      lastFinishReason = finishReason
      yield* drainToolCalls()
      yield { type: 'finish', reason: finishReason }
      finished = true
    }
  }

  // SSE data fields belong to one event until its blank line, not to separate JSON frames.
  // Bound all event fields, including ignored metadata, and retain split CRLF/UTF-8 input.
  let eventData: string[] = []
  let eventChars = 0
  let skipNextLF = false
  const flushEvent = function* (): Generator<StreamChunk> {
    const data = eventData.join('\n')
    eventData = []
    eventChars = 0
    if (data) yield* parseEventData(data)
  }
  const consumeLine = function* (line: string): Generator<StreamChunk> {
    if (!line) { yield* flushEvent(); return }
    eventChars += line.length + 1
    if (eventChars > PROVIDER_SSE_FRAME_MAX_CHARS) throw new Error('Provider event stream frame exceeded the safety limit.')
    if (line.startsWith(':')) return
    const colon = line.indexOf(':')
    const field = colon < 0 ? line : line.slice(0, colon)
    if (field !== 'data') return
    const value = colon < 0 ? '' : line.slice(colon + 1)
    eventData.push(value.startsWith(' ') ? value.slice(1) : value)
  }
  const consumeText = function* (text: string): Generator<StreamChunk> {
    let start = 0
    for (let index = 0; index < text.length; index++) {
      const code = text.charCodeAt(index)
      if (skipNextLF) {
        skipNextLF = false
        if (code === 10) { start = index + 1; continue }
      }
      if (code !== 10 && code !== 13) continue
      const line = buffer + text.slice(start, index)
      buffer = ''
      yield* consumeLine(line)
      start = index + 1
      skipNextLF = code === 13
      if (sawDone || (finished && !awaitingUsage())) return
    }
    buffer += text.slice(start)
    if (eventChars + buffer.length > PROVIDER_SSE_FRAME_MAX_CHARS) throw new Error('Provider event stream frame exceeded the safety limit.')
  }

  let completed = false
  let streamed = false
  try {
    read: while (true) {
      if (finished && !awaitingUsage()) break
      const idleMs = finished ? USAGE_TAIL_MS : engine ? (streamed ? engine.idleMs : engine.firstByteMs) : PROVIDER_SSE_IDLE_TIMEOUT_MS
      let next: Awaited<ReturnType<typeof reader.read>>
      try {
        next = await readWithIdleTimeout(() => reader.read(), idleMs, p.signal)
      } catch (error) {
        // A server that keeps the stream open after finish costs only the short usage tail.
        if (finished && !p.signal?.aborted) break
        throw error
      }
      if (next.done) { completed = true; break }
      streamed = true
      yield* consumeText(decoder.decode(next.value, { stream: true }))
      if (sawDone || (finished && !awaitingUsage())) break read
    }

    // Flush the decoder + the final event when the body ends without a trailing newline.
    if (completed) {
      yield* consumeText(decoder.decode())
      if (!sawDone) {
        if (buffer) yield* consumeLine(buffer)
        yield* flushEvent()
      }
    }

    // Some OpenAI-compatible backends end a tool-call stream with `[DONE]` (or a closed body) and no
    // truthy finish_reason. Without this, accumulated tool calls would be silently dropped and the
    // loop would think the turn ended with no action. Emit them + a terminal finish exactly once.
    if (!finished) {
      yield* flushPrivateText()
      if (p.requireProviderFinish && !sawDone) throw new Error('Provider stream was unfinished: no explicit complete finish was reported.')
      yield* drainToolCalls()
      yield { type: 'finish', reason: lastFinishReason ?? 'stop' }
    }
    const sample = { requestAt, firstTokenAt, lastTokenAt, completionTokens, promptTokens, cachedTokens, engine: engineTimings, cortheon: cortheonReport }
    if (engine && !p.modelPreview) recordEnginePerformance(p.model, sample)
    yield { type: 'usage', ...sample }
  } finally {
    if (!completed) await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
  } catch (error) { throw scrubProviderFailure(error, p.apiKey) } finally { engine?.release?.() }
}

// Quick non-streaming completion used to auto-title threads. External providers take the
// streamChat path so the planning guard redacts the request.
export async function quickComplete(p: Omit<ChatParams, 'tools'>): Promise<string> {
  const assertRequestAllowed = p.assertRequestAllowed
  assertRequestAllowed?.()
  const engine = await engineRoute(p, { start: false })
  try {
  if (engine) p = engine.params
  assertRequestAllowed?.()
  if (p.provider?.transport === 'codex-cli' || p.provider?.transport === 'claude-cli' || p.provider?.transport === 'pi-cli' || p.provider?.transport === 'cursor-cli' || p.provider?.transport === 'gemini-cli' || isOpenCodeProtocol(p.provider?.transport) || needsPlanningGuard(p)) {
    let out = ''
    for await (const ch of streamChat(p)) {
      if (ch.type === 'content') out += ch.text
    }
    return out.trim()
  }
  if (!p.baseUrl) throw new Error('Provider base URL is required.')
  const providerFetch = engine?.fetch ?? (p.provider ? createProviderFetch(p.provider, undefined, assertRequestAllowed) : createLocalProviderFetch(p.baseUrl, undefined, assertRequestAllowed))
  const res = await providerFetch(joinUrl(p.baseUrl, '/chat/completions'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(p.apiKey ? { Authorization: `Bearer ${p.apiKey}` } : {}) },
    body: JSON.stringify({ model: p.model, messages: p.messages, stream: false, temperature: 0.3, max_tokens: 24 }),
    signal: p.signal,
  })
  if (!res.ok) {
    const detail = await readBoundedResponseText(res, 'Provider error', PROVIDER_ERROR_MAX_BYTES).catch(() => '')
    const detailText = detail ? `: ${providerErrorText(scrubProviderErrorBody(detail, p.apiKey), p.apiKey)}` : ''
    const httpMessage = `HTTP ${res.status} ${providerErrorText(res.statusText, p.apiKey)}${detailText}`
    const error = new Error(httpMessage) as Error & { status?: number; headers?: unknown }
    error.status = res.status; error.headers = scrubProviderHeaders(res.headers, p.apiKey)
    throw error
  }
  let json: any
  try {
    json = await readBoundedJsonResponse(res, 'Provider quick completion', PROVIDER_JSON_MAX_BYTES)
  } catch (error) {
    // JSON.parse previews can truncate an echoed credential before exact-value scrubbing.
    if (error instanceof SyntaxError) throw new Error('Provider returned a quick completion that was not valid bounded JSON.')
    throw error
  }
  const choice = json?.choices?.[0]
  if (json?.error || choice?.finish_reason === 'error' || json?.finish_reason === 'error') throw new Error(`Provider error: ${providerErrorText(json.error ?? choice?.error ?? 'the response ended with finish_reason "error"', p.apiKey)}`)
  return scrubProviderCredential(choice?.message?.content ?? '', p.apiKey).trim()
  } catch (error) { throw scrubProviderFailure(error, p.apiKey) } finally { engine?.release?.() }
}
