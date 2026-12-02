import { randomUUID } from 'node:crypto'
import { streamChat } from './openai'
import { createSteeringChannel, providerSupportsLiveSteering, runSteerCuePump, createHomegrownSteerWatcher, type HomegrownSteerWatcher } from './steering'
import { failedRequestDelivery } from './run-recovery/policy'
import { estimateTokens, kfmt } from './compaction'
import { recordModelCall } from './turn-stats'
import { compactThread } from './loop-compaction'
import { LOOP_CHECK_MIN, LOOP_CHECK_STRIDE, MAX_TEXT_LOOP_BREAKS, MAX_STEER_RESTARTS, STREAM_MAX_RETRIES, abortableDelay, compactionMadeProgress, detectTextLoop, isDelegatedTransport, serverEfforts, streamRetryDecision } from './loop-policy'
import type { LoopAgentContext, LoopModelTurnResult } from './loop-agent-context'
import type { AgentCue, ApiMessage, CompactionLedgerEntry, TimelineItem, ToolCall } from './types'

export async function runModelTurn(context: LoopAgentContext, step: number): Promise<LoopModelTurnResult> {
  const { deps, thread, provider, model, cwd, signal, persist, send, recovery, turnStats, assertRequestAllowed, messagesForModel, modelToolSchemas, callbacksAllowed, memoryPolicy, autoCompact, contextLimit, deadlineAt, textLoopBreakerEnabled, state } = context
      let assistantItem: TimelineItem | null = null
      let reasoningItem: TimelineItem | null = null
      let content = ''
      let reasoning = ''
      let toolCalls: ToolCall[] = []
      let finishReason: string | null = null
      // Intra-generation doom-loop breaker (#63 follow-up): a local model can stream
      // the same line/block forever. Watch the accumulated text and abort the stream
      // (own controller so the model server actually stops) the moment it collapses
      // into repetition. Throttled so the check costs nothing on healthy generations.
      let loopBroken = false

      // Transient-error resilience: a flaky provider can drop the stream mid-turn
      // (429 / 5xx / ECONNRESET / "overloaded") — the user's "stops after 30s".
      // Wrap the stream creation + consumption so a transient failure retries the
      // SAME turn with a jittered backoff, a context-overflow compacts then retries,
      // and any other error fails cleanly (rethrown) exactly as before. Each attempt
      // resets the streamed item + accumulators so a retry never double-emits the
      // partial answer the dropped attempt already streamed.
      let compactRetries = 0
      const effortKey = `${provider.id}\n${model}\n${deps.reasoningEffort}`
      let serverEffort = serverEfforts.get(effortKey)

      // Live mid-turn steering (VST-033): when the turn is delegated to an engine whose
      // protocol takes mid-turn input (codex turn/steer, claude stream-json stdin, pi rpc
      // steer), pump queued user cues into the live session instead of holding them for
      // the follow-up turn. The channel spans retry attempts — between attempts no
      // consumer is connected, so cues simply stay queued.
      const steerChannel = providerSupportsLiveSteering(provider) && deps.drainCues && deps.waitForCue
        ? createSteeringChannel()
        : undefined
      const steerPumpAbort = new AbortController()
      if (steerChannel) {
        void runSteerCuePump({
          channel: steerChannel,
          signal: AbortSignal.any([signal, steerPumpAbort.signal]),
          waitForCue: deps.waitForCue!,
          drainCues: () => (deps.drainCues!() ?? []).map((cue) => ({ itemId: cue.itemId, text: cue.text })),
          onSteered: (cue) => {
            // Transcript fidelity: the steer reached the engine's own session, so exports,
            // forks, and handoffs must carry it too.
            thread.apiMessages.push({
              role: 'user',
              content: `[Live steer from the user, delivered into the running engine turn. It has already been applied.]\n${cue.text}`,
            })
            send({ type: 'item_update', id: cue.itemId, patch: { state: 'ok', meta: 'steered' } })
            persist()
          },
          onRejected: (cue) => {
            send({ type: 'item_update', id: cue.itemId, patch: { state: 'denied', meta: 'not applied — send again' } })
          },
        })
      }

      // Homegrown-loop live steering (VST-047). The chat-completions endpoint is a
      // sealed POST so we can't inject mid-stream; instead, a cue during an active
      // stream aborts it, appends the cue to apiMessages, and re-requests the turn.
      // Only active when the delegated channel above isn't (i.e. this is the owned
      // /chat/completions loop) and the runtime wired the cue seam.
      const homegrownSteerEligible = !steerChannel && !!deps.drainCues && !!deps.waitForCue
      let steerRestartsThisTurn = 0
      let homegrownSteer: HomegrownSteerWatcher | undefined

      for (let attempt = 1; ; attempt++) {
        if (signal.aborted) break
        if (deadlineAt && Date.now() >= deadlineAt) { state.budgetStop = 'time budget'; break }
        // Reset per-attempt streaming state. If a prior attempt already streamed a
        // partial assistant/reasoning item to the UI before the socket dropped, clear
        // its text so the retry's output replaces (not appends to) the abandoned partial.
        if (assistantItem) send({ type: 'item_update', id: assistantItem.id, patch: { text: '' } })
        if (reasoningItem) send({ type: 'item_update', id: reasoningItem.id, patch: { text: '' } })
        assistantItem = null
        reasoningItem = null
        content = ''
        reasoning = ''
        toolCalls = []
        finishReason = null
        loopBroken = false
        let lastLoopCheckLen = 0
        // Own controller so the intra-generation loop breaker can stop the model server.
        const streamAbort = new AbortController()
        // Enforce the existing wall budget inside a generation, even if the
        // provider sends no tokens. Checking only between steps leaves a stalled
        // or never-ending first response outside that budget.
        const streamDeadline = deadlineAt
          ? AbortSignal.timeout(Math.max(1, Math.min(2_147_483_647, Math.ceil(deadlineAt - Date.now()))))
          : undefined
        const requestSignal = AbortSignal.any([signal, streamAbort.signal, ...(streamDeadline ? [streamDeadline] : [])])
        // Start a fresh homegrown-steer watcher for THIS attempt. On first cue it
        // fires streamAbort (which the SSE reader observes) and surfaces the cues.
        // Reset per attempt so a re-request after a steer gets a fresh watcher.
        homegrownSteer = homegrownSteerEligible && steerRestartsThisTurn < MAX_STEER_RESTARTS
          ? createHomegrownSteerWatcher({
              signal: AbortSignal.any([signal, streamAbort.signal]),
              waitForCue: deps.waitForCue!,
              drainCues: () => (deps.drainCues!() ?? []).map((cue) => ({ itemId: cue.itemId, text: cue.text })),
              onSteer: () => { streamAbort.abort() },
            })
          : undefined

        const recoveryOperationId = `model:${step}:${attempt}`
        let recoveryOperationStarted = false
        const apiStartedAt = Date.now()
        try {
          const preparedMessages = messagesForModel()
          const preparedTools = modelToolSchemas()
          recovery.begin(recoveryOperationId)
          recoveryOperationStarted = true
          recovery.requestStarted()
        send({ type: 'lifecycle', phase: 'model_start', ts: Date.now(), step })
        callbacksAllowed() && deps.observe?.('api.request', { provider: provider.id, model, attempt })
        const stream = streamChat({
          assertRequestAllowed,
          provider,
          baseUrl: provider.baseUrl,
          apiKey: provider.apiKey,
          model,
          requireProviderFinish: true,
          messages: preparedMessages,
          tools: preparedTools,
          temperature: deps.temperature,
          reasoningEffort: deps.reasoningEffort,
          serverReasoningEffort: serverEffort,
          serviceTier: deps.serviceTier,
          approvalMode: deps.approvalMode,
          // delegated CLIs only: key the resumable session (pool) to this thread, and seed it
          // with whatever resume cursor was persisted from a prior turn/app run.
          threadId: thread.id,
          codexResumeCursor: thread.codexResumeCursor,
          claudeResumeCursor: thread.claudeResumeCursor,
          openCodeResumeCursor: thread.openCodeResumeCursor,
          piResumeCursor: thread.piResumeCursor,
          cursorResumeCursor: thread.cursorResumeCursor,
          steering: steerChannel,
          cwd,
          signal: requestSignal,
        })

          for await (const chunk of stream) {
            if (signal.aborted) break
            if (chunk.type === 'content' || chunk.type === 'reasoning' || chunk.type === 'tool_calls') recovery.requestOutput()
            if (streamDeadline?.aborted) { state.budgetStop = 'time budget'; break }
            if (chunk.type === 'codex_resume_cursor') {
              // Persist so the NEXT turn (or a future app run, after the pooled session has
              // idled out / the app restarted) can resume this exact codex thread instead of
              // starting fresh and losing its server-side context.
              thread.codexResumeCursor = { threadId: chunk.threadId }
              continue
            }
            if (chunk.type === 'claude_resume_cursor') {
              thread.claudeResumeCursor = { sessionId: chunk.sessionId }
              continue
            }
            if (chunk.type === 'opencode_resume_cursor') {
              thread.openCodeResumeCursor = { sessionId: chunk.sessionId }
              continue
            }
            if (chunk.type === 'pi_resume_cursor') {
              thread.piResumeCursor = { sessionId: chunk.sessionId }
              continue
            }
            if (chunk.type === 'cursor_resume_cursor') {
              thread.cursorResumeCursor = { sessionId: chunk.sessionId }
              continue
            }
            if (chunk.type === 'notice') {
              send({ type: 'item_add', item: { id: randomUUID(), kind: 'notice', text: chunk.text, createdAt: Date.now() } })
              continue
            }
            if (chunk.type === 'provider_rate_limits') {
              // Real codex account rate limits (VST-037): hand to the host to persist a
              // provider-status snapshot for the picker + doctor. Metadata, not output.
              deps.onProviderRateLimits?.({ providerId: provider.id, accountId: thread.providerAccountId ?? null, snapshot: chunk.snapshot })
              continue
            }
            if (chunk.type === 'usage') {
              recordModelCall(turnStats, chunk)
              continue
            }
            if (chunk.type === 'reasoning') {
              if (!reasoningItem) {
                reasoningItem = { id: randomUUID(), kind: 'reasoning', text: '', createdAt: Date.now() }
                send({ type: 'item_add', item: reasoningItem })
              }
              reasoning += chunk.text
              send({ type: 'item_delta', id: reasoningItem.id, field: 'text', chunk: chunk.text })
            } else if (chunk.type === 'content') {
              if (!assistantItem) {
                assistantItem = { id: randomUUID(), kind: 'assistant', text: '', createdAt: Date.now() }
                state.lastAssistantId = assistantItem.id
                send({ type: 'item_add', item: assistantItem })
                send({ type: 'status', status: 'streaming' })
              }
              content += chunk.text
              send({ type: 'item_delta', id: assistantItem.id, field: 'text', chunk: chunk.text })
            } else if (chunk.type === 'tool_calls') {
              toolCalls = chunk.toolCalls
            } else if (chunk.type === 'finish') {
              finishReason = chunk.reason
            }

            // Throttled repetition check for small/local providers. Frontier and delegated CLI
            // models can legitimately restate planning text or stream verbose reasoning; cutting
            // those turns is worse than the rare cost of letting them finish naturally.
            const grown = content.length + reasoning.length
            if (grown >= LOOP_CHECK_MIN && grown - lastLoopCheckLen >= LOOP_CHECK_STRIDE) {
              lastLoopCheckLen = grown
              if (textLoopBreakerEnabled && (detectTextLoop(content) || detectTextLoop(reasoning))) {
                loopBroken = true
                streamAbort.abort()
                break
              }
            }
          }
          if (!signal.aborted && !loopBroken && !streamDeadline?.aborted) recovery.requestComplete()
          // Stream consumed without throwing → this attempt succeeded; stop retrying.
          // (The finally below retires the steer watcher and harvests its cues.)
          // ok: a user abort breaks the for-await without throwing, so gate on the
          // run signal to avoid counting a cancelled attempt as a success.
          callbacksAllowed() && deps.observe?.('api.response', { provider: provider.id, model, attempt, ok: !signal.aborted, ms: Date.now() - apiStartedAt, chars: content.length + reasoning.length })
          break
        } catch (e: any) {
          if (streamDeadline?.aborted && !signal.aborted) { state.budgetStop = 'time budget'; break }
          // Homegrown-loop steer (VST-047): a cue arrived mid-stream and the
          // watcher aborted this attempt. Fold the cue into apiMessages and
          // re-request the turn from the top (fresh attempt, not a retry). This
          // must precede the loopBroken/user-abort checks because the steer
          // abort is deliberate, not a failure or a cancellation.
          if (homegrownSteer?.requested && !signal.aborted) {
            const cues = homegrownSteer.cues
            homegrownSteer = undefined
            if (cues.length) {
              steerRestartsThisTurn++
              send({ type: 'item_add', item: { id: randomUUID(), kind: 'notice', text: `Restarting turn to apply your guide${steerRestartsThisTurn > 1 ? ` (${steerRestartsThisTurn}×)` : ''}…`, createdAt: Date.now() } })
              // Mirror drainLiveCues: append as a user message + mark each cue applied.
              thread.apiMessages.push({
                role: 'user',
                content: `[Live guide from the user, queued while this run was active. Apply it now and continue the same run.]\n${cues.map((c) => c.text).join('\n')}`,
              })
              for (const cue of cues) send({ type: 'item_update', id: cue.itemId, patch: { state: 'ok', meta: 'steered · turn restarted' } })
              persist()
              // Reset attempt so the re-request is a fresh turn, not a retry that
              // counts against STREAM_MAX_RETRIES. The for-loop's `attempt++`
              // makes the next iteration attempt=2, which is fine — it's a clean
              // re-request with no backoff or retry classification.
              attempt = 0
              continue
            }
          }
          // Aborting our own stream to break a repetition loop throws — that is a
          // successful break, not a provider failure, so don't retry it.
          if (loopBroken && !signal.aborted) break
          // A real user abort propagates unchanged.
          if (signal.aborted) throw e

          const delivery = recoveryOperationStarted ? failedRequestDelivery(e, !!(content || reasoning || toolCalls.length)) : 'not_sent'
          recovery.requestFailed(delivery)
          if (!recoveryOperationStarted) throw e
          const action = streamRetryDecision(e, attempt, { compactRetries, canCompact: autoCompact && contextLimit > 0, delegated: isDelegatedTransport(provider.transport), acceptance: { delivery, visibleOutput: !!(content || reasoning || toolCalls.length) }, effortRetried: serverEffort != null })
          // The server refused the reasoning effort and named the levels it takes: resend once with the nearest.
          if (action.kind === 'effort') {
            serverEffort = action.effort
            serverEfforts.set(effortKey, action.effort)
            send({ type: 'item_add', item: { id: randomUUID(), kind: 'notice', text: `The server refused that reasoning effort; sending ${action.effort}, the nearest level it takes.`, createdAt: Date.now() } })
            attempt = 0
            continue
          }
          // Context overflow: compact the transcript, then retry the same turn. Capped
          // (inside streamRetryDecision) so an irreducibly-large prompt fails instead of
          // compacting forever.
          if (action.kind === 'compact') {
            compactRetries++
            const noticeId = randomUUID()
            send({ type: 'item_add', item: { id: noticeId, kind: 'notice', text: 'Context too large for the model — compacting and retrying…', createdAt: Date.now() } })
            send({ type: 'status', status: 'thinking' })
            const beforeTokens = estimateTokens(thread.apiMessages)
            let entry: CompactionLedgerEntry | null = null
            try { entry = await compactThread(thread, provider, model, requestSignal, 'auto', deps.onMemoryHarvest, memoryPolicy, assertRequestAllowed) } catch { /* handled as no progress below */ }
            if (streamDeadline?.aborted && !signal.aborted) { state.budgetStop = 'time budget'; break }
            const afterTokens = estimateTokens(thread.apiMessages)
            if (!compactionMadeProgress(entry, beforeTokens, afterTokens)) {
              send({ type: 'item_update', id: noticeId, patch: { text: 'Context overflow could not be compacted safely. The turn was not retried with the same oversized payload.' } })
              persist()
              throw e
            }
            send({ type: 'item_update', id: noticeId, patch: { text: `Context compacted after an overflow (~${kfmt(beforeTokens)} -> ~${kfmt(afterTokens)} tokens) — retrying the turn.` } })
            persist()
            if (signal.aborted) break
            continue
          }
          // Transient: retry the same turn after a jittered backoff, up to the cap.
          if (action.kind === 'retry') {
            send({ type: 'item_add', item: { id: randomUUID(), kind: 'notice', text: `Provider hiccup (${action.reason}) — retrying in ${(action.delayMs / 1000).toFixed(1)}s (attempt ${attempt} of ${STREAM_MAX_RETRIES}).`, createdAt: Date.now() } })
            send({ type: 'status', status: 'thinking' })
            await abortableDelay(action.delayMs, requestSignal)
            if (signal.aborted) break
            // The monotonic timer is authoritative after backoff; Date.now can
            // still be just before the deadline or move back during clock sync.
            // Never dispatch another tool-enabled request after that timer fired.
            if (streamDeadline?.aborted) { state.budgetStop = 'time budget'; break }
            continue
          }
          // Not retryable, or retries exhausted → fail cleanly (outer catch surfaces it),
          // exactly as the loop did before this resilience wrapper existed. First persist
          // any partial assistant text already streamed to the UI so thread.apiMessages
          // matches the rendered timeline; otherwise the next request's history diverges
          // from what the user saw.
          if (content) thread.apiMessages.push({ role: 'assistant', content })
          callbacksAllowed() && deps.observe?.('api.response', { provider: provider.id, model, attempt, ok: false, ms: Date.now() - apiStartedAt, message: String((e as Error)?.message ?? e) })
          steerPumpAbort.abort()
          throw e
        } finally {
          if (recoveryOperationStarted) recovery.end(recoveryOperationId)
          // Retire this attempt's steer watcher on EVERY exit path (success, retry,
          // compact, fail). A live watcher keeps polling the thread's cue seam: it can
          // eat a cue meant for the next attempt (parked in its unclaimed set, already
          // out of the host queue) or leak past run end and drain the NEXT run's cues.
          if (homegrownSteer) {
            homegrownSteer.stop()
            // Cue-loss recovery: cues drained and armed for a steer the stream never
            // consumed (finished or failed first) are already out of the host queue, so
            // re-inject them into apiMessages — the same shape drainLiveCues uses
            // between steps. (unclaimedCues is a runtime seam off the public type.)
            const unclaimedSteerCues = (homegrownSteer as any)?.unclaimedCues as AgentCue[] | undefined
            if (unclaimedSteerCues?.length) {
              for (const cue of unclaimedSteerCues) {
                thread.apiMessages.push({
                  role: 'user',
                  content: `[Live guide from the user, queued while this run was active. Apply it now and continue the same run.]\n${cue.text}`,
                })
                send({ type: 'item_update', id: cue.itemId, patch: { state: 'ok', meta: 'applied · turn ended first' } })
              }
              persist()
            }
          }
        }
      }
      // The delegated turn (and any retries of it) is over — release the cue pump so
      // late cues take the normal between-steps path instead of a dead channel.
      steerPumpAbort.abort()
      send({ type: 'lifecycle', phase: 'model_end', ts: Date.now(), step })

      if (state.budgetStop === 'time budget') {
        if (assistantItem) send({ type: 'item_update', id: assistantItem.id, patch: { text: content, meta: 'stopped — time limit' } })
        if (reasoningItem) send({ type: 'item_update', id: reasoningItem.id, patch: { text: reasoning, meta: 'stopped — time limit' } })
        if (content) thread.apiMessages.push({ role: 'assistant', content })
        persist()
        return { action: 'break', toolCalls, finishReason, content }
      }

      if (reasoningItem) send({ type: 'item_update', id: reasoningItem.id, patch: { text: reasoning } })

      if (loopBroken) {
        // The model degenerated into repetition. Keep only a trimmed head so the
        // transcript history isn't polluted, then nudge it to answer concisely.
        // If it keeps looping, end the run instead of nudging forever.
        state.textLoopBreaks++
        const head = content.slice(0, 1200)
        if (assistantItem) send({ type: 'item_update', id: assistantItem.id, patch: { text: head, meta: 'stopped — repeating itself' } })
        if (reasoningItem) send({ type: 'item_update', id: reasoningItem.id, patch: { text: reasoning.slice(0, 1200), meta: 'stopped — repeating itself' } })
        thread.apiMessages.push({ role: 'assistant', content: head || '[stopped: the response began repeating itself]' })
        if (state.textLoopBreaks >= MAX_TEXT_LOOP_BREAKS) {
          recovery.pause('repeated_output', 'The model repeatedly emitted the same text; this run is paused and its existing budgets have not been reset.')
          send({ type: 'item_add', item: { id: randomUUID(), kind: 'notice', text: 'The model kept repeating itself, so the run was stopped. Try a different (or larger) model, or rephrase the request.', createdAt: Date.now() } })
          state.completedNaturally = true; persist(); return { action: 'break', toolCalls, finishReason, content }
        }
        send({ type: 'item_add', item: { id: randomUUID(), kind: 'notice', text: 'Caught the model repeating itself and stopped that turn. Nudging it to answer concisely…', createdAt: Date.now() } })
        thread.apiMessages.push({ role: 'user', content: '[guardrail] Your previous response began repeating the same lines over and over and was cut off. Do NOT repeat yourself. Give the user a single, concise final answer now. If you genuinely need more information, call exactly one tool — do not restate a checklist, plan, or your reasoning.' })
        send({ type: 'status', status: 'thinking' })
        persist(); return { action: 'continue', toolCalls, finishReason, content }
      }

      if (assistantItem) send({ type: 'item_update', id: assistantItem.id, patch: { text: content } })

      // Record the assistant turn in API history.
      // content may only be null beside tool_calls; a reasoning-only or empty reply stores ''.
      const assistantMsg: ApiMessage = { role: 'assistant', content: content || (toolCalls.length ? null : '') }
      if (toolCalls.length) assistantMsg.tool_calls = toolCalls
      thread.apiMessages.push(assistantMsg)

      if (signal.aborted) return { action: 'break', toolCalls, finishReason, content }

  return { action: 'next', toolCalls, finishReason, content }
}
