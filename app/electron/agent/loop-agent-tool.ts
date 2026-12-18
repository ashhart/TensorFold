import { createHash, randomUUID } from 'node:crypto'
import { delegateTasks } from './delegate-task'
import { parseOracleArgs } from './oracle'
import { assertThreadChildSupported } from '../../shared/thread-child-policy'
import { botToolBlockReason } from '../../shared/bot-tool-policy'
import { outboundActionPreview } from './connector-action-safety'
import { toolLabel, isReadOnlyTool } from './tools'
import { webFetchNeedsApproval } from './web-fetch-vetting'
import { coerceToolArgs } from './tool-arg-coercion'
import { approvalPolicyScope, commandClass, externalEffectApprovalReason, requiresSavedApprovalPolicy } from './approval-policy'
import { fullAccessAutoAllows, riskBandForClassification } from './approval-risk'
import { normalizePlanSteps, planProgress, renderPlanTree, TODO_MUTATING_TOOLS } from './todo-tracker'
import { contextEpoch, estimateTextTokens, toolOutputSpillPath, TOOL_OUTPUT_MAX_CHARS } from './context-governance'
import { compressToolOutput } from './tool-output-compression'
import { wrapUntrustedToolOutput } from './loop-prompt'
import { DELEGATE_TASK_MAX_CONCURRENT, delegateChildToolSchemas, formatDelegateTaskResults, parseDelegateTaskArgs, runDelegateChild, runExplore, runOracle } from './loop-children'
import { NO_PROGRESS_TOOLS, THRASH_LIMIT, cancelledToolMutationPatch, executeRuntimeTool, isTruncatedToolCallArgs, noProgressNote, repeatGuardNote, searchLoopNote, toolApprovalReasonForMode, toolCadenceNote, toolCallSignature } from './loop-policy'
import type { LoopAgentContext, LoopToolTurn } from './loop-agent-context'
import type { TimelineItem, ToolCall } from './types'

export async function executeRequestedCall(context: LoopAgentContext, turn: LoopToolTurn, call: ToolCall): Promise<void> {
  const { step, finishReason, turnSchemas, turnBuiltinToolNames, recordToolResult } = turn
  const { deps, thread, provider, model, cwd, runId, signal, send, recovery, capturedChildBoundary, assertRequestAllowed, pluginRuntime, callbacksAllowed, recordRunImages, deadlineAt, guardPolicy, localActionGuardEnabled, localRepeatLimit, failCounts, repeatCounts, toolAttemptCounts, refreshableActionSignatures, mutatingActionSignatures, toolNameCounts, resultHashCounts, emitGuardWarning, state } = context
        if (signal.aborted) return
        recovery.begin(`tool:${call.id}`)
        let dispatchedMutation = false
        let toolConfirmed = false
        send({ type: 'lifecycle', phase: 'tool_start', ts: Date.now(), step, callId: call.id, tool: call.function.name })
        try {
        const matchedSchema = turnSchemas.find((schema: any) => schema.function?.name === call.function.name)
        if (!matchedSchema || deps.toolContext?.allowedToolNames && !deps.toolContext.allowedToolNames.includes(call.function.name)) {
          const output = `Tool ${call.function.name} is not available in this run's executable capability policy.`
          send({ type: 'item_add', item: { id: randomUUID(), kind: 'tool', tool: call.function.name, title: 'Tool blocked', state: 'denied', output, createdAt: Date.now() } })
          recordToolResult(call, call.function.name, output)
          return
        }
        let args: Record<string, any> = {}
        let argsParseFailed = false
        try { args = JSON.parse(call.function.arguments || '{}') } catch { args = {}; argsParseFailed = true }
        // Repair well-formed-but-mistyped args (e.g. a local model emitting "42" for a
        // number or "true" for a boolean) against this tool's actual schema. A tool with
        // no matching schema (genuinely malformed JSON, or an unrecognized name) is left
        // exactly as parsed.
        if (!argsParseFailed) {
          if (matchedSchema?.function?.parameters) args = coerceToolArgs(args, matchedSchema.function.parameters as Record<string, unknown>)
        }
        const botScopeBlock = botToolBlockReason(deps.toolContext?.currentThread?.bot ?? thread.bot, call.function.name, args, deps.toolContext?.allowedToolNames)
        if (botScopeBlock) {
          send({ type: 'item_add', item: { id: randomUUID(), kind: 'tool', tool: call.function.name, title: 'Tool blocked', state: 'denied', output: botScopeBlock, createdAt: Date.now() } })
          recordToolResult(call, call.function.name, botScopeBlock)
          return
        }
        if (['explore', 'delegate_task', 'oracle', 'launch_subagent', 'launch_subagents'].includes(call.function.name)) {
          try { assertThreadChildSupported(capturedChildBoundary); assertThreadChildSupported(thread) }
          catch (error) {
            const reason = error instanceof Error ? error.message : 'Secondary runtimes are unavailable for this conversation.'
            send({ type: 'item_add', item: { id: randomUUID(), kind: 'tool', tool: call.function.name, title: 'Tool blocked', state: 'denied', output: reason, createdAt: Date.now() } })
            recordToolResult(call, call.function.name, reason)
            return
          }
        }
        const { verb, target } = toolLabel(call.function.name, args)

        // The model hit its max output length mid tool-call, so the arguments JSON is genuinely
        // incomplete. Running with args={} would act on missing/wrong arguments; tell the model
        // plainly and skip execution so it can retry with a shorter response instead.
        if (isTruncatedToolCallArgs(argsParseFailed, finishReason)) {
          const truncItem: TimelineItem = { id: randomUUID(), kind: 'tool', tool: call.function.name, title: verb, state: 'error', output: 'Response was truncated (hit the max output length) before this tool call’s arguments finished streaming, so they could not be parsed. The tool was not run.', createdAt: Date.now() }
          send({ type: 'item_add', item: truncItem })
          recordToolResult(call, call.function.name, 'Your previous response was truncated (hit the max output length) before this tool call’s arguments finished streaming, so they could not be parsed and the tool was NOT run. Retry with a shorter response, or break the task into smaller steps.')
          return
        }

        const isVisualization = call.function.name === 'visualize'
        const approvalId = randomUUID()
        const item: TimelineItem = {
          id: approvalId,
          kind: isVisualization ? 'visualization' : 'tool',
          callId: call.id,
          approvalId,
          tool: call.function.name,
          title: verb,
          path: isVisualization ? undefined : target,
          command: call.function.name === 'run_command' ? args.command : undefined,
          args,
          state: 'pending',
          createdAt: Date.now(),
        }
        send({ type: 'item_add', item })

        const sig = toolCallSignature(call.function.name, args)
        const priorAttempts = toolAttemptCounts.get(sig) ?? 0
        // A warning in the tool result is only advice to the model. Local models
        // that ignore it must not execute the action again, including duplicate
        // requests in the same batch or repeated failures. Reserve before awaiting
        // approval/hooks so parallel calls cannot all see the same old count.
        if (localActionGuardEnabled) {
          if (state.repeatedActionStop || priorAttempts >= localRepeatLimit || (failCounts.get(sig) ?? 0) >= THRASH_LIMIT) {
            state.repeatedActionStop = true
            state.budgetStop = 'repeated action limit'
            recovery.pause('repeated_action', 'The repeated-action limit was reached; completed work is preserved and no further tools will run.')
            const output = 'Not run: the model kept requesting the same action after reaching the repeat limit. The run is stopping with a final summary.'
            send({ type: 'item_update', id: item.id, patch: { state: 'error', output } })
            emitGuardWarning('repeated-action-stop', '[guardrail] Stopped the model from repeating the same action again. Wrapping up without more tools.')
            recordToolResult(call, call.function.name, output)
            return
          }
          toolAttemptCounts.set(sig, priorAttempts + 1)
          const isVerification = call.function.name === 'run_command'
            && ['read-only', 'git-read', 'test', 'build'].includes(commandClass(String(args.command ?? '')))
          if (!mutatingActionSignatures.has(sig) && (isReadOnlyTool(call.function.name, deps.toolContext?.mcpTools, deps.approvalMode) || isVerification)) {
            refreshableActionSignatures.add(sig)
          }
        }

        // Explore is read-only, so run it and feed back the summary without approval.
        if (call.function.name === 'explore') {
          send({ type: 'item_update', id: item.id, patch: { state: 'running', title: 'Explore', path: undefined } })
          send({ type: 'status', status: 'tool' })
          let summary = ''
          try { summary = await runExplore(provider, model, cwd, String(args.query ?? args.task ?? ''), signal, deps.toolContext, assertRequestAllowed) }
          catch (e: any) { summary = `Explore failed: ${e?.message ?? e}` }
          // The run may have been cancelled mid-child. Don't record a fabricated result as if
          // it completed — reconcileOrphanedToolCalls() backfills an honest "interrupted" note,
          // matching the regular tool path's abort guard.
          if (signal.aborted) return
          send({ type: 'item_update', id: item.id, patch: { state: 'ok', title: 'Explore', output: summary } })
          recordToolResult(call, 'explore', wrapUntrustedToolOutput('explore', compressToolOutput({ tool: 'explore', output: summary, maxChars: 8_000, maxBytes: 24_000 }).content), true)
          return
        }

        // delegate_task: like explore, but runs MULTIPLE child research tasks in parallel
        // (up to 3 at once) via delegateTasks' concurrency-limited pool. Every child stays
        // read-only (the requested tool_names are filtered down to the known-safe set by
        // delegateChildToolSchemas), so — same as explore — this runs without an approval
        // prompt.
        if (call.function.name === 'delegate_task') {
          send({ type: 'item_update', id: item.id, patch: { state: 'running', title: 'Delegate task', path: undefined } })
          send({ type: 'status', status: 'tool' })
          const inputs = parseDelegateTaskArgs(args)
          let summary = ''
          if (!inputs.length) {
            summary = 'delegate_task requires at least one task.'
          } else {
            try {
              const results = await delegateTasks(inputs, {
                provider, model, cwd, signal,
                maxConcurrent: DELEGATE_TASK_MAX_CONCURRENT,
                runOneChild: async (input) => {
                  try {
                    const parentOffered = new Set<string>(turnSchemas.map((schema: any) => schema.function?.name).filter(Boolean))
                    const userTexts = thread.timeline.filter((entry) => entry.kind === 'user').map((entry) => entry.text ?? '')
                    const tools = delegateChildToolSchemas(input.toolNames, parentOffered)
                    const result = await runDelegateChild(provider, model, cwd, input.task, signal, tools, input.maxSteps, userTexts, deps.toolContext, assertRequestAllowed)
                    return { result }
                  } catch (e: any) {
                    return { result: '', error: e?.message ?? String(e) }
                  }
                },
              })
              summary = formatDelegateTaskResults(results)
            } catch (e: any) {
              summary = `delegate_task failed: ${e?.message ?? e}`
            }
          }
          // The run may have been cancelled mid-child. Don't record a fabricated result as if
          // it completed — reconcileOrphanedToolCalls() backfills an honest "interrupted" note,
          // matching the regular tool path's abort guard.
          if (signal.aborted) return
          send({ type: 'item_update', id: item.id, patch: { state: 'ok', title: 'Delegate task', output: summary } })
          recordToolResult(call, 'delegate_task', wrapUntrustedToolOutput('delegate_task', compressToolOutput({ tool: 'delegate_task', output: summary, maxChars: 8_000, maxBytes: 24_000 }).content), true)
          return
        }

        // oracle: an isolated, high-reasoning consult on one hard subproblem. Read-only (it can
        // only ground itself via the Explore toolset), so — like explore — it runs without an
        // approval prompt and feeds its recommendation back as the tool result.
        if (call.function.name === 'oracle') {
          send({ type: 'item_update', id: item.id, patch: { state: 'running', title: 'Oracle', path: undefined } })
          send({ type: 'status', status: 'tool' })
          const q = parseOracleArgs(args)
          let summary = ''
          if (!q) summary = 'oracle requires a question.'
          else { try { summary = await runOracle(provider, model, cwd, q, signal, deps.toolContext, assertRequestAllowed) } catch (e: any) { summary = `Oracle failed: ${e?.message ?? e}` } }
          if (signal.aborted) return
          send({ type: 'item_update', id: item.id, patch: { state: 'ok', title: 'Oracle', output: summary } })
          recordToolResult(call, 'oracle', wrapUntrustedToolOutput('oracle', compressToolOutput({ tool: 'oracle', output: summary, maxChars: 8_000, maxBytes: 24_000 }).content), true)
          return
        }

        // update_plan is a meta tool, so update the checklist without fs approval.
        if (call.function.name === 'update_plan') {
          const steps = normalizePlanSteps(args.steps)
          thread.plan = steps
          state.todoMutationsSincePlanTouch = 0
          if (thread.goal && !thread.goalStatus) thread.goalStatus = 'active'
          send({ type: 'plan', plan: steps, goalStatus: thread.goalStatus })
          const progress = planProgress(steps)
          send({ type: 'item_update', id: item.id, patch: { state: 'ok', title: 'Plan', path: undefined, output: renderPlanTree(steps), meta: `${progress.done}/${progress.total} done${progress.blocked ? ` · ${progress.blocked} blocked` : ''}` } })
          recordToolResult(call, 'update_plan', `Plan updated (${progress.done}/${progress.total} steps done${progress.blocked ? `, ${progress.blocked} blocked` : ''}).`)
          return
        }

        // Approval gate.
        // web_fetch to a host the user never typed can leak data in its URL, so it is gated.
        const unvettedFetch = call.function.name === 'web_fetch'
          && webFetchNeedsApproval(args, thread.timeline.filter((entry) => entry.kind === 'user').map((entry) => entry.text ?? ''))
        const isRead = isReadOnlyTool(call.function.name, deps.toolContext?.mcpTools, deps.approvalMode) && !unvettedFetch
        const approvalPolicy = approvalPolicyScope('tool', call.function.name, args)
        // A non-null reason forces the approval prompt even in Full Auto. Full Auto auto-runs
        // only the small safe-command class allowlist above; opaque or mutating shell still asks.
        const approvalReason = toolApprovalReasonForMode(call.function.name, args, deps.approvalMode)
        const requiresSavedPolicy = requiresSavedApprovalPolicy(approvalPolicy)
        let decision: 'allow' | 'allow_always' | 'deny' = 'allow'
        let denialOutput = 'Denied by user.'
        let approvalOutput = ''
        if (!isRead) {
          if (deps.approvalMode === 'readonly') {
            decision = 'deny'
            denialOutput = unvettedFetch
              ? 'Denied by read-only approval mode: web_fetch only reaches hosts the user typed. Ask the user to share the link.'
              : 'Denied by read-only approval mode.'
            approvalOutput = denialOutput
          } else if (requiresSavedPolicy && deps.approvalMode !== 'auto') {
            send({ type: 'item_update', id: item.id, patch: { state: 'awaiting', output: 'Package install commands require an active saved package-install policy. Choose Always to allow this exact command signature.' } })
            send({ type: 'status', status: 'awaiting' })
            send({ type: 'approval_request', callId: approvalId, itemId: item.id })
            decision = await deps.requestApproval(approvalId)
            if (decision === 'allow') {
              decision = 'deny'
              denialOutput = 'Package install was not run. Choose Always to create an active saved package-install policy for this exact command signature.'
              approvalOutput = denialOutput
            } else if (decision === 'allow_always') {
              approvalOutput = `Approved and saved as a policy. ${approvalPolicy.explanation}`
            }
          } else if (deps.approvalMode === 'auto') {
            // Full access: work that stays inside the sandbox runs unasked (see
            // fullAccessAutoAllows). Deletes, secrets, system control, remote shells,
            // git push, outbound connector actions, MCP and desktop/browser control
            // still prompt; a matching saved rule resolves those without a prompt.
            const kind: 'command' | 'connector' | 'tool' = call.function.name === 'run_command' ? 'command'
              : approvalPolicy.scope === 'connector' ? 'connector' : 'tool'
            const risk = riskBandForClassification(approvalPolicy.classification, kind)
            // An unvetted web_fetch leaves the sandbox with network access, so it takes the prompt path as well.
            if (!approvalReason && !unvettedFetch && fullAccessAutoAllows(kind, call.function.name, risk.band)) {
              decision = 'allow'
              approvalOutput = `Ran under Full access (${risk.reason}).`
            } else {
              // Medium/high/critical: fall through to the interactive path. A
              // saved rule matching this scope will auto-resolve (no prompt);
              // otherwise the user is asked. The risk reason is surfaced so the
              // user sees the band even when a rule auto-resolves.
              const outboundPreview = outboundActionPreview(call.function.name, args)
              const awaitingOutput = [outboundPreview?.text, approvalReason || risk.reason].filter(Boolean).join('\n') || undefined
              send({ type: 'item_update', id: item.id, patch: { state: 'awaiting', output: awaitingOutput } })
              send({ type: 'status', status: 'awaiting' })
              send({ type: 'approval_request', callId: approvalId, itemId: item.id })
              decision = await deps.requestApproval(approvalId)
              if (decision === 'allow') approvalOutput = `Approved via saved policy (${risk.reason}). ${approvalPolicy.explanation}`
              else if (decision === 'allow_always') approvalOutput = `Approved and saved as a policy. ${approvalPolicy.explanation}`
            }
          } else {
            // Safe outbound preview (VST-013): when this tool would SEND something through
            // a connector, the approval item shows exactly what leaves — target + bounded,
            // redacted content — so approving is a decision about the actual payload.
            const outboundPreview = outboundActionPreview(call.function.name, args)
            const awaitingOutput = [outboundPreview?.text, approvalReason].filter(Boolean).join('\n') || undefined
            send({ type: 'item_update', id: item.id, patch: { state: 'awaiting', output: awaitingOutput } })
            send({ type: 'status', status: 'awaiting' })
            send({ type: 'approval_request', callId: approvalId, itemId: item.id })
            decision = await deps.requestApproval(approvalId)
            if (decision === 'allow_always') approvalOutput = `Approved and saved as a policy. ${approvalPolicy.explanation}`
          }
        }

        if (decision === 'deny') {
          const timelineItem = thread.timeline.find((entry) => entry.id === item.id)
          const automaticPolicyOutput = typeof timelineItem?.output === 'string' && /Auto-denied by saved policy/i.test(timelineItem.output)
            ? timelineItem.output
            : null
          const output = automaticPolicyOutput ?? denialOutput
          send({ type: 'item_update', id: item.id, patch: { state: 'denied', output, approval: output } })
          recordToolResult(call, call.function.name, `${output} Stop and ask how to proceed.`)
          return
        }
        // Every future allow-always use re-enters requestApproval so the host can atomically
        // enforce workspace/project scope, expiry, and maxUses. No unbounded in-loop cache.

        send({ type: 'item_update', id: item.id, patch: { state: 'running', ...(approvalOutput ? { approval: approvalOutput } : {}) } })
        send({ type: 'status', status: 'tool' })
        // Plugin runtime v1 hook point: let loaded plugins inspect/rewrite args or block the
        // call entirely BEFORE it executes (electron/agent/plugin-runtime.ts). This runs after
        // the approval gate above so plugins never see a call the user/policy already denied.
        let toolArgs = args
        let pluginBlocked = false
        let pluginBlockReason: string | undefined
        if (pluginRuntime) {
          const preCall = await pluginRuntime.runPreToolCall(call.function.name, args)
          toolArgs = preCall.args
          pluginBlocked = preCall.blocked
          pluginBlockReason = preCall.blockReason
        }
        if (pluginBlocked) {
          // Mirror the existing deny-path pattern (~line 960 above): report the block as the
          // tool's output and skip execution, without treating it as a user/policy denial.
          const output = pluginBlockReason || 'Blocked by a plugin.'
          send({ type: 'item_update', id: item.id, patch: { state: 'denied', output, approval: output } })
          recordToolResult(call, call.function.name, `${output} Stop and ask how to proceed.`)
          return
        }
        // Approval mode never weakens the execution boundary. Full Auto changes which calls need
        // a prompt; commands still run through the same sandbox profile as every other mode.
        // Re-check abort after the approval/plugin gate resolved: the user may have
        // cancelled during the approval wait. A non-mutating call that already got
        // past the gate still shouldn't run after a cancel — the run is ending.
        if (signal.aborted) {
          const output = 'Cancelled before execution.'
          send({ type: 'item_update', id: item.id, patch: { state: 'error', output } })
          recordToolResult(call, call.function.name, `${output} Stop and ask how to proceed.`)
          return
        }
        if (call.function.name === 'ask_user') send({ type: 'status', status: 'awaiting' })
        const questionDeadline = call.function.name === 'ask_user' && deadlineAt ? AbortSignal.timeout(Math.max(1, Math.ceil(deadlineAt - Date.now()))) : undefined
        const toolSignal = questionDeadline ? AbortSignal.any([signal, questionDeadline]) : signal
        dispatchedMutation = !isReadOnlyTool(call.function.name, deps.toolContext?.mcpTools, deps.approvalMode)
        if (dispatchedMutation) recovery.markMutating(`tool:${call.id}`)
        const result = await executeRuntimeTool(pluginRuntime, call.function.name, toolArgs, { cwd, ...deps.toolContext, currentThread: thread, signal: toolSignal, userQuestionRunId: runId, userQuestionItemId: item.id }, turnBuiltinToolNames)
        // The timeout is authoritative even when the wall clock is still before its deadline.
        if (questionDeadline?.aborted && !signal.aborted) state.budgetStop = 'time budget'
        toolConfirmed = true
        const confirmedControlledCommand = call.function.name === 'run_command' && turnBuiltinToolNames.has(call.function.name) && ['read-only', 'git-read', 'test', 'build'].includes(commandClass(String(toolArgs.command ?? ''))) && /^exit -?\d+(?:\s|·|$)/.test(result.meta ?? '')
        const uncertainFailure = dispatchedMutation && !result.ok && (!turnBuiltinToolNames.has(call.function.name) || !!externalEffectApprovalReason(call.function.name, toolArgs) || call.function.name === 'run_command' && !confirmedControlledCommand && (deps.toolContext?.allowSandboxNetwork === true || deps.toolContext?.backend?.kind === 'ssh'))
        recovery.toolCompleted(dispatchedMutation, result.ok, uncertainFailure)
        if (uncertainFailure) {
          state.uncertainActionStop = true
          recovery.pause('tool_uncertain', 'A dispatched action did not confirm its outcome; the run is paused before any replay or further tool action.')
        }
        // Plugin runtime v1 hook point: observation-only, fire-and-forget in spirit but awaited
        // so a plugin's error can never propagate uncaught (runPostToolCall already isolates
        // each plugin's hook in its own try/catch, per electron/agent/plugin-runtime.ts).
        await pluginRuntime.runPostToolCall(call.function.name, toolArgs, result)
        if (TODO_MUTATING_TOOLS.has(call.function.name)) state.todoMutationsSincePlanTouch++
        // The run may have been cancelled while this tool call was in flight. Do not record a
        // normal completed result; retain only explicit partial-mutation evidence for recovery.
        // reconcileOrphanedToolCalls() still backfills the model-side interrupted tool result.
        if (signal.aborted) {
          const mutationPatch = cancelledToolMutationPatch(result)
          if (mutationPatch) send({ type: 'item_update', id: item.id, patch: mutationPatch })
          recordToolResult(call, call.function.name, wrapUntrustedToolOutput(call.function.name, `Operation settled after Stop. Confirmed result: ${result.ok ? 'completed' : 'failed or uncertain'}. Do not replay automatically.\n${compressToolOutput({ tool: call.function.name, output: result.output, args: toolArgs, ok: result.ok }).content}`), true)
          return
        }
        if (callbacksAllowed() && deps.auditToolCall) {
          await deps.auditToolCall({ tool: call.function.name, args: toolArgs, resultOk: result.ok, output: result.output })
        }

        const subAgentPatch = result.subAgent ? {
          subAgent: result.subAgent,
          subAgentId: result.subAgent.id,
          parentAgentId: result.subAgent.parent.kind === 'agent' ? result.subAgent.parent.id : undefined,
          status: result.subAgent.status,
          args: {
            ...args,
            agentId: result.subAgent.id,
            subAgentId: result.subAgent.id,
            name: result.subAgent.name,
            task: result.subAgent.task,
            status: result.subAgent.status,
            result: result.subAgent.result,
            error: result.subAgent.error,
            parentAgentId: result.subAgent.parent.kind === 'agent' ? result.subAgent.parent.id : undefined,
          },
        } : {}

        // Model-only excerpts keep diagnostic evidence and exact source spans.
        // The human timeline, audit callback and loop fingerprints retain raw output.
        // Managed spills still support paging the full output outside the repository.
        let spillRelPath: string | null = null
        let spillWritten = false
        if (!thread.incognito && !thread.phoneLocalOnly && !thread.googleLocalOnly && result.output.length > TOOL_OUTPUT_MAX_CHARS) {
          spillRelPath = toolOutputSpillPath(runId, ++state.spillSeq, call.function.name)
          try {
            if (deps.toolContext?.writeManagedOutput) {
              spillRelPath = await deps.toolContext.writeManagedOutput(spillRelPath, result.output)
              spillWritten = true
            }
          } catch { /* fail-open */ }
        }
        const bounded = compressToolOutput({ tool: call.function.name, output: result.output, args: toolArgs, ok: result.ok, meta: result.meta, spillRef: spillWritten ? spillRelPath : null })
        if (bounded.compressed) {
          ;(thread.contextFragments ??= []).push({
            source: 'tool_output', priority: 'normal', epoch: contextEpoch(thread),
            chars: bounded.content.length, estTokens: estimateTextTokens(bounded.content),
            truncated: true, originalChars: bounded.originalChars,
            ...(spillWritten && spillRelPath ? { note: spillRelPath } : {}),
          })
          if (thread.contextFragments.length > 50) thread.contextFragments = thread.contextFragments.slice(-50)
        }

        send({
          type: 'item_update',
          id: item.id,
          patch: { state: result.ok ? 'ok' : 'error', output: result.output, visualization: result.visualization, diff: result.diff, changedPaths: result.changedPaths, meta: result.meta, title: result.title || verb, path: result.path ?? (isVisualization ? undefined : target), command: result.command, appAction: result.appAction, ...(result.artifacts ? { artifacts: result.artifacts } : {}), ...(result.documentEvidence?.length ? { documentEvidence: result.documentEvidence } : {}), ...subAgentPatch },
        })

        // Feed the model its bounded view, inside the existing untrusted boundary.
        const truncated = bounded.content
        // Anti-thrash: if this exact call keeps failing, tell the model to stop repeating it.
        let toolContent = truncated
        if (result.ok) {
          // A real workspace mutation makes explicit reads/verification useful
          // again. Writes, opaque plugin/MCP actions, and any command that ever
          // reported mutations retain lifetime counts, including alternating A/B
          // writes that would otherwise keep resetting each other.
          if (result.changedPaths?.length) {
            mutatingActionSignatures.add(sig)
            refreshableActionSignatures.delete(sig)
            for (const priorSig of refreshableActionSignatures) {
              toolAttemptCounts.delete(priorSig)
              failCounts.delete(priorSig)
              repeatCounts.delete(priorSig)
            }
            resultHashCounts.clear()
          }
          failCounts.delete(sig)
          const repeats = (repeatCounts.get(sig) ?? 0) + 1
          repeatCounts.set(sig, repeats)
          const note = repeatGuardNote(repeats, guardPolicy?.repeatLimit)
          emitGuardWarning(`repeat:${sig}`, note)
          if (note) toolContent = `${toolContent}${note}`
        } else {
          const n = (failCounts.get(sig) ?? 0) + 1
          failCounts.set(sig, n)
          if (n >= THRASH_LIMIT) toolContent = `${truncated}\n\n[guardrail] This exact action has failed ${n} times in a row. Do not repeat it. Change your approach or explain the blocker to the user.`
        }
        // Reworded-search guard: reword-and-retry searches dodge the exact-signature
        // guard above, so cap search-type tools by name regardless of their arguments.
        const nameCount = (toolNameCounts.get(call.function.name) ?? 0) + 1
        toolNameCounts.set(call.function.name, nameCount)
        const searchNote = searchLoopNote(call.function.name, nameCount, guardPolicy?.searchLimit)
        emitGuardWarning(`search:${call.function.name}`, searchNote)
        if (searchNote) toolContent = `${toolContent}${searchNote}`
        // Broad name-based cadence backstop for any non-search tool whose args the
        // model keeps varying (so the exact-signature + search guards both miss it).
        else {
          const cadenceNote = toolCadenceNote(call.function.name, nameCount, guardPolicy?.toolCadenceLimit)
          emitGuardWarning(`cadence:${call.function.name}`, cadenceNote)
          if (cadenceNote) toolContent = `${toolContent}${cadenceNote}`
        }
        // No-progress guard: the guards above all count CALLS, so a model that keeps
        // issuing the same idempotent read/search and gets the SAME result back each
        // time slips past them. Hash the result per (tool+args) signature and nudge
        // once an identical result repeats — only for read-only/idempotent tools, only
        // on byte-identical output. Append-only; never blocks the call.
        if (result.ok && NO_PROGRESS_TOOLS.has(call.function.name)) {
          const resultHash = createHash('sha1').update(result.output).digest('hex')
          const progressKey = `${sig}|${resultHash}`
          const priorCount = resultHashCounts.get(progressKey) ?? 0
          resultHashCounts.set(progressKey, priorCount + 1)
          const progressNote = noProgressNote(call.function.name, priorCount, guardPolicy?.noProgressLimit)
          emitGuardWarning(`no-progress:${progressKey}`, progressNote)
          if (progressNote) toolContent = `${toolContent}${progressNote}`
        }
        recordToolResult(call, call.function.name, recordRunImages(wrapUntrustedToolOutput(call.function.name, toolContent), result.images), true)
        } finally {
          if (dispatchedMutation && !toolConfirmed) recovery.toolUncertain()
          recovery.end(`tool:${call.id}`)
          send({ type: 'lifecycle', phase: 'tool_end', ts: Date.now(), step, callId: call.id, tool: call.function.name })
        }
      }
