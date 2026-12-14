import { streamChat } from './openai'
import { assertThreadChildSupported } from '../../shared/thread-child-policy'
import { executeTool, TOOL_SCHEMAS, isReadOnlyTool, type ToolContext, type ToolResult } from './tools'
import { webFetchNeedsApproval } from './web-fetch-vetting'
import { coerceToolArgs } from './tool-arg-coercion'
import { buildOracleUserMessage, buildOracleSystemPrompt, type OracleQuery } from './oracle'
import { renderTranscript } from './compaction'
import { compressToolOutput, rememberPreparedToolOutput } from './tool-output-compression'
import { ensureTensorFoldStudioStylePrompt } from './prompt-style'
import { wrapUntrustedToolOutput } from './loop-prompt'
import type { DelegateTaskInput } from './delegate-task'
import type { LoopToolSchema } from './loop-agent-context'
import type { ApiMessage, Provider, Thread, ToolCall } from './types'

// Goal Mode verifier: judge whether the goal is fully achieved from the recent transcript.
export async function verifyGoal(provider: Provider, model: string, thread: Thread, signal: AbortSignal, assertRequestAllowed?: () => void): Promise<{ done: boolean; note: string }> {
  assertRequestAllowed?.()
  const transcript = renderTranscript(thread.apiMessages.slice(-14))
  const sys = ensureTensorFoldStudioStylePrompt('You are a strict verifier for an AI coding agent. Given a GOAL and the recent work, decide if the goal is FULLY achieved and verified (not just attempted). Reply on ONE line, starting with either "DONE: <one-sentence reason>" or "CONTINUE: <what is still missing>".')
  let out = ''
  try {
    for await (const ch of streamChat({ provider, baseUrl: provider.baseUrl, apiKey: provider.apiKey, model, messages: [{ role: 'system', content: sys }, { role: 'user', content: `GOAL\n${thread.goal}\n\nRECENT WORK\n${transcript}` }], temperature: 0.1, approvalMode: 'readonly', cwd: thread.cwd, signal, assertRequestAllowed })) {
      if (ch.type === 'content') out += ch.text
    }
  } catch { assertRequestAllowed?.(); return { done: false, note: 'verification failed; continuing' } }
  const t = out.trim()
  const done = /^\s*done\b/i.test(t)
  const note = t.replace(/^\s*(done|continue)\s*[:\-]?\s*/i, '').trim().slice(0, 200) || (done ? 'verified' : 'keep going')
  return { done, note }
}

// Explore subagent: a read-only research specialist (list_dir/read_file/search only).
// This is also the SAFE DEFAULT toolset for the more general delegate_task tool below —
// an unsupervised child never gets write/shell tools unless the caller explicitly asks
// for a subset, and even then only tools already known to be globally read-only
// (READ_ONLY_TOOL_NAMES) are honored; anything else is silently dropped. Wiring a child's
// individual tool calls through the parent's interactive approval flow is a separate,
// larger safety project this generalization deliberately does not take on.
const EXPLORE_TOOL_NAMES = ['list_dir', 'read_file', 'search', 'glob']
const EXPLORE_TOOLS = TOOL_SCHEMAS.filter((t) => EXPLORE_TOOL_NAMES.includes(t.function.name))

// Resolve a requested tool-name subset down to ones that are both known (have a schema)
// and provably read-only. Pure + exported so the safety filtering is unit-testable without
// driving a real model. Empty/absent `requested` => the Explore default toolset.
// `parentOffered` is the parent's tool set: a child never gets a tool its parent was not offered.
export function delegateChildToolSchemas(requested?: string[] | null, parentOffered?: ReadonlySet<string>) {
  const offered = parentOffered ?? new Set<string>()
  const defaults = EXPLORE_TOOLS.filter((t) => offered.has(t.function.name))
  if (!requested || !requested.length) return defaults
  const allowed = requested.filter((name) => isReadOnlyTool(name) && offered.has(name))
  const schemas = TOOL_SCHEMAS.filter((t) => allowed.includes(t.function.name))
  return schemas
}

// Returns why a child tool call must not run, or null: only offered tools run and web_fetch keeps the typed-host rule.
export function childToolRefusal(
  name: string,
  args: Record<string, any>,
  offered: ReadonlyArray<{ function?: { name?: string } }>,
  userTexts: string[],
): string | null {
  if (!offered.some((tool) => tool.function?.name === name)) return `Denied: ${name} is not one of this read-only child's tools.`
  if (name === 'web_fetch' && webFetchNeedsApproval(args, userTexts)) {
    return 'Denied for a read-only child: web_fetch only reaches hosts the user typed. Ask the user to share the link.'
  }
  return null
}

// Child research tools must execute against the same workspace backend as their parent.
// In particular, an SSH parent must never fall back to a local lookalike `cwd`.
export function auxiliaryToolContext(cwd: string, parent: Partial<ToolContext> | undefined, signal: AbortSignal): ToolContext {
  return { ...parent, cwd, signal }
}

const DEFAULT_DELEGATE_MAX_STEPS = 12

// Drives one constrained child sub-loop: a small, self-contained tool-using LLM run scoped
// to `tools`, capped at `maxSteps` turns. Shared by the single-task `explore` tool and the
// parallel `delegate_task` tool — both are just different callers of the same child loop.
export async function runDelegateChild(
  provider: Provider,
  model: string,
  cwd: string,
  query: string,
  signal: AbortSignal,
  tools: LoopToolSchema[] = EXPLORE_TOOLS,
  maxSteps: number = DEFAULT_DELEGATE_MAX_STEPS,
  userTexts: string[] = [],
  toolContext?: Partial<ToolContext>,
  assertRequestAllowed?: () => void,
): Promise<string> {
  assertThreadChildSupported(toolContext?.currentThread)
  assertRequestAllowed?.()
  const toolNames = tools.map((t) => t.function?.name).filter(Boolean).join('/') || 'list_dir/read_file/search'
  const messages: ApiMessage[] = [
    { role: 'system', content: ensureTensorFoldStudioStylePrompt(`You are Explore, a read-only codebase research specialist. Workspace: ${cwd}. Use ${toolNames} to investigate, then reply with a concise findings summary. Name the relevant files, paths, where things live, and how they connect. You CANNOT edit files or run commands.`) },
    { role: 'user', content: query },
  ]
  const cap = Math.max(1, maxSteps)
  for (let step = 0; step < cap; step++) {
    if (signal.aborted) break
    let content = ''
    let toolCalls: ToolCall[] = []
    for await (const ch of streamChat({ provider, baseUrl: provider.baseUrl, apiKey: provider.apiKey, model, messages, tools, temperature: 0.2, approvalMode: 'readonly', cwd, signal, assertRequestAllowed })) {
      if (ch.type === 'content') content += ch.text
      else if (ch.type === 'tool_calls') toolCalls = ch.toolCalls
    }
    const msg: ApiMessage = { role: 'assistant', content: content || null }
    if (toolCalls.length) msg.tool_calls = toolCalls
    messages.push(msg)
    if (!toolCalls.length) return content.trim() || '(no findings)'
    for (const call of toolCalls) {
      let args: Record<string, any> = {}
      try { args = JSON.parse(call.function.arguments || '{}') } catch { args = {} }
      // Repair well-formed-but-mistyped args (e.g. a local model emitting "true" for a
      // boolean) against the matching schema before execution. No match → leave as-is.
      // Match against `tools` (this call's actual schema set), not the EXPLORE_TOOLS
      // default — delegate_task children can run a different, wider read-only subset.
      const matchedSchema = tools.find((t: any) => t.function?.name === call.function.name)
      if (matchedSchema?.function?.parameters) args = coerceToolArgs(args, matchedSchema.function.parameters as Record<string, unknown>)
      let result: Pick<ToolResult, 'output' | 'ok' | 'meta'>
      const refusal = childToolRefusal(call.function.name, args, tools, userTexts)
      if (refusal) result = { ok: false, output: refusal }
      else try { result = await executeTool(call.function.name, args, auxiliaryToolContext(cwd, toolContext, signal)) } catch (e: any) { result = { ok: false, output: `error: ${e?.message ?? e}` } }
      const view = compressToolOutput({ tool: call.function.name, ...result, args, maxChars: 8_000, maxBytes: 24_000 })
      messages.push(rememberPreparedToolOutput({ role: 'tool', tool_call_id: call.id, name: call.function.name, content: wrapUntrustedToolOutput(call.function.name, view.content) }))
    }
  }
  const last = [...messages].reverse().find((m) => m.role === 'assistant' && m.content)
  return (last?.content as string)?.trim() || '(Explore reached its step limit without a summary)'
}

export async function runExplore(provider: Provider, model: string, cwd: string, query: string, signal: AbortSignal, toolContext?: Partial<ToolContext>, assertRequestAllowed?: () => void): Promise<string> {
  return runDelegateChild(provider, model, cwd, query, signal, EXPLORE_TOOLS, 8, [], toolContext, assertRequestAllowed)
}

const ORACLE_MAX_STEPS = 6

// Drives the Oracle consult: an isolated, HIGH-reasoning-effort single-question run with the
// read-only Explore toolset for grounding, returning one focused recommendation. Same child
// sub-loop shape as runDelegateChild but with reasoning_effort forced high and the Oracle's
// decisive-advisor system prompt. The consult never inherits the parent's transcript — that
// isolation is the point (a clean, deep think on one hard subproblem).
export async function runOracle(provider: Provider, model: string, cwd: string, query: OracleQuery, signal: AbortSignal, toolContext?: Partial<ToolContext>, assertRequestAllowed?: () => void): Promise<string> {
  assertThreadChildSupported(toolContext?.currentThread)
  assertRequestAllowed?.()
  const messages: ApiMessage[] = [
    { role: 'system', content: ensureTensorFoldStudioStylePrompt(buildOracleSystemPrompt(cwd)) },
    { role: 'user', content: buildOracleUserMessage(query) },
  ]
  for (let step = 0; step < ORACLE_MAX_STEPS; step++) {
    if (signal.aborted) break
    let content = ''
    let toolCalls: ToolCall[] = []
    for await (const ch of streamChat({ provider, baseUrl: provider.baseUrl, apiKey: provider.apiKey, model, messages, tools: EXPLORE_TOOLS, temperature: 0.2, reasoningEffort: 'high', approvalMode: 'readonly', cwd, signal, assertRequestAllowed })) {
      if (ch.type === 'content') content += ch.text
      else if (ch.type === 'tool_calls') toolCalls = ch.toolCalls
    }
    const msg: ApiMessage = { role: 'assistant', content: content || null }
    if (toolCalls.length) msg.tool_calls = toolCalls
    messages.push(msg)
    if (!toolCalls.length) return content.trim() || '(no answer)'
    for (const call of toolCalls) {
      let a: Record<string, any> = {}
      try { a = JSON.parse(call.function.arguments || '{}') } catch { a = {} }
      const matched = EXPLORE_TOOLS.find((t: any) => t.function?.name === call.function.name)
      if (matched?.function?.parameters) a = coerceToolArgs(a, matched.function.parameters as Record<string, unknown>)
      let result: Pick<ToolResult, 'output' | 'ok' | 'meta'>
      const refusal = childToolRefusal(call.function.name, a, EXPLORE_TOOLS, [])
      if (refusal) result = { ok: false, output: refusal }
      else try { result = await executeTool(call.function.name, a, auxiliaryToolContext(cwd, toolContext, signal)) } catch (e: any) { result = { ok: false, output: `error: ${e?.message ?? e}` } }
      const view = compressToolOutput({ tool: call.function.name, ...result, args: a, maxChars: 8_000, maxBytes: 24_000 })
      messages.push(rememberPreparedToolOutput({ role: 'tool', tool_call_id: call.id, name: call.function.name, content: wrapUntrustedToolOutput(call.function.name, view.content) }))
    }
  }
  const last = [...messages].reverse().find((m) => m.role === 'assistant' && m.content)
  return (last?.content as string)?.trim() || '(Oracle reached its step limit without an answer)'
}

export const DELEGATE_TASK_MAX_CONCURRENT = 3
const DELEGATE_TASK_BATCH_LIMIT = 8 // sane upper bound on how many child tasks one delegate_task call can request

// Parse + validate the delegate_task tool call's raw arguments into the DelegateTaskInput[]
// delegateTasks() expects. Pure and exported so the tool-name/args routing is unit-testable
// without driving a real model.
export function parseDelegateTaskArgs(args: Record<string, any>): DelegateTaskInput[] {
  const rawTasks = Array.isArray(args?.tasks) ? args.tasks : []
  const sharedToolNames = normalizeToolNames(args?.tool_names)
  return rawTasks
    .map((entry: any): DelegateTaskInput | null => {
      if (typeof entry === 'string') {
        const task = entry.trim()
        return task ? { task, ...(sharedToolNames ? { toolNames: sharedToolNames } : {}) } : null
      }
      if (entry && typeof entry === 'object') {
        const task = String(entry.task ?? '').trim()
        if (!task) return null
        const toolNames = normalizeToolNames(entry.tool_names) ?? sharedToolNames
        const maxSteps = Number.isFinite(Number(entry.max_steps)) ? Math.max(1, Math.floor(Number(entry.max_steps))) : undefined
        return { task, ...(toolNames ? { toolNames } : {}), ...(maxSteps ? { maxSteps } : {}) }
      }
      return null
    })
    .filter((input): input is DelegateTaskInput => input !== null)
    .slice(0, DELEGATE_TASK_BATCH_LIMIT)
}

function normalizeToolNames(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  const names = value.filter((v): v is string => typeof v === 'string' && v.trim().length > 0).map((v) => v.trim())
  return names.length ? names : undefined
}

// Synthesize one tool-result message covering every child's outcome, in original order.
// Pure and exported for the same testability reason as parseDelegateTaskArgs.
export function formatDelegateTaskResults(results: Array<{ task: string; result: string; ok: boolean; error?: string }>): string {
  if (!results.length) return '(no tasks were run)'
  return results
    .map((r, i) => {
      const header = `${i + 1}. ${r.task}`
      if (r.ok) return `${header}\n${r.result || '(no findings)'}`
      return `${header}\nFAILED: ${r.error || 'unknown error'}`
    })
    .join('\n\n')
}
