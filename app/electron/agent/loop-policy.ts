import { isOpenCodeProtocol } from './opencode-engine'
import { classifyApiError, jitteredBackoff, supportedEffort } from './api-error-classifier'
import { executeTool, type ToolContext, type ToolResult } from './tools'
import { resolveInstructionGraph } from './instruction-graph'
import { commandApprovalReason, commandCredentialApprovalReason, isStandalonePackageInstallCommand } from './command-policy'
import { approvalPolicyScope, externalEffectApprovalReason } from './approval-policy'
import { botToolBlockReason, isRestrictedBot } from '../../shared/bot-tool-policy'
import { scopeBotToolContext } from './bot-tool-scope'
import { runRetryVerdict, type RunRecoverySnapshot, type RunRetryEvidence } from '../../shared/run-recovery'
import type { PluginRuntime } from './plugin-runtime'
import type { AgentCue, AgentEvent, AgenticGuardPolicySnapshot, ApiMessage, ApprovalMode, CompactionLedgerEntry, Provider, Thread, ThreadMemoryPolicy, TimelineItem, ToolCall } from './types'

/**
 * Guarantee every assistant `tool_calls` entry is answered by a following `role:'tool'` message.
 * If a run is aborted (or throws) mid-batch, some calls never get results — and the OpenAI contract
 * rejects an assistant(tool_calls) message not immediately followed by one tool result per id,
 * 400-ing the next request on that thread. Append a synthetic result for any unanswered call.
 * Pure + idempotent (a fully-answered history is returned unchanged).
 */
export function reconcileOrphanedToolCalls(
  messages: ApiMessage[],
  note = 'Tool call interrupted before it produced a result.',
): ApiMessage[] {
  const out: ApiMessage[] = []
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]
    out.push(msg)
    if (msg.role !== 'assistant' || !msg.tool_calls?.length) continue
    const answered = new Set<string>()
    let j = i + 1
    while (j < messages.length && messages[j].role === 'tool') {
      const id = messages[j].tool_call_id
      if (id) answered.add(id)
      out.push(messages[j])
      j++
    }
    for (const call of msg.tool_calls) {
      if (!answered.has(call.id)) {
        out.push({ role: 'tool', tool_call_id: call.id, name: call.function?.name, content: note })
      }
    }
    i = j - 1
  }
  return out
}

export function cancelledToolMutationPatch(result: Pick<ToolResult, 'changedPaths' | 'diff' | 'meta' | 'path' | 'command'>): Partial<TimelineItem> | null {
  const changedPaths = [...new Set((result.changedPaths ?? []).map((value) => String(value).trim()).filter(Boolean))]
  if (!changedPaths.length) return null
  return {
    state: 'error',
    output: `Cancelled after mutating ${changedPaths.length} workspace path${changedPaths.length === 1 ? '' : 's'}; the changes remain recorded for checkpoint recovery.`,
    changedPaths,
    diff: result.diff,
    meta: [result.meta, 'cancelled with workspace changes'].filter(Boolean).join(' · '),
    path: result.path,
    command: result.command,
  }
}

export interface RunDeps {
  /** Captured host admission; model/tool/renderer input cannot replace it. */
  assertRequestAllowed?: () => void
  onRecovery?: (snapshot: RunRecoverySnapshot) => void
  thread: Thread
  provider: Provider
  model: string
  approvalMode: ApprovalMode
  temperature: number
  reasoningEffort: string
  serviceTier?: string
  emit: (e: AgentEvent) => void
  runId?: string
  // resolves with the user's decision for a given approval request
  requestApproval: (callId: string) => Promise<'allow' | 'allow_always' | 'deny'>
  signal: AbortSignal
  persist: () => void
  // long-running tasks: auto-compact the transcript when it crosses contextLimit tokens
  autoCompact?: boolean
  contextLimit?: number
  toolContext?: Partial<ToolContext>
  auditToolCall?: (event: { tool: string; args: Record<string, any>; resultOk: boolean; output: string }) => void | Promise<void>
  // Observer hooks (VST-012): read-only, fail-open observation callback. The loop reports
  // api.request/api.response per model attempt; everything else flows via AgentEvents.
  observe?: (kind: 'api.request' | 'api.response', payload: Record<string, unknown>) => void
  drainCues?: () => AgentCue[]
  waitForCue?: (timeoutMs: number, signal: AbortSignal) => Promise<void>
  maxSteps?: number
  maxWallMs?: number
  guardPolicy?: AgenticGuardPolicySnapshot
  // Pre-rendered durable project-memory bucket (built in main.ts from typed entries
  // + the freeform Project.memory) — injected into the system prompt for tasks.
  memoryPolicy?: ThreadMemoryPolicy
  projectMemory?: string
  // Per-turn persona/voice + USER-profile + date block (resolved fresh each run from
  // settings so persona edits hot-reload). Prepended to the system prompt every turn.
  personaBlock?: string
  // Optional per-channel system-prompt override for THIS run's source (Slack/Discord/email
  // source channelPrompt). Injected as a SEPARATE ephemeral system message — never written
  // into thread.apiMessages nor folded into the persisted system-prompt snapshot.
  channelPrompt?: string
  responseLocale?: string
  // Durable facts salvaged from the folded middle at auto-compaction — the host files
  // them as pending project-memory candidates the user can approve.
  onMemoryHarvest?: (candidates: string[]) => void
  // Real account rate-limit snapshot from a codex app-server turn (VST-037). The host
  // persists a provider-status snapshot the model picker + doctor read for live pace/ETA.
  onProviderRateLimits?: (input: { providerId: string; accountId: string | null; snapshot: unknown }) => void
  // Tests and embedders may isolate plugins per run. Normal host runs use the process-wide
  // runtime loaded from trusted packaged-plugin settings during app boot.
  pluginRuntime?: PluginRuntime
}

// Instruction graphs currently read through the host filesystem. For an SSH backend,
// `cwd` belongs to the remote host; consulting a local lookalike path would let unrelated
// local AGENTS.md/CLAUDE.md content enter the remote run. Omit repo guidance until the
// instruction resolver itself can read through WorkspaceBackend.
export async function resolveRunInstructionGraph(
  cwd: string,
  providerId: string | null | undefined,
  backend: ToolContext['backend'],
  resolver: typeof resolveInstructionGraph = resolveInstructionGraph,
  executionTarget?: 'workspace' | 'vm',
): Promise<{ file: string; text: string } | null> {
  if (backend?.kind === 'ssh' || executionTarget === 'vm') return null
  return resolver(cwd, providerId)
}

// Generous ceiling; compaction keeps long runs alive.
export const MAX_STEPS = 100
// Chat (thread.kind==='chat') is a conversation, not a long autonomous task: it has
// no goal/plan/verify loop to make 100 steps productive, so a model that loops just
// grinds the whole budget. Cap the effective step budget much lower for chat while
// leaving tasks at MAX_STEPS. The soft grace turn still fires when this is hit.
export const CHAT_MAX_STEPS = 24
// Safety-net compaction trigger when the host passes no contextLimit (undefined).
// Without it a very long chat/task grows unbounded and the model degrades into
// repetition before any cap fires. A caller can still pass contextLimit: 0 to
// explicitly disable auto-compaction; only an *absent* value falls back to this.
export const DEFAULT_CONTEXT_LIMIT = 128_000
// Halt a tool that fails identically this many times in a row.
export const THRASH_LIMIT = 3
// Halt a doom loop: the same exact action repeated this many times (even when it
// "succeeds") earns a stop-repeating nudge. Catches small local models that loop.
export const REPEAT_LIMIT = 3
// After this many runaway intra-generation repetition loops in one run, stop the
// run outright rather than nudging again — the model is too degenerate to recover.
export const MAX_TEXT_LOOP_BREAKS = 2
// Re-check the streamed text for a repetition loop every N new characters (cheap,
// throttled) once enough text exists to judge.
export const LOOP_CHECK_STRIDE = 280
export const LOOP_CHECK_MIN = 400
export const FINAL_SUMMARY_MAX_MS = 30_000
// Full access ("Runs commands without asking. Only on code you trust") runs commands unasked
// inside the sandbox. It still asks before deleting, reading secrets, controlling the system,
// reaching other machines, or pushing code out.
const FULL_ACCESS_ASK_COMMAND_CLASSES = new Set(['destructive-filesystem', 'secret-read', 'system-control', 'network-shell'])
const GIT_PUSH_RE = /(^|[;&|\s])git\s+(?:-\S+\s+)*push\b/
export const MAX_PARALLEL_READ_TOOLS = 4

// This is deliberately stricter than READ_ONLY_TOOLS. UI actions, plan updates,
// artifact registration, and plugin/MCP calls stay ordered even when their current
// implementation happens not to ask for approval.
export const PARALLEL_READ_ONLY_TOOLS = new Set([
  'list_dir', 'read_file', 'search', 'glob',
  'explore', 'delegate_task', 'oracle',
  'repo_wiki', 'web_search', 'web_fetch',
  'ast_grep_search', 'semgrep_scan', 'codebase_map', 'symbol_index', 'retrieval_search',
  'session_search', 'session_read', 'assistant_doctor', 'tool_search', 'tool_describe',
  'subagent_status',
  'email_list', 'email_read', 'email_thread', 'email_summary',
  'message_list', 'message_read', 'message_summary',
  'calendar_list', 'calendar_read', 'calendar_summary',
  'document_list', 'document_read', 'document_summary',
  'table_list', 'table_read', 'table_summary',
  'browser_list', 'browser_read', 'browser_summary',
])

export function pluginToolSchemas(runtime: PluginRuntime, context: Partial<ToolContext> | undefined, enforceConfiguredTrust: boolean, builtinToolNames: ReadonlySet<string> = new Set()): any[] {
  const disabledTools = new Set(context?.disabledToolNames ?? [])
  const disabledCapabilities = new Set(context?.disabledCapabilityIds ?? [])
  const configured = context?.packagedPlugins ?? []
  const out: any[] = []
  const seen = new Set<string>()
  for (const entry of runtime.listToolSchemaEntries()) {
    const name = (entry.schema as any)?.function?.name
    if (!name || disabledTools.has(name) || seen.has(name)) continue
    if (context?.allowedToolNames && !context.allowedToolNames.includes(name)) continue
    // Providers reject duplicate function names in one request. Builtin names retain
    // their executor, so a colliding plugin tool is dropped instead of advertised.
    if (builtinToolNames.has(name)) {
      console.warn(`[plugin-runtime] plugin tool "${name}" shadows a builtin tool and is disabled.`)
      continue
    }
    if (!enforceConfiguredTrust) { seen.add(name); out.push(entry.schema as any); continue }
    const plugin = configured.find((candidate) => candidate.id === entry.pluginId || candidate.name === entry.pluginName)
    if (!plugin || plugin.enabled !== true || plugin.trusted !== true) continue
    const capabilityId = `plugin:${String(plugin.name || plugin.id).trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'custom'}`
    if (disabledCapabilities.has(capabilityId)) continue
    seen.add(name)
    out.push(entry.schema as any)
  }
  return out
}

export async function executeRuntimeTool(
  runtime: PluginRuntime,
  name: string,
  args: Record<string, any>,
  context: ToolContext,
  builtinToolNames: ReadonlySet<string>,
): Promise<ToolResult> {
  try { context = scopeBotToolContext(context.currentThread?.bot, context) }
  catch { return { ok: false, output: 'Invalid bot tool scope.' } }
  const botScopeBlock = botToolBlockReason(context.currentThread?.bot, name, args, context.allowedToolNames)
  if (botScopeBlock) return { ok: false, output: botScopeBlock }
  if (builtinToolNames.has(name)) return executeTool(name, args, context)
  if (isRestrictedBot(context.currentThread?.bot)) return { ok: false, output: 'Plugin tools are unavailable to restricted bots.' }
  const pluginTool = runtime.getRegisteredTool(name)
  if (!pluginTool) return executeTool(name, args, context)
  try {
    const raw = await pluginTool.handler(args, { cwd: context.cwd, threadId: context.currentThread?.id, signal: context.signal })
    if (raw && typeof raw === 'object' && typeof raw.ok === 'boolean' && typeof raw.output === 'string') {
      return raw as ToolResult
    }
    return { ok: true, output: typeof raw === 'string' ? raw : JSON.stringify(raw ?? null), title: name }
  } catch (error: any) {
    return { ok: false, output: `Plugin tool ${name} failed: ${error?.message ?? error}`, title: name }
  }
}

export function toolApprovalReasonForMode(tool: string, args: Record<string, any>, approvalMode: ApprovalMode): string | null {
  const rawCommand = tool === 'run_command' ? String(args.command ?? '') : ''
  const reason = tool === 'run_command'
    ? commandApprovalReason(rawCommand)
    : externalEffectApprovalReason(tool, args)
  if (approvalMode !== 'auto' || tool !== 'run_command') return reason
  const credentialReason = commandCredentialApprovalReason(rawCommand)
  if (credentialReason) return credentialReason
  const classification = approvalPolicyScope('tool', tool, args).classification ?? 'unknown'
  if (FULL_ACCESS_ASK_COMMAND_CLASSES.has(classification)) {
    return reason ?? `${classification.replace(/-/g, ' ')} commands ask even in Full access`
  }
  if (classification === 'package-install' && !isStandalonePackageInstallCommand(rawCommand)) {
    return reason ?? 'compound package-install commands ask even in Full access'
  }
  if (GIT_PUSH_RE.test(rawCommand)) return 'git push sends code to another machine, so it asks even in Full access'
  return null
}

export function repeatGuardNote(count: number, limit = REPEAT_LIMIT): string | null {
  if (count < limit) return null
  return `\n\n[guardrail] You have already run this exact action ${count} times. Stop repeating it — use the results you already have, or wrap up and report to the user.`
}

// Count the action the executor receives, rather than the model's JSON formatting.
// Arrays retain their order; object key order and insignificant whitespace do not.
export function toolCallSignature(name: string, args: Record<string, any>): string {
  return `${name}|${JSON.stringify(args, (_key, value) => value && typeof value === 'object' && !Array.isArray(value)
    ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, value[key]]))
    : value)}`
}

// Intra-generation doom-loop breaker. Small local models (e.g. Qwen3.6) can fall
// into degenerate repetition — streaming the same line or block of lines forever.
// The tool-call repeat guard never sees this (it's all one streamed turn), so we
// watch the accumulated text itself and abort the turn once the tail collapses
// into a repeating cycle. Two detectors: a line-block cycle (the common case —
// a fixed checklist emitted over and over) and a char cycle (a word/phrase stuck
// on repeat with no newlines). Conservative thresholds so healthy prose, code,
// and short lists never trip it; the only cost of a true loop is an early stop.
function tailLineCycle(text: string): boolean {
  const lines = text
    .split('\n')
    .map((l) => l.trim().replace(/\s+/g, ' ').toLowerCase())
    .filter(Boolean)
  if (lines.length < 4) return false
  const tail = lines.slice(-120)
  // How many back-to-back copies of a p-line block prove a loop: short blocks
  // (1–3 lines) demand more repeats; multi-line blocks repeating 3x are decisive.
  const requiredRepeats = (p: number) => (p === 1 ? 6 : p <= 3 ? 4 : 3)
  const maxPeriod = Math.min(30, Math.floor(tail.length / 2))
  for (let p = 1; p <= maxPeriod; p++) {
    const reps = requiredRepeats(p)
    if (p * reps > tail.length) continue
    const last = tail.slice(tail.length - p).join('\n')
    let matched = true
    for (let k = 1; k < reps; k++) {
      const block = tail.slice(tail.length - (k + 1) * p, tail.length - k * p).join('\n')
      if (block !== last) { matched = false; break }
    }
    if (matched) return true
  }
  return false
}
function tailCharCycle(text: string, window = 400, maxPeriod = 80, minRepeats = 4, minSpan = 40): boolean {
  const t = text.replace(/\s+/g, ' ').slice(-window)
  for (let p = 1; p <= maxPeriod && p * minRepeats <= t.length; p++) {
    const unit = t.slice(t.length - p)
    if (!unit.trim()) continue
    let reps = 1
    while ((reps + 1) * p <= t.length && t.slice(t.length - (reps + 1) * p, t.length - reps * p) === unit) reps++
    if (reps >= minRepeats && reps * p >= minSpan) return true
  }
  return false
}
export function detectTextLoop(text: string): boolean {
  if (!text || text.length < 24) return false
  return tailLineCycle(text) || tailCharCycle(text)
}

export function providerNeedsTextLoopBreaker(provider: Pick<Provider, 'baseUrl' | 'kind' | 'transport'> | null | undefined): boolean {
  if (!provider) return false
  if (provider.transport === 'codex-cli' || provider.transport === 'claude-cli' || provider.transport === 'pi-cli' || provider.transport === 'cursor-cli' || provider.transport === 'gemini-cli' || isOpenCodeProtocol(provider.transport)) return false
  if (provider.kind === 'local') return true
  return /(^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(?::|\/|$))/.test(provider.baseUrl || '')
}

export type TextTruncationAction = 'none' | 'continue' | 'fail'

/** A text-only max-length finish must never be mistaken for a completed answer. */
export function textTruncationAction(finishReason: string | null, toolCallCount: number, priorContinuations: number, maxContinuations = 2): TextTruncationAction {
  if (finishReason !== 'length' || toolCallCount > 0) return 'none'
  return priorContinuations < maxContinuations ? 'continue' : 'fail'
}

export function compactionMadeProgress(entry: CompactionLedgerEntry | null, beforeTokens: number, afterTokens: number): boolean {
  return Boolean(entry) && Number.isFinite(beforeTokens) && Number.isFinite(afterTokens) && afterTokens < beforeTokens
}

// Reworded-search guard. The exact-signature repeat guard above is blind to a model
// that keeps searching the same thing with slightly different words ("top news today"
// → "june 24 2026 news headlines" → "'June 24, 2026' top news headlines"). Cap how
// many times a *search-type* tool may run in one turn, regardless of its arguments.
// Only search/browse reads are capped — fanning read_file/apply_patch across many
// files is normal and must not be throttled.
const SEARCH_LOOP_TOOLS = new Set(['web_search', 'web_fetch', 'search', 'retrieval_search', 'browser_read', 'browser_summary', 'browser_list'])
const SEARCH_LOOP_LIMIT = 4
export function searchLoopNote(toolName: string, count: number, limit = SEARCH_LOOP_LIMIT): string | null {
  if (!SEARCH_LOOP_TOOLS.has(toolName)) return null
  if (count < limit) return null
  return `\n\n[guardrail] You have already run ${count} searches in this turn. Stop searching — answer the user with what you already have and name any gaps, instead of rephrasing the query and searching again.`
}
// Name-based cadence backstop. The exact-signature repeat guard keys on the full
// argument string, so a model that varies one field every call (a different path,
// a reworded non-search query) never trips it. Cap how many times any ONE tool may
// run in a single turn, REGARDLESS of arguments — but exempt the tools that are
// legitimately fanned across many targets (reading/searching/editing a codebase),
// where dozens of distinct calls are healthy. The threshold sits above the
// search-specific cap so search tools still trip that tighter limit first; this is
// the broad net that catches everything else (repeated update_plan/visualize, a
// connector read walked across many ids, etc.). Conservative by design: legitimate
// multi-file work never reaches it, a genuine doom-loop does.
const TOOL_CADENCE_EXEMPT = new Set([
  'read_file', 'list_dir', 'search', 'glob', 'apply_patch', 'edit_file', 'write_file',
  'ast_grep_search', 'ast_grep_rewrite_preview', 'safe_refactor_preview', 'symbol_index',
  'codebase_map', 'code_intelligence', 'semgrep_scan',
])
const TOOL_CADENCE_LIMIT = 6
export function toolCadenceNote(toolName: string, count: number, limit = TOOL_CADENCE_LIMIT): string | null {
  if (TOOL_CADENCE_EXEMPT.has(toolName)) return null
  if (count <= limit) return null
  return `\n\n[guardrail] You have called ${toolName} ${count} times in this turn. Stop calling it — consolidate what these results already tell you and give the user a final answer (or take a clearly different action). Do not run it again with reworded arguments.`
}
// No-progress guard. The guards above all key on the CALL (signature/name/cadence)
// and so are blind to a model that keeps issuing a slightly-different call that
// returns the SAME result — the classic "searched X, got nothing back, searched X
// again" stall, or re-reading a file that never changes between reads. For tools
// whose results depend only on their inputs (read-only / idempotent: a read, a
// listing, a search, a fetch), hash the RESULT per (tool+args) signature and nudge
// once the identical result comes back repeatedly: the call isn't making progress,
// so the model should use what it already has or take a materially different action.
// Conservative by design — only idempotent tools, only on byte-identical results,
// and append-only (it never blocks execution). Side-effecting or stateful tools
// (run_command, email_read, browser_list, …) are excluded: an identical result
// there can be a legitimate re-check, not a loop.
export const NO_PROGRESS_TOOLS = new Set([
  'read_file', 'list_dir', 'search', 'glob', 'web_search', 'web_fetch',
  'retrieval_search', 'browser_read', 'browser_summary',
])
// Nudge once the same idempotent call has returned the same result this many times.
const NO_PROGRESS_LIMIT = 2
export function noProgressNote(toolName: string, priorCount: number, limit = NO_PROGRESS_LIMIT): string | null {
  if (!NO_PROGRESS_TOOLS.has(toolName)) return null
  // priorCount = how many times this exact (tool+args) call has ALREADY produced
  // this exact result before the current one; the current call makes it +1.
  const occurrences = priorCount + 1
  if (occurrences < limit) return null
  return `\n\n[guardrail] ${toolName} has now returned the same result ${occurrences} times for this query — repeating it is not making progress. Do not run it again with the same (or a trivially reworded) input: use what you already have, or take a materially different action.`
}

const VERIFY_WRITE_TOOLS = new Set(['write_file', 'edit_file', 'apply_patch', 'patch_file'])
const VERIFY_TEST_COMMAND_RE =
  /\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|typecheck|lint|build|verify|check)\b|\b(?:vitest|jest|mocha|ava|pytest|ruff|eslint|tsc|cargo\s+test|go\s+test|dotnet\s+test|mvn\s+test|gradle\s+test)\b/i

export interface VerifyOnStopSnapshot {
  changedFiles: string[]
  testCommands: string[]
  needsVerification: boolean
  freshVerification: boolean
  lastChangeIndex: number
  lastVerificationIndex: number
}

export function verifyOnStopSnapshot(timeline: TimelineItem[], startIndex = 0): VerifyOnStopSnapshot {
  const changedFiles: string[] = []
  const testCommands: string[] = []
  let lastChangeIndex = -1
  let lastVerificationIndex = -1

  timeline.slice(startIndex).forEach((item, relativeIndex) => {
    if (item.kind !== 'tool') return
    if ((item.tool && VERIFY_WRITE_TOOLS.has(item.tool)) || item.diff?.length) {
      lastChangeIndex = relativeIndex
      const pathValue = item.path ?? item.args?.path ?? item.args?.file ?? item.args?.target
      if (typeof pathValue === 'string' && pathValue.trim()) changedFiles.push(pathValue.trim())
    }
    if (item.command || item.tool === 'run_command') {
      const command = item.command ?? String(item.args?.command ?? '')
      if (VERIFY_TEST_COMMAND_RE.test(command)) {
        testCommands.push(command)
        if (!item.state || item.state === 'ok') lastVerificationIndex = relativeIndex
      }
    }
  })

  const uniqueChangedFiles = uniqueStrings(changedFiles)
  const freshVerification = uniqueChangedFiles.length > 0 && lastVerificationIndex > lastChangeIndex
  return {
    changedFiles: uniqueChangedFiles,
    testCommands: uniqueStrings(testCommands),
    needsVerification: uniqueChangedFiles.length > 0 && !freshVerification,
    freshVerification,
    lastChangeIndex,
    lastVerificationIndex,
  }
}

function uniqueStrings(values: string[]): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const value of values) {
    const clean = value.replace(/\s+/g, ' ').trim()
    if (!clean || seen.has(clean)) continue
    seen.add(clean)
    out.push(clean)
  }
  return out
}

// Goal Mode: max verify-and-continue rounds in a single run.
export const MAX_GOAL_ITERS = 6

// Transient-error resilience (flaky provider APIs, "stops after 30s"). When a
// model stream throws a transient/retryable error (429, 5xx, dropped socket,
// "overloaded"), retry the SAME turn up to this many extra times with a jittered
// exponential backoff instead of failing the whole run. A context-overflow error
// instead triggers one compaction + retry. Conservative caps — never an infinite
// retry; auth / content-policy / unknown errors still fail cleanly on the first hit.
export const STREAM_MAX_RETRIES = 3
// Backoff envelope for the stream retry (ms). Small base so a brief blip recovers
// almost instantly; capped so a longer outage doesn't stall the run for minutes.
export const STREAM_RETRY_BASE_MS = 600
export const STREAM_RETRY_MAX_MS = 8_000
// Hard cap on context-overflow compaction retries in a single turn, independent of
// STREAM_MAX_RETRIES, so a model whose prompt is irreducibly too large still fails
// instead of compacting forever.
const STREAM_MAX_COMPACT_RETRIES = 2
// Max steer-restarts per turn on the homegrown loop (VST-047). Each Guide cue
// during a streaming turn aborts + re-requests; cap so a user mashing Guide
// can't loop forever. Late cues beyond the cap fall through to the between-step
// drain path.
export const MAX_STEER_RESTARTS = 2
// The level each provider and model took after refusing a reasoning effort (#884), so later turns send it at once.
export const serverEfforts = new Map<string, string>()

// Pure decision for what to do when a model stream throws. Keeps the transient /
// context-overflow / fail-clean branching out of the run loop so it is unit-tested
// in isolation (mirrors the other pure guard helpers exported from this module).
// `attempt` is 1-based (the attempt that just failed); `compactRetries` is how many
// context-overflow compactions have already happened this turn.
export type StreamRetryAction =
  | { kind: 'retry'; delayMs: number; reason: string } // transient → backoff + retry
  | { kind: 'compact' } // context-overflow → compact transcript, then retry
  | { kind: 'effort'; effort: string } // the server refused the reasoning effort and named one it takes → resend once
  | { kind: 'fail' } // non-retryable, or a cap reached → rethrow (fail cleanly)
// Delegated engines (CLIs and OpenCode-protocol servers) edit files and run commands
// themselves, so a failed turn may already have changed the workspace: never re-run it.
const DELEGATED_TRANSPORTS = new Set(['codex-cli', 'claude-cli', 'cursor-cli', 'gemini-cli', 'pi-cli', 'opencode', 'kilo'])
export function isDelegatedTransport(transport?: string | null): boolean {
  return !!transport && DELEGATED_TRANSPORTS.has(transport)
}

export function streamRetryDecision(
  error: unknown,
  attempt: number,
  opts: { compactRetries: number; canCompact: boolean; delegated?: boolean; maxRetries?: number; maxCompactRetries?: number; random?: () => number; acceptance?: RunRetryEvidence; effortRetried?: boolean },
): StreamRetryAction {
  if (opts.delegated || opts.acceptance && !runRetryVerdict(opts.acceptance).allowed) return { kind: 'fail' }
  const effort = opts.effortRetried ? null : supportedEffort(error)
  if (effort) return { kind: 'effort', effort }
  const maxRetries = opts.maxRetries ?? STREAM_MAX_RETRIES
  const maxCompact = opts.maxCompactRetries ?? STREAM_MAX_COMPACT_RETRIES
  const c = classifyApiError(error)
  // Context overflow first: compacting (not a blind retry) is the fix, but only while
  // there's room left to compact, otherwise an irreducible prompt must fail.
  if (c.shouldCompress && opts.canCompact && opts.compactRetries < maxCompact) {
    return { kind: 'compact' }
  }
  if (c.retryable && attempt <= maxRetries) {
    return { kind: 'retry', delayMs: jitteredBackoff(attempt, STREAM_RETRY_BASE_MS, STREAM_RETRY_MAX_MS, { random: opts.random }), reason: c.reason }
  }
  return { kind: 'fail' }
}

// Sleep that resolves early when the run is aborted, so a retry backoff never holds
// a cancelled run open. Resolves (does not reject) on abort; the caller re-checks
// signal.aborted after awaiting.
export function abortableDelay(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return Promise.resolve()
  return new Promise<void>((resolve) => {
    const timer = setTimeout(done, ms)
    function done() {
      clearTimeout(timer)
      signal.removeEventListener('abort', done)
      resolve()
    }
    signal.addEventListener('abort', done, { once: true })
  })
}

// A tool-call's arguments JSON failed to parse AND the stream hit the model's max output length —
// the arguments were genuinely cut off mid-stream, not just malformed. Distinguishing this from an
// ordinary malformed-args failure matters: silently substituting args={} would run the tool with
// missing/wrong arguments instead of surfacing the truncation so the model can retry more concisely.
export function isTruncatedToolCallArgs(argsParseFailed: boolean, finishReason: string | null): boolean {
  return argsParseFailed && finishReason === 'length'
}
