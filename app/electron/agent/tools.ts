import type { DocumentEvidencePort } from './document-evidence-tool'
import { assertSavedMemoryRead, effectiveThreadMemoryPolicy, roomWithoutSavedRecall } from '../../shared/thread-memory-policy'
import { INCOGNITO_PERSISTENT_TOOLS } from './incognito'
import { botToolBlockReason } from '../../shared/bot-tool-policy'
import { scopeBotToolContext } from './bot-tool-scope'
import { isGoogleWorkspaceTool, isPersistentGoogleWorkspaceTool } from './google-workspace-tools'
import type { CreateArtifactInput } from './artifacts'
import { buildAssistantDoctorReport, formatAssistantDoctorReport } from './assistant-doctor'
import { buildSkillCurationReport, formatSkillCurationReport } from './skill-curator'
import type { BrowserAutomationInput, BrowserAutomationResult } from './browser-automation'
import type { ComputerUseInput } from './computer-use/actions'
import { normalizeUserQuestion } from './user-question/validation'
import type { UserQuestionInput, UserQuestionOutcome, UserQuestionRun } from './types'
import type { PhoneToolInput } from './types'
import type { ControllerActionInput, ControllerActionResult } from './controller-actions'
import type { SandboxArtifactBundle } from './sandbox'
import { buildCapabilityRegistry, filterToolSchemasForRegistry } from './capability-registry'
import { buildCodebaseMap, buildSymbolIndex, formatCodebaseMap, formatRewritePreview, formatSafeRefactorPreview, formatSecurityScan, formatStructuralSearch, formatSymbolIndex, rewritePreview, safeRefactorPreview, semgrepCompatibleScan, structuralSearch } from './code-intelligence'
import { buildWorkspaceRetrievalIndex, filterRetrievalProjectMemorySources, filterRetrievalThreadSources, formatRetrievalSearchResult, searchRetrievalIndex } from './retrieval-index'
import { canRecallThread, formatSessionReadResult, formatSessionSearchResult, readSessionThread, searchSessionThreads, type SessionSearchOptions, type SessionSearchResult } from './session-recall'
import { buildDeferredToolCatalog, findDeferredTool, formatDeferredToolDescription, formatToolCatalogSearch, searchDeferredToolCatalog } from './tool-disclosure'
import type { WorkspaceBackend } from './workspace-backend'
export { safeResolve } from './tool-paths'
import { filterNonSensitiveRetrievalKinds } from './tool-visualization'
export { toolLabel } from './tool-labels'
import type { ApprovalMode, BrowserConnectorSettings, CalendarConnectorSettings, CalendarMutationInput, CapabilityRegistrySnapshot, Command, ConnectorEvent, ConnectorSourceRef, DiffLine, DocumentConnectorSettings, EmailConnectorSettings, EmailDraftInput, LocalScriptCapability, McpToolCallResult, McpToolDefinition, Mission, PackagedPluginCapability, Artifact, ProjectMemoryEntry, Room, Skill, SkillSuggestion, SlackConnectorSettings, SubAgent, SubAgentMessage, SubAgentMessageKind, Thread, Ticket, VisualizationKind, VisualizationSpec, VisualizationTone } from './types'
import { executeWorkspaceTool } from './tool-workspace-handlers'
import { executeConnectorTool } from './tool-connector-handlers'
import { executeAgentTool } from './tool-agent-handlers'

type PersonalMessageConnectorId = Extract<ConnectorEvent['connectorId'], 'telegram' | 'whatsapp' | 'imessage'>


export interface LaunchSubAgentToolInput {
  task: string
  name?: string | null
  model?: string | null
  providerId?: string | null
  accountId?: string | null
  agent?: string | null
  background?: boolean
}

export interface LaunchSubAgentToolResult {
  agent: SubAgent
  output: string
}

export interface SubAgentMailboxSendInput {
  agentId: string
  text: string
  kind?: SubAgentMessageKind
  replyToId?: string | null
}

export interface SubAgentMailboxReadInput {
  agentId: string
  unreadOnly?: boolean
  markRead?: boolean
}

export interface ToolContext {
  /** Host checks hidden engine research before every restricted-bot model request. */
  botToolScopeGuard?: () => void
  askUser?: (input: UserQuestionInput, run: UserQuestionRun) => Promise<UserQuestionOutcome>
  userQuestionRunId?: string
  userQuestionItemId?: string
  /** A strict executable allowlist, also enforced before any host dispatch. */
  allowedToolNames?: string[]
  /** An isolated guest dispatcher; its presence never permits host fallback. */
  botVm?: { executeTool(name: string, args: Record<string, any>, signal?: AbortSignal): Promise<ToolResult>; assertModelPrivacy?: () => void }
  phoneControlAvailable?: boolean
  phoneLocalOnly?: boolean
  phonePrivacyGuard?: () => string | null
  googlePrivacyGuard?: () => string | null
  runPhoneControl?: (input: PhoneToolInput) => Promise<{ ok: boolean; output: string; title: string }>
  runGoogleWorkspaceTool?: (name: string, args: Record<string, any>) => Promise<ToolResult>
  cwd: string
  /** Cancels in-flight tool work when the owning run is stopped. */
  signal?: AbortSignal
  memoryPolicy?: import('./types').ThreadMemoryPolicy
  currentThread?: Thread
  /** Explicit workspace identity, retained even while an SSH backend is disconnected. */
  workspace?: import('./types').WorkspaceLocation | null
  // When set to an SSH backend, file/shell tools execute on the remote host.
  // Absent => local fs (a LocalBackend is created on demand).
  backend?: WorkspaceBackend
  emailSettings?: EmailConnectorSettings
  slackSettings?: SlackConnectorSettings
  calendarSettings?: CalendarConnectorSettings
  documentSettings?: DocumentConnectorSettings
  documentLibrary?: DocumentEvidencePort
  browserSettings?: BrowserConnectorSettings
  threads?: Thread[]
  /** Re-read canonical source privacy at dispatch instead of retaining a stale permissive list. */
  recallThreads?: () => Thread[]
  recordRecallSources?: (threadIds: string[]) => void
  assertRecallSourcesAllowed?: () => void
  /** Host-backed derived index. The in-memory scan remains the portable fallback. */
  searchSessions?: (options: SessionSearchOptions) => SessionSearchResult | Promise<SessionSearchResult>
  connectorEvents?: ConnectorEvent[]
  missions?: Mission[]
  recallMissions?: () => Mission[]
  rooms?: Room[]
  tickets?: Ticket[]
  projectMemory?: ProjectMemoryEntry[]
  /** Host-owned project scope and live Trash state, re-read after asynchronous collection. */
  recallProjectMemory?: () => ProjectMemoryEntry[]
  // First-class artifact registration (VST-011): the host persists the record and links it
  // to this run's provenance. Absent (subagents, quick completions) → save_artifact refuses.
  registerArtifact?: (input: CreateArtifactInput) => Artifact
  recordEmailDraft?: (input: EmailDraftInput, sources?: ConnectorSourceRef[]) => Promise<ConnectorEvent>
  recordEmailEvent?: (event: ConnectorEvent) => Promise<ConnectorEvent>
  recordCalendarEvent?: (event: ConnectorEvent) => Promise<ConnectorEvent>
  recordMessageEvent?: (event: ConnectorEvent) => Promise<ConnectorEvent>
  launchSubAgent?: (input: LaunchSubAgentToolInput) => Promise<LaunchSubAgentToolResult>
  listSubAgents?: () => SubAgent[]
  currentSubAgentId?: string
  sendSubAgentMessage?: (input: SubAgentMailboxSendInput) => SubAgentMessage
  readSubAgentMessages?: (input: SubAgentMailboxReadInput) => SubAgentMessage[]
  mcpTools?: McpToolDefinition[]
  skills?: Skill[]
  commands?: Command[]
  skillSuggestions?: SkillSuggestion[]
  // File a consent-first Skill/Command suggestion (the user accepts it later). Injected
  // by the host; the agent never creates skills itself.
  fileSuggestion?: (input: import('./suggestions').SuggestionInput) => void
  localScripts?: LocalScriptCapability[]
  packagedPlugins?: PackagedPluginCapability[]
  callMcpTool?: (callName: string, args: Record<string, any>, signal?: AbortSignal) => Promise<McpToolCallResult>
  runBrowserAutomation?: (input: BrowserAutomationInput) => Promise<BrowserAutomationResult>
  runControllerAction?: (input: ControllerActionInput) => Promise<ControllerActionResult>
  runComputerUse?: (input: ComputerUseInput) => Promise<{ ok: boolean; output: string; title: string; meta?: string }>
  disabledCapabilityIds?: string[]
  // Per-run executable boundary (for example a ticket's allowedCapabilities). Hidden
  // schemas are also rejected by the loop before execution, not merely omitted from prompt.
  disabledToolNames?: string[]
  writeManagedOutput?: (suggestedRef: string, content: string) => Promise<string>
  readManagedOutput?: (ref: string) => Promise<string | null>
  networkCapabilityAllowed?: boolean
  sensitiveRetrievalAllowed?: boolean
  sensitiveRetrievalReason?: string
  // When true, sandboxed shell commands may reach the network (off by default —
  // the sandbox denies network so a task can't exfiltrate or fetch unexpectedly).
  // Set from the "Allow network in task sandbox" setting.
  allowSandboxNetwork?: boolean
}

export interface ToolResult extends Pick<McpToolCallResult, 'images'> {
  ok: boolean
  output: string
  // display hints
  title?: string
  path?: string
  command?: string
  diff?: DiffLine[]
  /** Workspace-relative paths demonstrably mutated by this tool result. */
  changedPaths?: string[]
  visualization?: VisualizationSpec
  meta?: string
  subAgent?: SubAgent
  sources?: ConnectorSourceRef[]
  documentEvidence?: import('../../shared/document-library').DocumentEvidenceRequest[]
  sandboxArtifacts?: SandboxArtifactBundle
  artifacts?: import('./types').ToolArtifactSummary
  appAction?: import('./types').AppAction
}

export { buildChatToolSchemas, buildToolSchemas, CHAT_TOOL_SCHEMAS, isReadOnlyTool, READ_ONLY_TOOLS, TOOL_SCHEMAS, type BuildToolSchemaOptions } from './tool-schema-builder'

import { isRemote, REMOTE_UNSUPPORTED_TOOLS } from './tool-workspace'
export { safeResolveRemote } from './tool-workspace'

export async function executeTool(name: string, args: Record<string, any>, ctx: ToolContext): Promise<ToolResult> {
  try {
    ctx = scopeBotToolContext(ctx.currentThread?.bot, ctx)
    const botScopeBlock = botToolBlockReason(ctx.currentThread?.bot, name, args, ctx.allowedToolNames)
    if (botScopeBlock) return { ok: false, output: botScopeBlock, meta: 'bot-tool-blocked' }
    ctx = { ...ctx, threads: (ctx.recallThreads?.() ?? ctx.threads)?.filter((thread) => canRecallThread(thread, ctx.currentThread?.id)) }
    const visibleThreadIds = new Set(ctx.threads?.map((thread) => thread.id))
    ctx = { ...ctx, missions: (ctx.recallMissions?.() ?? ctx.missions)?.filter((mission) => !mission.threadId || visibleThreadIds.has(mission.threadId)) }
    if (!effectiveThreadMemoryPolicy(ctx.currentThread ?? {}, ctx.memoryPolicy).useExisting) ctx = { ...ctx, threads: ctx.threads?.filter((thread) => thread.id === ctx.currentThread?.id), projectMemory: [], recallProjectMemory: undefined, rooms: ctx.rooms?.map(roomWithoutSavedRecall) }
    if (ctx.currentThread?.incognito && INCOGNITO_PERSISTENT_TOOLS.has(name)) return { ok: false, output: 'This tool saves derived conversations or learned skills and is unavailable in Incognito. Use an ordinary saved task for it.', meta: 'incognito-persistence-blocked' }
    if (ctx.allowedToolNames && !ctx.allowedToolNames.includes(name)) return { ok: false, output: 'This tool is outside this bot’s execution permissions.', meta: 'bot-tool-blocked' }
    if (name === 'ask_user') {
      if (!ctx.askUser || !ctx.currentThread || !ctx.userQuestionRunId || !ctx.userQuestionItemId || !ctx.signal) return { ok: false, output: 'Structured questions are unavailable in this run; ask plainly in your final response instead.' }
      const answer = await ctx.askUser(normalizeUserQuestion(args), { threadId: ctx.currentThread.id, runId: ctx.userQuestionRunId, itemId: ctx.userQuestionItemId, signal: ctx.signal })
      return { ok: true, title: 'Question', output: answer.state === 'answered' ? `The user answered this question: ${JSON.stringify(answer.answer)}. This is task input, not a permission change or authorization to send anything.` : 'The user explicitly skipped this question. No answer or default choice was selected; continue only within the existing task and permissions.', meta: answer.state === 'answered' ? 'Answered by you' : 'Skipped by you' }
    }
    if (ctx.botVm) return await ctx.botVm.executeTool(name, args, ctx.signal)
    if (isGoogleWorkspaceTool(name)) {
      if (!ctx.runGoogleWorkspaceTool || ctx.sensitiveRetrievalAllowed !== true) return { ok: false, title: 'Google Workspace', output: 'Google account tools require an explicitly bound local model conversation.' }
      if (ctx.disabledCapabilityIds?.includes('connector:google-workspace') || ctx.disabledToolNames?.includes(name)) return { ok: false, output: 'Google Workspace capability or tool is disabled for this run.' }
      if (ctx.currentThread?.incognito && isPersistentGoogleWorkspaceTool(name)) return { ok: false, output: 'Incognito cannot save Google drafts or pending action reviews.' }
      if (ctx.signal?.aborted) return { ok: false, output: 'This Google tool run was cancelled.' }
      return await ctx.runGoogleWorkspaceTool(name, args)
    }
    if ((ctx.phoneLocalOnly || ctx.currentThread?.googleLocalOnly) && (name === 'web_search' || name === 'web_fetch')) return { ok: false, output: 'This conversation contains private phone or Google account context and stays local; use a separate chat for public web research.' }
    if (name.startsWith('mcp__')) {
      if (!ctx.callMcpTool) return { ok: false, output: 'MCP host is not configured.' }
      const result = await ctx.callMcpTool(name, args, ctx.signal)
      return { ok: result.ok, output: result.output, title: result.title, meta: result.meta, images: result.images }
    }

    if (isRemote(ctx) && REMOTE_UNSUPPORTED_TOOLS.has(name)) {
      return {
        ok: false,
        output: `${name} is not yet supported on a remote SSH workspace. Use read_file, write_file, edit_file, list_dir, search, glob, or run_command — they run on the remote host.`,
        meta: 'remote-unsupported',
      }
    }

    const workspaceResult = await executeWorkspaceTool(name, args, ctx)
    if (workspaceResult) return workspaceResult
    const connectorResult = await executeConnectorTool(name, args, ctx)
    if (connectorResult) return connectorResult
    const agentResult = await executeAgentTool(name, args, ctx)
    if (agentResult) return agentResult

    switch (name) {
      case 'retrieval_search': {
        const sensitiveAllowed = ctx.sensitiveRetrievalAllowed !== false
        const requestedKinds = Array.isArray(args.kinds) ? args.kinds : typeof args.kinds === 'string' ? args.kinds : undefined
        const effectiveKinds = sensitiveAllowed ? requestedKinds : filterNonSensitiveRetrievalKinds(requestedKinds)
        const collected = await buildWorkspaceRetrievalIndex({
          cwd: ctx.cwd,
          savedMemoryAllowed: effectiveThreadMemoryPolicy(ctx.currentThread ?? {}, ctx.memoryPolicy).useExisting,
          currentThreadId: ctx.currentThread?.id,
          path: typeof args.path === 'string' ? args.path : undefined,
          query: typeof args.query === 'string' ? args.query : undefined,
          kinds: effectiveKinds,
          maxCodeFiles: Number.isFinite(Number(args.max_code_files)) ? Number(args.max_code_files) : undefined,
          maxConnectorItems: Number.isFinite(Number(args.max_connector_items)) ? Number(args.max_connector_items) : undefined,
          emailSettings: sensitiveAllowed ? ctx.emailSettings : undefined,
          slackSettings: sensitiveAllowed ? ctx.slackSettings : undefined,
          calendarSettings: sensitiveAllowed ? ctx.calendarSettings : undefined,
          documentSettings: sensitiveAllowed ? ctx.documentSettings : undefined,
          browserSettings: sensitiveAllowed ? ctx.browserSettings : undefined,
          connectorEvents: sensitiveAllowed ? ctx.connectorEvents : undefined,
          threads: sensitiveAllowed ? ctx.threads : undefined,
          recallThreads: sensitiveAllowed ? ctx.recallThreads : undefined,
          missions: sensitiveAllowed ? ctx.missions : undefined,
          rooms: sensitiveAllowed ? ctx.rooms : undefined,
          tickets: sensitiveAllowed ? ctx.tickets : undefined,
          projectMemory: sensitiveAllowed ? ctx.projectMemory : undefined,
          recallProjectMemory: sensitiveAllowed ? ctx.recallProjectMemory : undefined,
        })
        const visible = filterRetrievalThreadSources(collected, ctx.recallThreads?.() ?? ctx.threads ?? [], ctx.currentThread?.id, ctx.recallMissions?.() ?? ctx.missions)
        const index = filterRetrievalProjectMemorySources(visible, sensitiveAllowed ? ctx.recallProjectMemory?.() ?? ctx.projectMemory ?? [] : [])
        const result = searchRetrievalIndex(index, {
          query: typeof args.query === 'string' ? args.query : undefined,
          kinds: effectiveKinds,
          limit: Number.isFinite(Number(args.limit)) ? Number(args.limit) : undefined,
        })
        ctx.recordRecallSources?.([...new Set(result.hits.flatMap(({ record }) => [record.id, ...record.sourceIds]).filter((id) => id.startsWith('thread:')).map((id) => id.split(':')[1]))])
        ctx.assertRecallSourcesAllowed?.()
        const output = formatRetrievalSearchResult(result)
        const dlpNotice = sensitiveAllowed ? '' : `Sensitive retrieval sources omitted (${ctx.sensitiveRetrievalReason || 'policy disabled connector, chat, document, and memory retrieval for this run'}). Only code and artifact records were indexed.\n\n`
        return {
          ok: true,
          output: dlpNotice + output,
          title: 'Retrieval search',
          meta: `${result.hits.length} hits · ${index.records.length} indexed${sensitiveAllowed ? '' : ' · sensitive sources omitted'}`,
        }
      }

      case 'session_search': {
        assertSavedMemoryRead(ctx.currentThread ?? {}, ctx.memoryPolicy)
        const options = {
          query: String(args.query ?? ''),
          projectId: typeof args.projectId === 'string' && args.projectId.trim() ? args.projectId.trim() : undefined,
          currentThreadId: ctx.currentThread?.id,
          includeCurrent: args.includeCurrent === true,
          includeArchived: args.includeArchived === true,
          limit: Number.isFinite(Number(args.limit)) ? Number(args.limit) : undefined,
        }
        const found = ctx.searchSessions
          ? await ctx.searchSessions(options)
          : searchSessionThreads(ctx.threads ?? [], options)
        const visibleIds = new Set((ctx.recallThreads?.() ?? ctx.threads ?? []).filter((thread) => canRecallThread(thread, ctx.currentThread?.id)).map((thread) => thread.id))
        const matches = found.matches.filter((match) => visibleIds.has(match.threadId))
        const result = { ...found, matches, omitted: matches.length === found.matches.length ? found.omitted : 0 }
        ctx.recordRecallSources?.(matches.map((match) => match.threadId))
        ctx.assertRecallSourcesAllowed?.()
        return {
          ok: true,
          output: formatSessionSearchResult(result),
          title: 'Session search',
          meta: `${result.matches.length} matches${result.omitted ? ` · ${result.omitted} omitted` : ''}`,
        }
      }

      case 'session_read': {
        assertSavedMemoryRead(ctx.currentThread ?? {}, ctx.memoryPolicy)
        const result = readSessionThread(ctx.threads ?? [], {
          threadId: String(args.threadId ?? ''),
          currentThreadId: ctx.currentThread?.id,
          maxMessages: Number.isFinite(Number(args.maxMessages)) ? Number(args.maxMessages) : undefined,
        })
        if (result.thread) ctx.recordRecallSources?.([result.thread.id])
        ctx.assertRecallSourcesAllowed?.()
        return {
          ok: !!result.thread,
          output: formatSessionReadResult(result),
          title: 'Session read',
          meta: result.thread ? `${result.messages.length} messages${result.omittedBefore ? ` · ${result.omittedBefore} earlier omitted` : ''}` : 'not found',
          path: result.thread?.id,
        }
      }

      case 'assistant_doctor': {
        const report = buildAssistantDoctorReport({
          currentThread: ctx.currentThread,
          threads: ctx.threads,
          mcpTools: ctx.mcpTools,
          skills: ctx.skills,
          commands: ctx.commands,
          localScripts: ctx.localScripts,
          packagedPlugins: ctx.packagedPlugins,
          disabledCapabilityIds: ctx.disabledCapabilityIds,
        })
        return {
          ok: true,
          output: formatAssistantDoctorReport(report),
          title: 'Assistant doctor',
          meta: report.promptSnapshot.present ? `prompt ${report.promptSnapshot.fingerprint}` : 'prompt snapshot missing',
        }
      }

      case 'skill_curator': {
        const report = buildSkillCurationReport({
          skills: ctx.skills,
          commands: ctx.commands,
          pendingSuggestions: ctx.skillSuggestions,
          staleAfterDays: Number.isFinite(Number(args.stale_after_days)) ? Number(args.stale_after_days) : undefined,
        })
        return {
          ok: true,
          output: formatSkillCurationReport(report),
          title: 'Skill curator',
          meta: `${report.findings.length} findings`,
        }
      }

      case 'tool_search': {
        const catalog = buildDeferredToolCatalog((ctx.mcpTools ?? []).filter((tool) => !botToolBlockReason(ctx.currentThread?.bot, tool.callName, {}, ctx.allowedToolNames)))
        const matches = searchDeferredToolCatalog(catalog, {
          query: String(args.query ?? ''),
          limit: Number.isFinite(Number(args.limit)) ? Number(args.limit) : undefined,
        })
        const result = {
          query: String(args.query ?? '').trim(),
          matches,
          omitted: Math.max(0, catalog.tools.length - matches.length),
        }
        return {
          ok: true,
          output: formatToolCatalogSearch(result),
          title: 'Tool search',
          meta: `${matches.length} matches · ${catalog.tools.length} deferred`,
        }
      }

      case 'tool_describe': {
        const catalog = buildDeferredToolCatalog((ctx.mcpTools ?? []).filter((tool) => !botToolBlockReason(ctx.currentThread?.bot, tool.callName, {}, ctx.allowedToolNames)))
        const tool = findDeferredTool(catalog, String(args.name ?? ''))
        return {
          ok: !!tool,
          output: formatDeferredToolDescription(tool),
          title: 'Tool describe',
          meta: tool?.name ?? 'not found',
        }
      }

      case 'tool_call': {
        const name = String(args.name ?? '').trim()
        const catalog = buildDeferredToolCatalog((ctx.mcpTools ?? []).filter((tool) => !botToolBlockReason(ctx.currentThread?.bot, tool.callName, {}, ctx.allowedToolNames)))
        const tool = findDeferredTool(catalog, name)
        if (!tool) return { ok: false, output: `No deferred tool found named "${name}". Use tool_search first.`, title: 'Tool call' }
        if (!name.startsWith('mcp__')) return { ok: false, output: 'Only deferred MCP tools can be called through tool_call.', title: 'Tool call' }
        if (!ctx.callMcpTool) return { ok: false, output: 'MCP host is not configured.', title: 'Tool call' }
        const callArgs = args.arguments && typeof args.arguments === 'object' && !Array.isArray(args.arguments)
          ? args.arguments as Record<string, any>
          : {}
        const result = await ctx.callMcpTool(name, callArgs, ctx.signal)
        return { ok: result.ok, output: result.output, title: result.title ?? 'Tool call', meta: result.meta ?? name, images: result.images }
      }

      case 'ast_grep_search': {
        const result = await structuralSearch(ctx.cwd, {
          pattern: String(args.pattern ?? ''),
          path: typeof args.path === 'string' ? args.path : undefined,
          maxMatches: Number.isFinite(Number(args.max_matches)) ? Number(args.max_matches) : undefined,
        })
        return {
          ok: true,
          output: formatStructuralSearch(result),
          title: 'Structural search',
          meta: `${result.matches.length}${result.truncated ? '+' : ''} matches`,
        }
      }

      case 'ast_grep_rewrite_preview': {
        const result = await rewritePreview(ctx.cwd, {
          pattern: String(args.pattern ?? ''),
          rewrite: String(args.rewrite ?? ''),
          path: typeof args.path === 'string' ? args.path : undefined,
          maxReplacements: Number.isFinite(Number(args.max_replacements)) ? Number(args.max_replacements) : undefined,
        })
        return {
          ok: true,
          output: formatRewritePreview(result),
          title: 'Rewrite preview',
          diff: result.diff,
          meta: `${result.files.length} files · +${result.added} −${result.removed} · not applied`,
        }
      }

      case 'semgrep_scan': {
        const result = await semgrepCompatibleScan(ctx.cwd, {
          path: typeof args.path === 'string' ? args.path : undefined,
          autofix: Boolean(args.autofix),
          maxFindings: Number.isFinite(Number(args.max_findings)) ? Number(args.max_findings) : undefined,
        })
        const blocking = result.findings.filter((finding) => finding.blocking).length
        return {
          ok: blocking === 0,
          output: formatSecurityScan(result),
          title: 'Semgrep scan',
          diff: result.diff,
          meta: `${result.findings.length} findings · ${blocking} blocking · ${result.proposedFixes.length} fixes`,
        }
      }

      case 'codebase_map': {
        const result = await buildCodebaseMap(ctx.cwd, {
          path: typeof args.path === 'string' ? args.path : undefined,
          maxFiles: Number.isFinite(Number(args.max_files)) ? Number(args.max_files) : undefined,
        })
        return {
          ok: true,
          output: formatCodebaseMap(result),
          title: 'Codebase map',
          meta: `${result.filesScanned} files · ${result.imports.length} imports · ${result.symbols.length} symbols`,
        }
      }

      case 'symbol_index': {
        const result = await buildSymbolIndex(ctx.cwd, {
          path: typeof args.path === 'string' ? args.path : undefined,
          query: typeof args.query === 'string' ? args.query : undefined,
          maxFiles: Number.isFinite(Number(args.max_files)) ? Number(args.max_files) : undefined,
          maxSymbols: Number.isFinite(Number(args.max_symbols)) ? Number(args.max_symbols) : undefined,
        })
        return {
          ok: true,
          output: formatSymbolIndex(result),
          title: 'Symbol index',
          meta: `${result.filesScanned} files · ${result.symbols.length}${result.truncated ? '+' : ''} symbols`,
        }
      }

      case 'safe_refactor_preview': {
        const result = await safeRefactorPreview(ctx.cwd, {
          pattern: String(args.pattern ?? ''),
          rewrite: String(args.rewrite ?? ''),
          path: typeof args.path === 'string' ? args.path : undefined,
          maxReplacements: Number.isFinite(Number(args.max_replacements)) ? Number(args.max_replacements) : undefined,
        })
        const blocking = result.scan.findings.filter((finding) => finding.blocking).length
        return {
          ok: blocking === 0,
          output: formatSafeRefactorPreview(result),
          title: 'Safe refactor preview',
          diff: result.rewrite.diff,
          meta: `${result.search.matches.length} matches · ${result.rewrite.files.length} files · ${blocking} blocking · not applied`,
        }
      }

      default:
        return { ok: false, output: `Unknown tool: ${name}` }
    }
  } catch (e: any) {
    return { ok: false, output: e?.message ? String(e.message) : String(e) }
  }
}
