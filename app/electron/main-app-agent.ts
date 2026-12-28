import { app, Notification } from 'electron'
import { randomUUID } from 'node:crypto'
import { loadSkillTrust, saveSkillTrust, saveSchedulerLease } from './store'
import { store } from './main/state'
import { APP_NAME } from './main/early-electron-paths'
import { assertClusterWorkspaceIdle, quiesceClusterWorkspace } from './main/host/cluster-runtime'
import { quiesceDocumentLibrary, resumeDocumentLibrary, purgeDocumentLibrary } from './main/host/document-library-runtime'
import { quiesceModelHelpers, resumeModelHelpers } from './main/host/model-helper-runtime'
import { quiesceModelQualifications, resumeModelQualifications, purgeModelQualifications } from './main/host/model-qualification-runtime'
import { auditEvent, requireSecurityRole } from './main/host/audit'
import { createDurableApprovalRuleStore, type ApprovalRuleDetails } from './main/host/approval-rule-store'
import type { ApprovalRuleContext } from './agent/approval-rules'
import type { ApprovalPolicyScope } from './agent/approval-policy'
import type { EventSpineHost } from './agent/event-spine-host'
import { createObserverHub, type ObserverHub } from './agent/observer-hooks'
import { createEmitHelpers, type EmitHelpers } from './main/host/emit-helpers'
import { createRunAttention } from './main/host/run-attention'
import { sendToRenderer } from './main/host/renderer-events'
import { persistJobs, persistMissions, persistRooms, persistThreads, persistTickets, persistSubAgents, persistSettingsCritical } from './main/host/persistence'
import { createRoomJobRuntime, type RoomJobRuntime } from './main/host/room-job-runtime'
import { createJobMissionCore } from './main/host/job-mission-core'
import { createMissionRuntime, type MissionRuntime } from './main/host/mission-runtime'
import { createSecurityPurgeRuntime, buildSecurityPurgeConfig } from './main/host/security-purge-runtime'
import { googleWorkspaceService } from './main/host/google-workspace-runtime'
import { createToolContextRuntime, type ToolContextRuntime } from './main/host/tool-context-runtime'
import { createProjectSkillsRuntime, type ProjectSkillsRuntime } from './main/host/project-skills-runtime'
import { createApprovalRuntime, isHighRiskTool } from './main/host/approval-runtime'
import { createTicketWorkerRuntime, type TicketWorkerInput, type TicketWorkerRuntime } from './main/host/ticket-worker-runtime'
import { createTelegramRemoteRuntime } from './main/host/telegram-remote-runtime'
import { createTelegramRemoteDispatch } from './main/host/telegram-remote-dispatch'
import { createBotPollingRuntime, type BotPollingRuntime } from './main/host/bot-polling-runtime'
import { createAutomationRuntime, registerAutomationIpc, type AutomationRuntime } from './main/host/automations'
import type { ThreadRuntime, ThreadRunAdmission } from './main/host/thread-runtime'
import type { SshManager } from './main/host/ssh'
import type { WorkspaceMutationGuard } from './main/host/workspace-mutation-guard'
import type { ConnectorRuntime } from './main/host/connector-runtime'
import type { RemoteControlServer } from './agent/remote-control'
import type { McpHost } from './agent/mcp-client'
import type { PairingRegistry } from './agent/pairing-sessions'
import type { SchedulerLease } from './agent/automation-scheduler'
import { phoneHost } from './main/host/phone-host'
import { getBotVmHost } from './main/host/bot-vm-host'
import { getUserQuestionHost } from './main/host/user-question-host'
import { runBrowserAutomation } from './main/host/browser-automation'
import { engineService } from './main/host/engine-runtime'
import { effectiveContextLimit } from './main/host/context-limit'
import { renderProjectMemoryBucket } from './main/host/project-memory-renderer'
import { hostPluginRuntime } from './agent/plugin-runtime'
import { streamChat } from './agent/openai'
import { steerExistingRoom } from './main/host/room-steering-runtime'
import { auditModelRoute } from './main/host/provider-runtime'
import type { BotControlRuntime } from './main/host/bot-control'
import type { JobHandle } from './main/host/approval-runtime'
import type { Job, JobApprovalDecision, SecurityPurgeResult, StartRunPayload, Thread, ApprovalRule, McpToolDefinition, McpToolCallResult } from './agent/types'
import type { JobPatch } from './agent/jobs'
import type { CheckpointService } from './main/host/checkpoint-runtime'

interface MainAppThreadHost extends Pick<ThreadRuntime, 'applyEventToThread' | 'timelineErrorSince' | 'timelineError' | 'markRouteErrorRecovered' | 'injectThreadRouteHandoff' | 'cancelThreadRun' | 'drainThreadCues' | 'waitForThreadCue' | 'addThreadNotice' | 'markUndrainedCues' | 'clearCues'> {}

interface MainAppAgentDeps {
  remoteServer: RemoteControlServer
  mcpHost: McpHost
  sshManager: SshManager
  connectorRuntime: ConnectorRuntime
  workspaceMutationGuard: WorkspaceMutationGuard
  pairingRegistry: PairingRegistry
  persistPairingSessions(): Promise<void>
  aborters: Map<string, AbortController>
  pendingApprovals: Map<string, (decision: JobApprovalDecision) => void>
  pendingApprovalMeta: Map<string, { threadId: string; itemId: string; tool: string; policy: ApprovalPolicyScope }>
  startThreadRun(payload: StartRunPayload, existingJob?: Job, admission?: ThreadRunAdmission): Promise<{ runId: string }>
  getThreadHost(): MainAppThreadHost
  getCheckpoints(): CheckpointService
  getProviderStatusRuntime(): { status(): { statuses: Record<string, unknown> }; clear(): Promise<void>; quiesce(): Promise<void>; resume(): void }
  getLoopHost(): { quiesceAndClear(): Promise<void>; resumeAfterPurge(): void }
  getQuestionPersistence(): { drain(): Promise<void> }
  setAutomationRuntime(runtime: AutomationRuntime): void
}

export interface MainAppAgent extends EmitHelpers {
  findApprovalRule(scope: 'tool' | 'connector', key: string, context?: ApprovalRuleContext): Promise<ApprovalRule | null>
  rememberApprovalRule(scope: 'tool' | 'connector', key: string, decision: 'allow' | 'deny', duration?: 'always', details?: ApprovalRuleDetails): Promise<ApprovalRule | null>
  aborters: Map<string, AbortController>
  pendingApprovals: Map<string, (decision: JobApprovalDecision) => void>
  pendingApprovalMeta: Map<string, { threadId: string; itemId: string; tool: string; policy: ApprovalPolicyScope }>
  roomAborters: Map<string, AbortController>
  runningMissions: Set<string>
  missionAborters: Map<string, AbortController>
  missionApprovalResolvers: Map<string, (decision: JobApprovalDecision) => void>
  abortAndWaitMissionsForArchive(target: { projectId?: string | null; threadId?: string | null }): Promise<void>
  patchJob(job: Job | null, patch: JobPatch): Job | null
  replaceJobResult(result: { jobs: Job[]; job: Job | null }): Job
  roomJobApi: Pick<RoomJobRuntime, 'appendRoomSupervisorEvent' | 'ticketsForRoom' | 'patchRoomSupervisorJob' | 'parkRoomIfWorkRemains' | 'rememberJob' | 'activeJob' | 'roomWorkerBudget' | 'ensureRoomSupervisorMission' | 'finishRoomSupervisorMission' | 'claimJob' | 'heartbeatJob' | 'finishJob' | 'reconcileStuckJobs'>
  missionApi: Pick<MissionRuntime, 'runMission'>
  observerHub: ObserverHub
  projectSkills: ProjectSkillsRuntime
  fullToolContext: ToolContextRuntime['fullToolContext']
  runReadOnlySubAgent: ToolContextRuntime['runReadOnlySubAgent']
  mcpToolContext(): { mcpTools: McpToolDefinition[]; callMcpTool(callName: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<McpToolCallResult> }
  approvalResolver(controller: AbortController, jobHandle?: JobHandle): (callId: string) => Promise<JobApprovalDecision>
  persistJobApproval(jobHandle: JobHandle | undefined, callId: string, meta: { threadId: string; itemId: string; tool: string; policy: ApprovalPolicyScope }): void
  resolvePersistedJobApproval(callId: string, decision: JobApprovalDecision, jobHandle?: JobHandle): Job | null
  ticketWorkerRuntime: TicketWorkerRuntime
  startTicketWork: TicketWorkerRuntime['startTicketWork']
  botControlRuntime(): BotControlRuntime
  botPollingApi: Pick<BotPollingRuntime, 'startBotControlPolling' | 'pollTelegramUpdates' | 'stopBotControlPolling'>
  telegramRemoteRuntime: { cancelPending(): void }
  automationRuntime: AutomationRuntime
  purgeLocalMemory(): Promise<SecurityPurgeResult>
  getSpineHost(): EventSpineHost | null
  setSpineHost(host: EventSpineHost): void
  setBootSchedulerLease(lease: SchedulerLease | null): void
  JOB_LEASE_OWNER: string
  THREAD_JOB_HEARTBEAT_MS: number
  DEFAULT_ROOM_WORKER_BUDGET: { maxActive: number; maxStarts: number }
}

export function createMainAppAgent(deps: MainAppAgentDeps): MainAppAgent {
const {
  remoteServer, mcpHost, sshManager, connectorRuntime, workspaceMutationGuard,
  pairingRegistry, persistPairingSessions, aborters, pendingApprovals, pendingApprovalMeta,
  startThreadRun, getThreadHost, getCheckpoints, getProviderStatusRuntime, getLoopHost,
  getQuestionPersistence, setAutomationRuntime,
} = deps
const { recordEmailDraft, recordEmailEvent, recordCalendarEvent, recordMessageEvent, rememberConnectorEvents } = connectorRuntime
let automationRuntime: AutomationRuntime
let observerHub: ObserverHub
function applyEventToThread(...args: Parameters<ThreadRuntime['applyEventToThread']>) { return getThreadHost().applyEventToThread(...args) }
function timelineErrorSince(...args: Parameters<ThreadRuntime['timelineErrorSince']>) { return getThreadHost().timelineErrorSince(...args) }
function timelineError(...args: Parameters<ThreadRuntime['timelineError']>) { return getThreadHost().timelineError(...args) }
function markRouteErrorRecovered(...args: Parameters<ThreadRuntime['markRouteErrorRecovered']>) { return getThreadHost().markRouteErrorRecovered(...args) }
function injectThreadRouteHandoff(...args: Parameters<ThreadRuntime['injectThreadRouteHandoff']>) { return getThreadHost().injectThreadRouteHandoff(...args) }
function cancelThreadRun(...args: Parameters<ThreadRuntime['cancelThreadRun']>) { return getThreadHost().cancelThreadRun(...args) }
function drainThreadCues(...args: Parameters<ThreadRuntime['drainThreadCues']>) { return getThreadHost().drainThreadCues(...args) }
function waitForThreadCue(...args: Parameters<ThreadRuntime['waitForThreadCue']>) { return getThreadHost().waitForThreadCue(...args) }
function addThreadNotice(...args: Parameters<ThreadRuntime['addThreadNotice']>) { return getThreadHost().addThreadNotice(...args) }
function markUndrainedCues(...args: Parameters<ThreadRuntime['markUndrainedCues']>) { return getThreadHost().markUndrainedCues(...args) }
function clearThreadCues() { return getThreadHost().clearCues() }
const approvalRuleStore = createDurableApprovalRuleStore({
  getRules: () => store.settings.approvalRules ?? [],
  setRules: (approvalRules) => { store.settings = { ...store.settings, approvalRules } },
  persist: (label) => persistSettingsCritical(label, store.settings),
  newId: () => randomUUID(),
  onSkipped: ({ scope, key, reason }) => auditEvent('approval.rule_skipped', { scope, key, reason }),
  onChanged: ({ action, scope, key, previous, next }) => auditEvent('approval.rule_changed', {
    action,
    scope,
    key,
    previous,
    next: {
      decision: next.decision,
      duration: next.duration,
      projectId: next.projectId,
      workspace: next.workspace,
      expiresAt: next.expiresAt,
      maxUses: next.maxUses,
      useCount: next.useCount,
    },
  }),
})

function findApprovalRule(scope: 'tool' | 'connector', key: string, context: ApprovalRuleContext = {}) {
  return approvalRuleStore.find(scope, key, context)
}

function rememberApprovalRule(
  scope: 'tool' | 'connector',
  key: string,
  decision: 'allow' | 'deny',
  duration: 'always' = 'always',
  details: ApprovalRuleDetails = {},
) {
  return approvalRuleStore.remember(scope, key, decision, duration, details)
}



const roomAborters = new Map<string, AbortController>()
// Observer hooks + ordered event spine are forward-declared here so the emit helpers factory
// below can close over them lazily; both are assigned later in the bootstrap (observerHub at
// its VST-012 construction, spineHost during app-ready spine restore).
let spineHost: EventSpineHost | null = null

// Run notifications (click opens the thread) and the needs-you dock badge. Each notification stays
// referenced until clicked or closed so macOS can still deliver the click.
const liveNotifications = new Set<Notification>()
const runAttention = createRunAttention({
  isIncognito: (id) => {
    const thread = store.threads.find((thread) => thread.id === id)
    // Approval runtime calls attention directly, so admission must protect both
    // phone-derived titles and Incognito even when the event emitter is bypassed.
    return !thread || thread.incognito === true || thread.phoneLocalOnly === true || thread.googleLocalOnly === true
  },
  enabled: () => store.settings?.notifyRuns !== false,
  focused: () => { try { return !!store.win && !store.win.isDestroyed() && store.win.isFocused() } catch { return false } },
  // Headless hosts have no window to bring forward, so they never notify.
  supported: () => !!store.win && Notification.isSupported(),
  threadTitle: (id) => store.threads.find((t) => t.id === id)?.title,
  notify: (notice) => {
    const n = new Notification({ title: notice.title, body: notice.body })
    liveNotifications.add(n)
    n.on('click', () => {
      liveNotifications.delete(n)
      const win = store.win
      try { if (win && !win.isDestroyed()) { win.show(); win.focus() } } catch { /* best effort */ }
      sendToRenderer('app:open-thread', notice.threadId)
    })
    n.on('close', () => { liveNotifications.delete(n) })
    n.show()
  },
  setBadge: (text) => { app.dock?.setBadge(text) },
})

const {
  emitRoom,
  emitTicket,
  emitAutomation,
  emitJob,
  emitMission,
  emitIncident,
  replaceMission,
  getMission,
  ensureRemoteControlToken,
  emitToRenderer,
} = createEmitHelpers({
  remoteServer: () => remoteServer,
  spineHost: () => spineHost,
  observerHub: () => observerHub,
  persistMissions,
  onAgentEvent: (e) => runAttention.observe(e),
})

const JOB_LEASE_OWNER = `${APP_NAME}:${process.pid}`
const THREAD_JOB_HEARTBEAT_MS = 30_000
const DEFAULT_ROOM_WORKER_BUDGET = { maxActive: 2, maxStarts: 4 }
const ROOM_WORKER_SLEEP_WAKE_MS = 2 * 60_000

let roomJobRuntime: RoomJobRuntime
// Lazy-accessor bundle: replaces 14 hoisted forwarder shims. Each arrow captures
// `roomJobRuntime` by reference and reads it at call time (after the assignment below),
// exactly as the hoisted `function` shims did.
const roomJobApi = {
  appendRoomSupervisorEvent: (...args: Parameters<RoomJobRuntime['appendRoomSupervisorEvent']>) => roomJobRuntime.appendRoomSupervisorEvent(...args),
  ticketsForRoom: (...args: Parameters<RoomJobRuntime['ticketsForRoom']>) => roomJobRuntime.ticketsForRoom(...args),
  patchRoomSupervisorJob: (...args: Parameters<RoomJobRuntime['patchRoomSupervisorJob']>) => roomJobRuntime.patchRoomSupervisorJob(...args),
  parkRoomIfWorkRemains: (...args: Parameters<RoomJobRuntime['parkRoomIfWorkRemains']>) => roomJobRuntime.parkRoomIfWorkRemains(...args),
  rememberJob: (...args: Parameters<RoomJobRuntime['rememberJob']>) => roomJobRuntime.rememberJob(...args),
  activeJob: (...args: Parameters<RoomJobRuntime['activeJob']>) => roomJobRuntime.activeJob(...args),
  roomWorkerBudget: (...args: Parameters<RoomJobRuntime['roomWorkerBudget']>) => roomJobRuntime.roomWorkerBudget(...args),
  ensureRoomSupervisorMission: (...args: Parameters<RoomJobRuntime['ensureRoomSupervisorMission']>) => roomJobRuntime.ensureRoomSupervisorMission(...args),
  finishRoomSupervisorMission: (...args: Parameters<RoomJobRuntime['finishRoomSupervisorMission']>) => roomJobRuntime.finishRoomSupervisorMission(...args),
  claimJob: (...args: Parameters<RoomJobRuntime['claimJob']>) => roomJobRuntime.claimJob(...args),
  heartbeatJob: (...args: Parameters<RoomJobRuntime['heartbeatJob']>) => roomJobRuntime.heartbeatJob(...args),
  finishJob: (...args: Parameters<RoomJobRuntime['finishJob']>) => roomJobRuntime.finishJob(...args),
  reconcileStuckJobs: () => roomJobRuntime.reconcileStuckJobs(),
}
roomJobRuntime = createRoomJobRuntime({
  defaultRoomWorkerBudget: DEFAULT_ROOM_WORKER_BUDGET,
  jobLeaseOwner: JOB_LEASE_OWNER,
  roomWorkerSleepWakeMs: ROOM_WORKER_SLEEP_WAKE_MS,
  emitRoom,
  emitJob,
  emitMission,
  persistJobs,
  persistMissions,
  patchJob,
  replaceMission,
})

// ---- Mission executor: drive runAgent under a hardened headless posture ----
// Shared mutable substrate (running-missions set, abort map, approval-resolver bridge,
// job patch/replace helpers) lives in its own module so the mission/room-job/job-control/
// security-purge runtimes share a single identity for these collections.
const jobMissionCore = createJobMissionCore({ persistJobs, emitJob })
const runningMissions = jobMissionCore.runningMissions
const missionAborters = jobMissionCore.missionAborters
const missionApprovalResolvers = jobMissionCore.missionApprovalResolvers
const abortAndWaitMissionsForArchive = jobMissionCore.abortAndWaitMissionsForArchive
function patchJob(job: Job | null, patch: JobPatch): Job | null { return jobMissionCore.patchJob(job, patch) }
function replaceJobResult(result: { jobs: Job[]; job: Job | null }): Job { return jobMissionCore.replaceJobResult(result) }

let missionRuntime: MissionRuntime
// Lazy-accessor bundle: replaces the runMission forwarder shim.
const missionApi = {
  runMission: (...args: Parameters<MissionRuntime['runMission']>) => missionRuntime.runMission(...args),
}

missionRuntime = createMissionRuntime({
  runningMissions,
  missionAborters,
  missionApprovalResolvers,
  claimJob: roomJobApi.claimJob,
  patchJob,
  heartbeatJob: roomJobApi.heartbeatJob,
  finishJob: roomJobApi.finishJob,
  getMission,
  replaceMission,
  fullToolContext,
  renderProjectMemoryBucket,
  applyEventToThread,
  timelineErrorSince,
  timelineError,
  isHighRiskTool,
  pendingApprovalMeta,
  persistJobApproval,
  resolvePersistedJobApproval,
  markRouteErrorRecovered,
  injectThreadRouteHandoff,
  effectiveContextLimit,
  workspaceMutationGuard,
})

const securityPurgeRuntime = createSecurityPurgeRuntime(buildSecurityPurgeConfig({
  quiesceDocumentLibrary: async () => { await Promise.all([quiesceDocumentLibrary(), quiesceModelQualifications(), quiesceModelHelpers(), quiesceClusterWorkspace()]) },
  resumeDocumentLibrary: () => { resumeDocumentLibrary(); resumeModelQualifications(); resumeModelHelpers() },
  purgeDocumentLibrary: async () => { await purgeDocumentLibrary(); await purgeModelQualifications() },
  quiescePhoneControl: async () => { await phoneHost()?.service.disconnect() },
  quiesceBotVms: async () => { await getBotVmHost()?.quiesce() },
  purgeBotVmData: async () => { await getBotVmHost()?.purgeOwnedData() },
  purgeGoogleWorkspaceDrafts: () => googleWorkspaceService().purgeLocalDrafts(),
  resumeBotVms: () => { getBotVmHost()?.resume() },
  quiesceUserQuestions: async () => { await getUserQuestionHost()?.quiesce(); await getQuestionPersistence().drain() },
  resumeUserQuestions: () => { getUserQuestionHost()?.resume() },
  aborters,
  roomAborters,
  missionAborters,
  pendingApprovals,
  pendingApprovalMeta,
  missionApprovalResolvers,
  workspaceMutationGuard,
  automationRuntime: () => automationRuntime,
  clearThreadCues,
  checkpoints: getCheckpoints,
  pairingRegistry,
  persistPairingSessions,
  spineHost: () => spineHost,
  providerStatusRuntime: getProviderStatusRuntime,
  loopHost: getLoopHost,
  engineService,
}))
async function purgeLocalMemory(): Promise<SecurityPurgeResult> {
  requireSecurityRole('owner', 'purge local memory')
  assertClusterWorkspaceIdle()
  await quiesceClusterWorkspace()
  return securityPurgeRuntime.purgeLocalMemory()
}

function botControlRuntime() {
  return {
    abortRoom: (roomId: string) => roomAborters.get(roomId)?.abort(),
    hasActiveRoom: (roomId: string) => roomAborters.has(roomId),
    emitRoom,
    rememberConnectorEvents,
  }
}

function mcpToolContext() {
  return {
    mcpTools: mcpHost.toolDefinitions(),
    callMcpTool: (callName: string, args: Record<string, any>, signal?: AbortSignal) => mcpHost.callTool(callName, args, signal),
  }
}

let toolContextRuntime: ToolContextRuntime
// Hoisted forwarder shims: function declarations are hoisted so missionRuntime
// (constructed above) can reference them before toolContextRuntime is assigned.
function runReadOnlySubAgent(...args: Parameters<ToolContextRuntime['runReadOnlySubAgent']>) { return toolContextRuntime.runReadOnlySubAgent(...args) }
function fullToolContext(...args: Parameters<ToolContextRuntime['fullToolContext']>) { return toolContextRuntime.fullToolContext(...args) }
// Observer hooks (VST-012): read-only, fail-open observation of session/turn/api/tool/
// approval/subagent/remote events with sanitized bounded payloads.
observerHub = createObserverHub()

// Repo-authored project skills (VST-010): hash-pinned trust, scan cache for run contexts.
const projectSkills = createProjectSkillsRuntime({ loadTrust: loadSkillTrust, saveTrust: saveSkillTrust })

toolContextRuntime = createToolContextRuntime({
  sshManager,
  persistSubAgents,
  persistThreads,
  applyEventToThread,
  emitToRenderer,
  emitPluginEvent: (event) => { void hostPluginRuntime.emitAgentEvent(event) },
  renderProjectMemoryBucket,
  recordEmailDraft,
  recordEmailEvent,
  recordCalendarEvent,
  recordMessageEvent,
  runBrowserAutomation,
  mcpToolContext,
  cancelThreadRun,
  projectSkills: (projectId, workspace) => projectSkills.cachedProjectSkills(projectId, workspace),
  observe: (kind, payload) => observerHub.emit(kind, { payload }),
})

// Trust UI + review flow (VST-010), first-class artifacts (VST-011), observer health
// (VST-012), provider-rate-limit read, bare agent start/cue/cancel, loop controls, and
// window actions are registered together by registerMiscIpc() further below, once every
// dependency (loopHost, threadRuntime, providerStatusRuntime, …) is initialized.

const approvalRuntime = createApprovalRuntime({
  pendingApprovals,
  pendingApprovalMeta,
  emitJob,
  emitToRenderer,
  findApprovalRule,
  patchJob,
  persistJobs,
  persistThreads,
  // "Your turn": badge the dock and, in the background, notify; the click opens the thread.
  onApprovalPending: ({ threadId, tool }) => runAttention.approvalPending({ threadId, tool }),
})
// Lazy-accessor bundle: replaces the persistJobApproval / resolvePersistedJobApproval /
// approvalResolver forwarder shims.
// Hoisted forwarder shims: function declarations are hoisted so missionRuntime
// (constructed above) can reference them before approvalRuntime is assigned.
function persistJobApproval(...args: Parameters<typeof approvalRuntime.persistJobApproval>) { return approvalRuntime.persistJobApproval(...args) }
function resolvePersistedJobApproval(...args: Parameters<typeof approvalRuntime.resolvePersistedJobApproval>) { return approvalRuntime.resolvePersistedJobApproval(...args) }
function approvalResolver(...args: Parameters<typeof approvalRuntime.approvalResolver>) { return approvalRuntime.approvalResolver(...args) }

let ticketWorkerRuntime: TicketWorkerRuntime
function startTicketWork(input: TicketWorkerInput): Promise<Thread> {
  return ticketWorkerRuntime.startTicketWork(input)
}
ticketWorkerRuntime = createTicketWorkerRuntime({
  persistThreads,
  persistTickets,
  emitTicket,
  appendRoomSupervisorEvent: roomJobApi.appendRoomSupervisorEvent,
  claimJob: roomJobApi.claimJob,
  patchJob,
  fullToolContext,
  drainThreadCues,
  waitForThreadCue,
  approvalResolver,
  timelineErrorSince,
  timelineError,
  isHighRiskTool,
  emitToRenderer,
  addThreadNotice,
  auditModelRoute,
  markRouteErrorRecovered,
  injectThreadRouteHandoff,
  aborters,
  workspaceMutationGuard,
  applyEventToThread,
  activeJob: roomJobApi.activeJob,
  finishJob: roomJobApi.finishJob,
  markUndrainedCues,
  effectiveContextLimit,
})


let botPollingRuntime: BotPollingRuntime
// Lazy-accessor bundle: replaces the startBotControlPolling / pollTelegramUpdates /
// stopBotControlPolling forwarder shims.
const botPollingApi = {
  startBotControlPolling: () => botPollingRuntime.startBotControlPolling(),
  pollTelegramUpdates: (...args: Parameters<BotPollingRuntime['pollTelegramUpdates']>) => botPollingRuntime.pollTelegramUpdates(...args),
  stopBotControlPolling: () => botPollingRuntime.stopBotControlPolling(),
}
const telegramRemoteRuntime = createTelegramRemoteRuntime({ dispatchTurn: createTelegramRemoteDispatch({
  settings: () => store.settings, threads: () => store.threads, rooms: () => store.rooms, aborters,
  requireOperator: () => requireSecurityRole('operator', 'run Telegram remote assistant requests'),
  startThreadRun: (payload, admission) => startThreadRun(payload, undefined, admission), streamChat,
  steerRoom: (roomId, text) => { steerExistingRoom({ rooms: () => store.rooms, requireOperator: () => requireSecurityRole('operator', 'steer rooms'),
    createId: randomUUID, persistRooms, emitRoom, hasActiveRoom: (id) => roomAborters.has(id) }, roomId, text) },
}) })
botPollingRuntime = createBotPollingRuntime({
  botControlRuntime,
  telegramRemote: telegramRemoteRuntime,
  // Inline-approval callbacks: a Telegram approve/deny button (token) or a "/approve" reply
  // resolves the parked in-channel approval before it's routed as a normal bot command.
  resolveChannelApproval: (token, decision) => connectorRuntime.resolveChannelApproval(token, decision),
  resolveChannelApprovalByThread: (threadKey, decision) => connectorRuntime.resolveChannelApprovalByThread(threadKey, decision),
})

// ---------------------------------------------------------------- Automations
// Automation scheduler lease (VST-038): a synchronous cache the runtime reads at
// startScheduler; the on-disk copy is loaded at app-ready (below) and updated on each
// acquire/renew so a restart re-adopts its own live lease instead of double-firing.
let bootSchedulerLease: SchedulerLease | null = null
automationRuntime = createAutomationRuntime({
  threadJobHeartbeatMs: THREAD_JOB_HEARTBEAT_MS,
  claimJob: roomJobApi.claimJob,
  patchJob,
  heartbeatJob: roomJobApi.heartbeatJob,
  finishJob: roomJobApi.finishJob,
  emitAutomation,
  effectiveContextLimit,
  fullToolContext,
  applyEventToThread,
  timelineErrorSince,
  timelineError,
  isHighRiskTool,
  rememberConnectorEvents,
  // Scheduler lease persistence (VST-038): the loaded lease is a synchronous snapshot cached
  // at boot below; saves are fire-and-forget through the store's write chain.
  loadSchedulerLease: () => bootSchedulerLease,
  saveSchedulerLease: (lease) => { bootSchedulerLease = lease; void saveSchedulerLease(lease).catch(() => {}) },
})
setAutomationRuntime(automationRuntime)
registerAutomationIpc(automationRuntime)

return {
  findApprovalRule, rememberApprovalRule, aborters, pendingApprovals, pendingApprovalMeta,
  roomAborters, runningMissions, missionAborters,
  missionApprovalResolvers, abortAndWaitMissionsForArchive, patchJob, replaceJobResult,
  roomJobApi, missionApi, observerHub, projectSkills, fullToolContext, runReadOnlySubAgent,
  mcpToolContext, approvalResolver, persistJobApproval, resolvePersistedJobApproval,
  ticketWorkerRuntime, startTicketWork, botControlRuntime, botPollingApi,
  telegramRemoteRuntime, automationRuntime, purgeLocalMemory,
  emitRoom, emitTicket, emitAutomation, emitJob, emitMission, emitIncident,
  replaceMission, getMission, ensureRemoteControlToken, emitToRenderer,
  getSpineHost: () => spineHost,
  setSpineHost: (host) => { spineHost = host },
  setBootSchedulerLease: (lease) => { bootSchedulerLease = lease },
  JOB_LEASE_OWNER, THREAD_JOB_HEARTBEAT_MS, DEFAULT_ROOM_WORKER_BUDGET,
}
}
