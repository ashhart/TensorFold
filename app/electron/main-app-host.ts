import { app, BrowserWindow, session, clipboard, dialog, Tray, Menu, MenuItem } from 'electron'
import path from 'node:path'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import { randomUUID } from 'node:crypto'
import { defaultSettings, saveThreads, loadTurnCheckpoints, saveTurnCheckpoints, saveProviderStatus } from './store'
import { store } from './main/state'
import { handle } from './main/host/ipc'
import { reviewedRunOutcome } from './agent/run-outcome-review'
import { surfaceModelOverride } from './agent/provider-accounts'
import type { RunOutcomeReviewInput } from '../shared/run-recovery-api'
import { registerComposerDraftIpc, requestRendererDraftFlush, observeComposerDraftRenderer } from './main/host/ipc/composer-draft-ipc'
import { registerConversationSearchRuntime } from './main/host/conversation-search-runtime'
import { registerInputHistoryIpc } from './main/host/ipc/input-history-ipc'
import { registerMessageQuoteIpc } from './main/host/ipc/message-quote-ipc'
import { registerReadableExportRuntime } from './main/host/readable-export-runtime'
import { registerDocumentLibraryRuntime } from './main/host/document-library-runtime'
import { registerRequestLogView } from './main/host/request-log-ipc'
import { createAttachmentTextService } from './main/host/attachment-text'
import { computerHelperPath } from './main/host/computer-use-host'
import { createAppWindowRuntime } from './main/host/app-window'
import { createArtifactPreviewStore, registerArtifactPreviewIpc, registerArtifactPreviewProtocol } from './main/host/artifact-preview-protocol'
import { openExternalSafely } from './main/host/external'
import { installNativeTextEditing, ensureApplicationEditMenu } from './main/host/native-text-editing'
import { createDesktopModeRuntime, type DesktopTarget } from './main/host/desktop-mode'
import { desktopTrayIcon } from './main/host/desktop-tray-icon'
import { createProviderStatusRuntime } from './main/host/provider-status-runtime'
import { createCheckpointService, type CheckpointService } from './main/host/checkpoint-runtime'
import { resolveWorkspaceCwd } from './main/host/workspace'
import { createThreadRuntime, type ThreadRuntime, type ThreadRunAdmission } from './main/host/thread-runtime'
import { registerThreadHandoffIpc } from './main/host/handoff-ipc'
import { registerPlanningGuardIpc } from './main/host/planning-guard-ipc'
import { createLoopHost, type StartLoopInput } from './main/host/loop-host'
import { createJobControlRuntime, buildJobControlConfig, type JobControlRuntime } from './main/host/job-control-runtime'
import { createApplyTheme, createEnsureWindowVisible, createHandleBootFailure, normalizeRemoteOrchestratorDestinations } from './main/host/boot-helpers'
import { registerCoreIpc } from './main/host/core-ipc'
import { buildCoreIpcConfig } from './main/host/core-ipc-config'
import { confirmSensitiveAction } from './main/host/sensitive-action'
import { applyPowerSettings } from './main/host/power'
import { startUpdateChecks, checkForAppUpdate, openUpdateDownload } from './main/host/updates'
import { sendToRenderer } from './main/host/renderer-events'
import { registerMainAppWorkspace, type MainAppRemoteHostApi } from './main-app-workspace'
import { engineService } from './main/host/engine-runtime'
import { killProjectTerminals } from './main/host/terminal-runtime'
import { persistThreads, persistMissions, persistJobs } from './main/host/persistence'
import { auditEvent, requireSecurityRole } from './main/host/audit'
import { effectiveContextLimit } from './main/host/context-limit'
import { renderProjectMemoryBucket } from './main/host/project-memory-renderer'
import { isHighRiskTool } from './main/host/approval-runtime'
import { HEADLESS_MODE, APP_NAME } from './main/early-electron-paths'
import type { MainAppAgent } from './main-app-agent'
import type { RemoteControlServer } from './agent/remote-control'
import type { McpHost } from './agent/mcp-client'
import type { WebhookServer } from './agent/webhook-server'
import type { SshManager } from './main/host/ssh'
import type { ConnectorRuntime } from './main/host/connector-runtime'
import type { WorkspaceMutationGuard } from './main/host/workspace-mutation-guard'
import type { AutomationRuntime } from './main/host/automations'
import type { WorkspaceRuntimeIpc } from './main/host/workspace-runtime-ipc'
import type { Settings, SecurityPurgeResult, TrustedSshHostKey, ArchiveKind, StartRunPayload, Job } from './agent/types'
import type { LoopRecord } from './agent/loop-types'
import type { PersistedProviderStatus } from './agent/provider-status'

interface MainAppHostDeps {
  agent: MainAppAgent
  remoteServer: RemoteControlServer
  mcpHost: McpHost
  webhookServer: WebhookServer
  sshManager: SshManager
  connectorRuntime: ConnectorRuntime
  workspaceMutationGuard: WorkspaceMutationGuard
  automationApi: { runAutomation: AutomationRuntime['runAutomation'] }
  jobControlApi: Pick<JobControlRuntime, 'createLocalPrLoop' | 'settleThreadRunJob'>
  loadConfiguredPlugins(settings: Settings): Promise<void>
  purgeLocalMemory(): Promise<SecurityPurgeResult>
  setJobControlRuntime(runtime: JobControlRuntime): void
  setRemoteHostApi(runtime: MainAppRemoteHostApi): void
  isDraftQuitSettled(): boolean
}

export interface MainAppProviderStatus {
  status(): PersistedProviderStatus
  setStatus(next: PersistedProviderStatus): void
  record(providerId: string, accountId: string | null, rawSnapshot: unknown): void
  quiesce(): Promise<void>
  clear(): Promise<void>
  resume(): void
}

export interface MainAppLoopHost {
  startLoop(input: StartLoopInput): Promise<LoopRecord>
  getLoops(): LoopRecord[]
  stopLoop(id: string): { stopped: boolean }
  stopLoopsForArchive(kind: ArchiveKind, id: string): Promise<string[]>
  init(): Promise<void>
  quiesceAndClear(): Promise<void>
  resumeAfterPurge(): void
}

export interface MainAppDesktopModeRuntime {
  applySettings(options?: { startup?: boolean }): void
  hide(): { hidden: boolean }
  show(target?: DesktopTarget): void
  dispose(): void
  canBackground(): boolean
}

export interface MainAppHost extends Pick<ThreadRuntime, 'startThreadRun' | 'cancelThreadRun' | 'guideThreadRun' | 'drainThreadCues' | 'waitForThreadCue' | 'markUndrainedCues' | 'addThreadNotice' | 'timelineErrorSince' | 'timelineError' | 'markRouteErrorRecovered' | 'injectThreadRouteHandoff' | 'roomRouteHandoff' | 'applyEventToThread' | 'clearCues'> {
  checkpoints: CheckpointService
  providerStatusRuntime: MainAppProviderStatus
  loopHost: MainAppLoopHost
  workspaceApi: Pick<WorkspaceRuntimeIpc, 'ensureProjectInstructionFiles' | 'upgradeGeneratedClaudeGuidance' | 'cancelRoomRun' | 'startRoomRun'>
  jobControlRuntime: JobControlRuntime
  coreIpc: { saveTrustedKey(key: TrustedSshHostKey): Promise<void> }
  attachmentTextService: { shutdown(): void }
  desktopModeRuntime: MainAppDesktopModeRuntime
  appWindowApi: { installSessionHardening(): void; createWindow(): void }
  applyTheme(): void
  handleBootFailure(error: unknown): void
}

export function createMainAppHost(deps: MainAppHostDeps): MainAppHost {
const {
  agent, remoteServer, mcpHost, webhookServer, sshManager, connectorRuntime,
  workspaceMutationGuard, automationApi, jobControlApi, loadConfiguredPlugins,
  purgeLocalMemory, setJobControlRuntime, setRemoteHostApi, isDraftQuitSettled,
} = deps
const {
  aborters, pendingApprovals, pendingApprovalMeta, roomAborters, missionAborters, missionApprovalResolvers,
  abortAndWaitMissionsForArchive, patchJob, replaceJobResult, roomJobApi, missionApi,
  observerHub, projectSkills, fullToolContext, mcpToolContext, approvalResolver,
  resolvePersistedJobApproval, ticketWorkerRuntime, botPollingApi,
  emitRoom, emitTicket, emitJob, emitMission, replaceMission, getMission,
  ensureRemoteControlToken, emitToRenderer, rememberApprovalRule,
  JOB_LEASE_OWNER, THREAD_JOB_HEARTBEAT_MS,
} = agent
const { registerConnectorIpc, rememberConnectorEvents } = connectorRuntime
registerComposerDraftIpc()
handle('runRecovery:review', async (_event, input: RunOutcomeReviewInput) => {
  requireSecurityRole('operator', 'review an uncertain run outcome')
  const lease = workspaceMutationGuard.reserveStart({ threadId: input?.threadId })
  try {
    const thread = store.threads.find(thread => thread.id === input?.threadId && !thread.orchestratorHostId)
    if (!thread) throw new Error('Choose a local conversation.')
    const next = reviewedRunOutcome(thread, input, aborters.has(thread.id))
    requireSecurityRole('operator', 'review an uncertain run outcome')
    await saveThreads(store.threads.map(item => item === thread ? next : item))
    requireSecurityRole('operator', 'review an uncertain run outcome')
    if (!store.threads.includes(thread) || thread.runRecovery?.runId !== input.runId || aborters.has(thread.id)) throw new Error('The run changed; review its current outcome.')
    thread.runRecoveryReviewedId = input.runId
    sendToRenderer('agent:event', { runId: input.runId, threadId: thread.id, type: 'thread_update', patch: { runRecoveryReviewedId: input.runId } })
    return { recovery: thread.runRecovery!, reviewedRunId: input.runId }
  } finally { lease.release() }
})
registerConversationSearchRuntime()
registerInputHistoryIpc({ reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['input:history'] }) })
registerMessageQuoteIpc({ reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['input:quotes'] }) })
registerReadableExportRuntime({ reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['export:readable'] }) })
registerDocumentLibraryRuntime({ reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['documents:library'] }) })
// An absent service answers undefined so the channel keeps the parent environment; a service's
// own null is its launch's definitive 'no request log'.
registerRequestLogView({ defaultPath: () => engineService()?.requestLogPath() })
const attachmentTextService = createAttachmentTextService({ helperPath: computerHelperPath })
handle('attachments:textCapability', () => { requireSecurityRole('operator', 'check local text extraction'); return attachmentTextService.getCapability() })
handle('attachments:extractText', (_event, input) => { requireSecurityRole('operator', 'read text from a selected file'); return attachmentTextService.extract(input) })
const artifactPreviewStore = createArtifactPreviewStore()
registerArtifactPreviewIpc({ handle, requireSecurityRole, previewStore: artifactPreviewStore })
const appWindowRuntime = createAppWindowRuntime({
  BrowserWindow,
  baseDir: __dirname,
  packaged: app.isPackaged,
  openExternalSafely,
  session,
  installPreviewProtocol: (targetSession) => registerArtifactPreviewProtocol(targetSession, artifactPreviewStore),
  onWindowClosed: () => { artifactPreviewStore.clear(); sshManager.cancelPendingPrompts() },
  onWindowCreated: (win) => { observeComposerDraftRenderer(win.webContents); desktopModeRuntime.attachWindow(win) },
  shouldShowWindow: () => desktopModeRuntime.shouldShowWindow(),
  installTextEditing: (win) => { ensureApplicationEditMenu(Menu, (options) => new MenuItem(options), store.settings?.uiPreferences?.locale); installNativeTextEditing(win, Menu, () => store.settings?.uiPreferences?.locale) },
  shouldGuardWindowClose: () => !isDraftQuitSettled(),
  beforeWindowClose: (win) => requestRendererDraftFlush(win.webContents),
  onWindowCloseFailure: () => dialog.showErrorBox('Your draft needs attention', 'TensorFold could not confirm that unfinished messages were saved; keep the window open and retry saving the draft.'),
  // A blank window is otherwise silent: report the renderer failure to the terminal and a dialog.
  onRendererFailure: (detail) => {
    console.error(`[tensorfold] ${detail}`)
    dialog.showErrorBox('TensorFold could not start its interface', `${detail}\n\nThe interface did not load. Reinstalling the app or starting it with a fresh profile may help.`)
  },
})
// Lazy-accessor bundle: replaces the installSessionHardening + createWindow forwarder shims.
const appWindowApi = {
  installSessionHardening: () => appWindowRuntime.installSessionHardening(),
  createWindow: () => appWindowRuntime.createWindow(),
}

const desktopModeRuntime = createDesktopModeRuntime({
  headless: HEADLESS_MODE,
  getSettings: () => store.settings,
  getWindow: () => store.win,
  createWindow: () => appWindowRuntime.createWindow(),
  createTray: () => new Tray(desktopTrayIcon()),
  buildMenu: (items) => Menu.buildFromTemplate(items),
  showDock: () => { void app.dock?.show().catch(() => {}) },
  hideDock: () => app.dock?.hide(),
  changeMode: (mode) => coreIpc.setDesktopMode(mode),
  engineStatus: async () => engineService()?.status() ?? null,
  startModel: async (repo) => {
    requireSecurityRole('operator', 'start a local model')
    const reservation = workspaceMutationGuard.reserveStart({ workspaceKeys: ['engine:local'] })
    try {
      const engine = engineService()
      if (!engine) throw new Error('The built-in engine is unavailable.')
      await auditEvent('engine.load', { repo })
      return await engine.load(repo)
    } finally { reservation.release() }
  },
  stopModel: async () => {
    requireSecurityRole('operator', 'stop the local model')
    const reservation = workspaceMutationGuard.reserveStart({ workspaceKeys: ['engine:local'] })
    try { return await engineService()?.unload() } finally { reservation.release() }
  },
  activeLocalRuns: () => store.threads.filter((thread) => {
    // An unpinned thread runs on its surface route or the active provider, as in the benchmark and compare guards.
    const providerId = thread.providerId ?? surfaceModelOverride(store.settings, thread.kind === 'chat' ? 'chat' : 'code')?.providerId ?? store.settings.activeProviderId
    return providerId === 'tensorfold' && !thread.orchestratorHostId && thread.workspace?.kind !== 'ssh' && (thread.status === 'running' || aborters.has(thread.id))
  }).length,
  learningBusy: () => engineService()?.isLearningBusy() ?? false,
  navigate: (target) => { sendToRenderer('desktop:navigate', { target }) },
  quit: () => app.quit(),
  reportError: (message) => dialog.showErrorBox('TensorFold', message),
})
app.on('second-instance', () => { if (app.isReady() && store.settings) desktopModeRuntime.show() })

// Ordered event spine (VST-034). Created at boot; null only during the pre-ready window.
// (spineHost is forward-declared above the emit helpers factory; assigned during app-ready.)

let threadRuntime: ThreadRuntime
// Semi-shim: emits an observer event before delegating — keep as a named function.
function startThreadRun(payload: StartRunPayload, existingJob?: Job, admission?: ThreadRunAdmission): Promise<{ runId: string }> {
  observerHub.emit('session.start', { threadId: payload.threadId, payload: { hasAttachments: !!payload.attachments?.length } })
  return threadRuntime.startThreadRun(payload, existingJob, admission)
}
// Hoisted forwarder shims: function declarations are hoisted so runtimes
// constructed above can reference them before threadRuntime is assigned.
function cancelThreadRun(...args: Parameters<ThreadRuntime['cancelThreadRun']>) { return threadRuntime.cancelThreadRun(...args) }
function guideThreadRun(...args: Parameters<ThreadRuntime['guideThreadRun']>) { return threadRuntime.guideThreadRun(...args) }
function drainThreadCues(...args: Parameters<ThreadRuntime['drainThreadCues']>) { return threadRuntime.drainThreadCues(...args) }
function waitForThreadCue(...args: Parameters<ThreadRuntime['waitForThreadCue']>) { return threadRuntime.waitForThreadCue(...args) }
function markUndrainedCues(...args: Parameters<ThreadRuntime['markUndrainedCues']>) { return threadRuntime.markUndrainedCues(...args) }
function addThreadNotice(...args: Parameters<ThreadRuntime['addThreadNotice']>) { return threadRuntime.addThreadNotice(...args) }
function timelineErrorSince(...args: Parameters<ThreadRuntime['timelineErrorSince']>) { return threadRuntime.timelineErrorSince(...args) }
function timelineError(...args: Parameters<ThreadRuntime['timelineError']>) { return threadRuntime.timelineError(...args) }
function markRouteErrorRecovered(...args: Parameters<ThreadRuntime['markRouteErrorRecovered']>) { return threadRuntime.markRouteErrorRecovered(...args) }
function injectThreadRouteHandoff(...args: Parameters<ThreadRuntime['injectThreadRouteHandoff']>) { return threadRuntime.injectThreadRouteHandoff(...args) }
function roomRouteHandoff(...args: Parameters<ThreadRuntime['roomRouteHandoff']>) { return threadRuntime.roomRouteHandoff(...args) }
function applyEventToThread(...args: Parameters<ThreadRuntime['applyEventToThread']>) { return threadRuntime.applyEventToThread(...args) }
function clearThreadCues() { return threadRuntime.clearCues() }
// Per-turn workspace checkpoints (undo-a-turn / turn diff). Picks the SSH backend
// for remote workspaces, else the local host git runner. Ledgers persist to the
// protected turn-checkpoints.json (VST-036): incognito threads are never written,
// deleted threads are pruned at save/load time via the persistable filter, and the
// uuid id source keeps restored snapshot ids collision-free across restarts.
// Provider rate-limit status (VST-037): real codex account windows persisted per
// provider/account so the model picker + readiness doctor show live pace/ETA. In-memory
// map restored at boot; each recorded snapshot merges and fire-and-forget persists.
const providerStatusRuntime = createProviderStatusRuntime({
  saveProviderStatus,
  sendToRenderer,
})
function recordProviderRateLimits(providerId: string, accountId: string | null, rawSnapshot: unknown): void {
  return providerStatusRuntime.record(providerId, accountId, rawSnapshot)
}

const checkpoints = createCheckpointService({
  resolveBackend: (ws) => sshManager.backendForWorkspace(ws),
  resolveCwd: (cwd) => resolveWorkspaceCwd(cwd),
  conversationDeps: { clock: { now: () => Date.now() }, newId: () => randomUUID() },
  persistence: { load: loadTurnCheckpoints, save: saveTurnCheckpoints },
  isPersistableThread: (threadId) => {
    const thread = store.threads.find((candidate) => candidate.id === threadId)
    return !!thread && !thread.incognito
  },
  // Fork worktrees live under the app state dir, NOT inside the user's repo — a fork
  // must not pollute the source project's git status or tree views.
  forkWorktreePath: ({ threadId, turn, branch }) =>
    path.join(os.homedir(), '.vontra', 'worktrees', `${threadId.slice(0, 8)}-turn${turn}-${branch.replace(/[^a-zA-Z0-9_-]/g, '')}`),
})
threadRuntime = createThreadRuntime({
  refreshProjectSkills: (project) => projectSkills.refreshProjectSkills(project),
  observe: (kind, payload) => observerHub.emit(kind, { payload }),
  aborters,
  workspaceMutationGuard,
  pendingApprovalMeta,
  jobLeaseOwner: JOB_LEASE_OWNER,
  threadJobHeartbeatMs: THREAD_JOB_HEARTBEAT_MS,
  sshManager,
  emitToRenderer,
  persistThreads,
  fullToolContext,
  approvalResolver,
  isHighRiskTool,
  claimJob: roomJobApi.claimJob,
  patchJob,
  replaceJobResult,
  heartbeatJob: roomJobApi.heartbeatJob,
  settleThreadRunJob: jobControlApi.settleThreadRunJob,
  renderProjectMemoryBucket,
  effectiveContextLimit,
  captureCheckpoint: (threadId, turn, target) => checkpoints.capture(threadId, turn, target),
  recordTurnCheckpoint: (threadId, turn, conversation, fileSha) => checkpoints.recordTurn(threadId, turn, conversation as any, fileSha),
  recordProviderRateLimits: ({ providerId, accountId, snapshot }) => recordProviderRateLimits(providerId, accountId, snapshot),
})

// Cross-engine handoff (VST-036): flatten the source conversation into a seed message and
// continue it on a DIFFERENT engine in a fresh thread. The transcript never round-trips
// through the renderer — the host rebuilds it from the live thread (same rule as session
// import), and the new thread carries NO resume cursors: a different engine cannot resume
// the source harness session, the seed transcript is its context.
registerThreadHandoffIpc({
  spine: () => agent.getSpineHost(),
  sendToRenderer,
  remoteServer,
  startThreadRun,
  persistThreads,
})
registerPlanningGuardIpc()

const loopHost = createLoopHost({ startThreadRun: (p) => startThreadRun(p), workspaceMutationGuard })
void loopHost.init()

let workspaceRuntimeIpc: WorkspaceRuntimeIpc
// Lazy-accessor bundle: replaces the ensureProjectInstructionFiles /
// upgradeGeneratedClaudeGuidance / cancelRoomRun / startRoomRun forwarder shims.
// Declared before its first use in createJobControlRuntime; the closures read
// workspaceRuntimeIpc lazily at call time (after it is assigned below).
const workspaceApi = {
  ensureProjectInstructionFiles: (...args: Parameters<WorkspaceRuntimeIpc['ensureProjectInstructionFiles']>) => workspaceRuntimeIpc.ensureProjectInstructionFiles(...args),
  upgradeGeneratedClaudeGuidance: (...args: Parameters<WorkspaceRuntimeIpc['upgradeGeneratedClaudeGuidance']>) => workspaceRuntimeIpc.upgradeGeneratedClaudeGuidance(...args),
  cancelRoomRun: (...args: Parameters<WorkspaceRuntimeIpc['cancelRoomRun']>) => workspaceRuntimeIpc.cancelRoomRun(...args),
  startRoomRun: (...args: Parameters<WorkspaceRuntimeIpc['startRoomRun']>) => workspaceRuntimeIpc.startRoomRun(...args),
}

const jobControlRuntime = createJobControlRuntime(buildJobControlConfig({
  observerHub,
  spineHost: () => agent.getSpineHost(),
  handle,
  persistThreads,
  persistMissions,
  persistJobs,
  emitMission,
  emitJob,
  rememberJob: roomJobApi.rememberJob,
  patchJob,
  finishJob: roomJobApi.finishJob,
  replaceMission,
  getMission,
  runMission: missionApi.runMission,
  runAutomation: automationApi.runAutomation,
  startRoomRun: workspaceApi.startRoomRun,
  activeJob: roomJobApi.activeJob,
  missionAborters,
  missionApprovalResolvers,
  replaceJobResult,
  startThreadRun,
  effectiveContextLimit,
  pendingApprovals,
  pendingApprovalMeta,
  rememberApprovalRule,
  resolvePersistedJobApproval,
  emitToRenderer,
  fullToolContext,
  mcpToolContext,
  isHighRiskTool,
  aborters,
  workspaceMutationGuard,
  sshManager,
  checkForAppUpdate,
  openUpdateDownload,
}))
setJobControlRuntime(jobControlRuntime)

// Live-session wake sweeper: parked rooms (nextWakeAt set by parkRoomIfWorkRemains)
// are woken on a 30s cadence; unref'd so it never keeps the process alive.
jobControlRuntime.startRoomWakeSweeper()



// Boot lifecycle helpers (extracted into boot-helpers.ts). applyTheme is passed into
// registerCoreIpc below and handleBootFailure is the whenReady catch handler, so both must
// be constructed before those calls; installSessionHardening/createWindow are wired above.
const applyTheme = createApplyTheme(() => store.settings)
const ensureWindowVisible = createEnsureWindowVisible({ installSessionHardening: appWindowApi.installSessionHardening, createWindow: appWindowApi.createWindow })
const handleBootFailure = createHandleBootFailure({
  ensureWindowVisible,
  getSettingsRef: () => store,
  setSettings: (settings) => { store.settings = settings },
  defaultSettings,
})

const coreIpc = registerCoreIpc(buildCoreIpcConfig({
  clipboard,
  remoteServer,
  sshManager,
  mcpHost,
  aborters,
  roomAborters,
  abortAndWaitMissionsForArchive,
  loopHost,
  killProjectTerminals,
  workspaceMutationGuard,
  purgeLocalMemory,
  confirmSensitiveAction,
  normalizeRemoteOrchestratorDestinations,
  ensureRemoteControlToken,
  applyTheme,
  applyPowerSettings,
  applyDesktopMode: () => { desktopModeRuntime.applySettings(); ensureApplicationEditMenu(Menu, (options) => new MenuItem(options), store.settings?.uiPreferences?.locale) },
  hideDesktopWindow: () => desktopModeRuntime.hide(),
  startUpdateChecks,
  startBotControlPolling: botPollingApi.startBotControlPolling,
  webhookServer,
  reloadPlugins: loadConfiguredPlugins,
  pollTelegramUpdates: botPollingApi.pollTelegramUpdates,
  registerConnectorIpc,
  getMission,
  createLocalPrLoop: jobControlApi.createLocalPrLoop,
  emitToRenderer,
  rememberConnectorEvents,
  appName: APP_NAME,
  spineHost: () => agent.getSpineHost(),
}))

registerMainAppWorkspace({
  agent,
  remoteServer,
  webhookServer,
  sshManager,
  connectorRuntime,
  workspaceMutationGuard,
  checkpoints,
  loopHost,
  workspaceApi,
  ticketWorkerRuntime,
  startThreadRun,
  guideThreadRun,
  roomRouteHandoff,
  cancelThreadRun,
  setWorkspaceRuntimeIpc: (runtime) => { workspaceRuntimeIpc = runtime },
  setRemoteHostApi,
})
return {
  startThreadRun, cancelThreadRun, guideThreadRun, drainThreadCues, waitForThreadCue,
  markUndrainedCues, addThreadNotice, timelineErrorSince, timelineError,
  markRouteErrorRecovered, injectThreadRouteHandoff, roomRouteHandoff, applyEventToThread,
  clearCues: clearThreadCues, checkpoints, providerStatusRuntime, loopHost, workspaceApi,
  jobControlRuntime, coreIpc, attachmentTextService, desktopModeRuntime, appWindowApi,
  applyTheme, handleBootFailure,
}
}
