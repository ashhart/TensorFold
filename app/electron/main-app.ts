import { assertClusterWorkspaceIdle, quiesceClusterWorkspace, loadClusterWorkspaceIdleState } from './main/host/cluster-runtime'
import { registerInputHistoryIpc } from './main/host/ipc/input-history-ipc'
import { registerMessageQuoteIpc } from './main/host/ipc/message-quote-ipc'
import { registerModelHelperRuntime, quiesceModelHelpers, resumeModelHelpers } from './main/host/model-helper-runtime'
import { registerModelQualificationRuntime, quiesceModelQualifications, resumeModelQualifications, purgeModelQualifications } from './main/host/model-qualification-runtime'
import { recoverWorkspaceBackupCheckpoints } from './main/host/workspace-backup/recovery'
import type { BackupHostState } from './main/host/workspace-backup/repository'
import { reviewedRunOutcome } from './agent/run-outcome-review'
import type { RunOutcomeReviewInput } from '../shared/run-recovery-api'
import { registerWorkspaceBackupRuntime } from './main/host/workspace-backup/runtime'
import { readProtectedJson, writeProtectedJson } from './store'
import { beginComposerDraftPurge, endComposerDraftPurge } from './store/composer-drafts'
import { normalizeAgentPresets } from '../shared/bot-policy'
import { registerReadableExportRuntime } from './main/host/readable-export-runtime'
import { registerDocumentLibraryRuntime, quiesceDocumentLibrary, resumeDocumentLibrary, purgeDocumentLibrary } from './main/host/document-library-runtime'
import { registerRequestLogView } from './main/host/request-log-ipc'
import { registerConversationSearchRuntime } from './main/host/conversation-search-runtime'
import { recoverInterruptedConnectorDeliveries } from './main/host/connector-outbound-delivery'
import { stopAllWhatsAppBridges } from './agent/whatsapp-bridge'
import { app, BrowserWindow, shell, session, clipboard, Notification, dialog, Tray, Menu, MenuItem } from 'electron'
import path from 'node:path'
import { promises as fs, statSync } from 'node:fs'
import os from 'node:os'
import { spawn } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { defaultSettings, ensureTensorFoldStudioHome, loadSettings, saveSettings, loadThreads, saveThreads, saveThreadQuestion, loadProjects, saveProjects, loadRooms, saveRooms, loadTickets, saveTickets, loadAutomations, saveAutomations, loadConnectorEvents, saveConnectorEvents, loadContactDirectory, loadCliSessions, loadMissions, saveMissions, loadJobs, saveJobs, loadSubAgents, saveSubAgents, loadSkills, saveSkills, loadCommands, saveCommands, loadSuggestions, loadMcpServers, saveMcpServers, loadBotControlSessions, saveBotControlSessions, loadProjectMemory, saveProjectMemory, loadProjectMemoryCandidates, saveProjectMemoryCandidates, loadTurnCheckpoints, saveTurnCheckpoints, loadPairingSessions, savePairingSessions, loadSkillTrust, saveSkillTrust, loadArtifacts, loadProviderStatus, saveProviderStatus, loadSchedulerLease, saveSchedulerLease, loadWebhooks, saveWebhooks, makeRemoteControlToken, purgeLegacyUserDataState, safeSegment, vontraPath, writeTensorFoldStudioJson, writeTensorFoldStudioProtectedJson, writeTensorFoldStudioStateJson } from './store'
import { runAgent, compactThread } from './agent/loop'
import { executeTool } from './agent/tools'
import { estimateTokens, kfmt, renderTranscript } from './agent/compaction'
import { runRoom } from './agent/rooms'
import { roomModeDefaults } from './agent/room-outcomes'
import { DEFAULT_ROOM_COLLABORATION_MODE, inferSeatLane } from './agent/room-collaboration'
import { resolveProviderModel, selectProviderAccount, surfaceModelOverride } from './agent/provider-accounts'
import { quickComplete, streamChat } from './agent/openai'
import { discoverLocalProvider } from './agent/local-providers'
import { collectTokenUsage } from './agent/token-usage'
import { buildContextPressureSnapshot } from './agent/context-pressure'
import { recordConnectorInteraction } from './agent/connector-spine'
import { stampSettingsSecretRotations } from './agent/secret-rotation'
import { cleanupMediaCache } from './agent/media-cache'
import {
  addMissionCheckpoint,
  appendMissionJournal,
  buildMissionInspectionSnapshot,
  buildMissionRuntimeSnapshot,
  cancelMission as cancelMissionState,
  completeMission,
  createMission,
  evaluateMissionHeartbeat,
  failMission,
  recordMissionHeartbeat,
  requestMissionApproval,
  resolveMissionApproval,
  startMission,
} from './agent/missions'
import { buildRoomSupervisorJobMetadata, cancelJob, claimJobLease, completeJob, deadLetterJob, detectStuckJobs, enqueueJob, failJob, heartbeatJobLease, markRemoteJobsUnverifiable, recordJobApproval, releaseJobLease, resolveJobApproval, resumeJob, restartPolicyAutoResumes, restartResumeApprovalMode, retryJob } from './agent/jobs'
import type { JobPatch, RoomSupervisorMetadataPatch } from './agent/jobs'
import { appendSubAgentEvent, completeSubAgent, createSubAgentFromLaunch, failSubAgent, finalSubAgentText, parentForRoomSeat, parentForThread, startSubAgent, summarizeSubAgentTimeline } from './agent/subagents'
import { normalizeTicketCapabilities, normalizeTicketEvidence, normalizeTicketExecution, normalizeStringList, roomFinalGateBlockers, roomLeftToWork, roomTicketConflictBlockers, summarizeRoomLeftToWork, ticketFileRefs, ticketNeedsReviewAfterBuilder } from './agent/tickets'
import { buildFrontendMissionEvidence, buildMissionRunPrompt, decideNextMissionStep, missionNeedsFrontendUiSmoke, missionRunCount, missionRunLimit, shouldStartFreshMissionThread } from './agent/mission-supervisor'
import { createMcpServer, McpHost, normalizeServerConfig } from './agent/mcp-client'
import { checkUpdateFeed, checkingUpdateStatus, emptyUpdateStatus } from './agent/update-checker'
import { createConnectorFetch } from './agent/secure-fetch'
import { sendWhatsAppCloudReply } from './main/host/whatsapp-reply'
import { confirmSensitiveAction } from './main/host/sensitive-action'
import { reconcileJobsAndMissionsAfterRestart, reconcileIncidentsAfterRestart } from './main/host/reconcile-after-restart'
import { createApplyTheme, createEnsureWindowVisible, createHandleBootFailure, migrateLegacyUserData, normalizeRemoteOrchestratorDestinations } from './main/host/boot-helpers'
import { bootAppState } from './main/host/boot-sequence'
import { createEmitHelpers } from './main/host/emit-helpers'
import { createRunAttention } from './main/host/run-attention'
import { createThreadRevertApply, createThreadForkFactory } from './main/host/thread-revert-fork'
import { buildRemoteControlConfig } from './main/host/remote-control-config'
import { buildWorkspaceRuntimeIpcConfig } from './main/host/workspace-runtime-config'
import { buildControllerStatus, captureControllerSnapshot, requestControllerAccess, runControllerAction } from './agent/controller'
import { auditPreview, assertProviderEndpoint, assertUpdateFeedUrl, buildSessionCsp, currentSecurityRoleFromEnv, securityRoleForLaunch, isSafeExternalUrl, isPrivateHost, mergeMcpServerSecrets, mergeSettingsSecrets, redactSettings } from './agent/security'
import { ensureTensorFoldStudioStylePrompt } from './agent/prompt-style'
import { createWebhookServer } from './agent/webhook-server'
import { createRemoteControlServer } from './agent/remote-control'
import { buildLocalPrBuilderResumePrompt, buildLocalPrLoopDraft, buildLocalPrLoopSummary, buildLocalPrReviewPrompt, extractLocalPrReviewOutcome, localPrApprovalEvidence, localPrRemotePublishGate, shouldAutoStartLocalPrReview, shouldResumeBuilderFromReview } from './agent/pr-loop'
import { approvalPolicyScope, type ApprovalPolicyScope } from './agent/approval-policy'
import type { ApprovalRuleContext } from './agent/approval-rules'
import type { ModelRouteDecision } from './agent/model-router'
import { approveProjectMemoryCandidate, createProjectMemoryCandidate, detectProjectMemoryWarnings, forgetProjectMemoryEntry, formatProjectMemoryEntryForPrompt, formatProjectMemoryWarnings, projectMemoryCandidateDiff, rejectProjectMemoryCandidate, rollbackProjectMemoryEntry, scopeProjectMemoryCandidates, scopeProjectMemoryEntries, type ProjectMemorySourceSnapshot } from './agent/project-memory'
import { ensureTimelineItemTrace } from './agent/trace'
import type { ControllerActionInput } from './agent/controller-actions'
import type { AgentCue, AgentEvent, ApiMessage, CueRunPayload, CueRunResult, Settings, StartRunPayload, Thread, TimelineItem, Project, Room, RoomEventItem, RoomStreamEvent, Ticket, TicketRemoteLifecycleCommand, TicketWorkOptions, Automation, AutomationRun, ConnectorEvent, Provider, ProviderDiscoveryKind, AppUpdateStatus, Mission, Job, JobPendingApproval, JobApprovalDecision, SubAgent, CreateMissionInput, CreatePrLoopInput, CreatePrLoopResult, MissionStatus, MissionCheckpoint, MissionJournalEvent, MissionPendingApproval, MissionBudgetSnapshot, Skill, Command, McpServerConfig, BotControlPollResult, BotControlSession, Seat, GitRepositoryState, ControllerSnapshot, ControllerStatus, ProjectMemoryCandidate, ProjectMemoryEntry, WebhookEndpoint, RemoteControlSnapshot, RemoteConnectionTestResult, RemoteDirectoryListResult, RemoteOrchestratorSnapshotResult, SecurityPurgeResult, SecurityRole, SshHost, Attachment } from './agent/types'
import type { RoomManualMemoryCommand } from './agent/types'
// Phase 6/7 (incident mode + run export) — kept as separate import lines so they
// merge additively alongside the parallel Codex lane's import edits.
import { loadIncidents, saveIncidents, vontraHomeDir } from './store'
import { createEventSpineHost, type EventSpineHost } from './agent/event-spine-host'

import { createPairingRegistry } from './agent/pairing-sessions'
import type { Incident, CreateIncidentInput, IncidentMitigation, IncidentEventKind } from './agent/types'
import { store } from './main/state'
import { handle } from './main/host/ipc'
import { persistArtifacts, persistAutomations, persistBotSessions, persistCommands, persistConnectorEvents, persistIncidents, persistJobs, persistMcpServers, persistMissions, persistProjectMemory, persistProjectMemoryCandidates, persistProjects, persistRooms, persistSkills, persistSubAgents, persistThreads, persistTickets, persistWebhooks, persistSettings, persistSettingsCritical, recordPersistenceFailure, preserveStateForUpdate } from './main/host/persistence'
import { auditActor, auditEvent, requireSecurityRole } from './main/host/audit'
import { applyPowerSettings, stopCaffeinate } from './main/host/power'
import { openExternalSafely } from './main/host/external'
import { checkForAppUpdate, configureUpdateInstallSafety, openUpdateDownload, registerUpdateInstallIpc, startUpdateChecks } from './main/host/updates'
import { assertUpdateQuiescent } from './main/host/update-quiescence'
import { archiveEntity, isActive } from './main/host/archive'
import { archiveProjectState, archiveRoomState, archiveThreadState, archiveTicketState, restoreProjectState, restoreRoomState, restoreThreadState, restoreTicketState, ticketArchiveClosure } from './main/host/archive-state'
import { SshManager } from './main/host/ssh'
import { upsertTrustedHostKey } from './agent/ssh-connection'
import { ensureCliPath } from './agent/cli-path'
import { localMemoryCounts, securityControlSnapshot } from './main/host/security-controls'
import { deliverOutboundWebhook, emitOutboundWebhooks, recordWebhookDelivery, webhookSnapshot as redactedWebhookSnapshot } from './main/host/webhooks'
import { registerWebhookIpc } from './main/host/webhook-ipc'
import { closeBrowserAutomationSessions, purgeBrowserAutomationSessions, runBrowserAutomation } from './main/host/browser-automation'
import { botChannelAllowed, ingestBotControl } from './main/host/bot-control'
import { createConnectorRuntime } from './main/host/connector-runtime'
import { registerExportIpc } from './main/host/export-ipc'
import { registerWorkspaceIpc } from './main/host/workspace-ipc'
import { WorkspaceMutationGuard } from './main/host/workspace-mutation-guard'
import { createCheckpointService } from './main/host/checkpoint-runtime'
import { appendRoomSteeringEvent, applyRoomManualMemoryCommand, assertRoomConfigUpdateAllowed, assertRoomSeatRoutesConfigured, assertTicketUserUpdateAllowed, pickRoomConfigPatch, pickRoomManualMemoryCommand, pickTicketCreateInput, pickTicketRemoteLifecycleCommand, pickTicketUserPatch, ticketRunEvidence } from './main/host/room-ticket-patch-policy'
import type { SchedulerLease } from './agent/automation-scheduler'
import { registerCommandsIpc } from './main/host/commands-ipc'
import { killAllTerminals, killProjectTerminals, liveTerminalCount, registerTerminalIpc, type TerminalRemoteApi } from './main/host/terminal-runtime'
import { createMobileBridgeRuntime } from './main/host/mobile-bridge-runtime'
import { createWatchCommandProjection } from './main/host/watch-command-projection'
import { createWatchSpeechRuntime } from './main/host/watch-speech-runtime'
import { getManagedKokoroService } from './main/host/ipc/provider-ipc'
import { closeAllCodexAppServerSessions } from './agent/codex-app-server'
import { createAutomationRuntime, registerAutomationIpc, type AutomationRuntime, type AutomationRunSource } from './main/host/automations'
import { createMissionRuntime, type MissionRuntime } from './main/host/mission-runtime'
import { createJobMissionCore } from './main/host/job-mission-core'
import { createProviderStatusRuntime } from './main/host/provider-status-runtime'
import { registerMiscIpc } from './main/host/misc-ipc'
import { registerThreadHandoffIpc } from './main/host/handoff-ipc'
import { registerPlanningGuardIpc } from './main/host/planning-guard-ipc'
import { createRemoteHostApi } from './main/host/remote-host-api'
import { enableOrchestrationJournal, quiesceOrchestrationJournal } from './agent/orchestration-journal'
import { wireOrchestrationEventsToWindow, type OrchestrationEvent } from './main/host/orchestration-events'
import { registerCoreIpc } from './main/host/core-ipc'
import { createDesktopModeRuntime } from './main/host/desktop-mode'
import { desktopTrayIcon } from './main/host/desktop-tray-icon'
import { buildCoreIpcConfig } from './main/host/core-ipc-config'
import { createLocalPrRuntime, type LocalPrRuntime } from './main/host/local-pr-runtime'
import { createTicketWorkerRuntime, type TicketWorkerInput, type TicketWorkerRuntime } from './main/host/ticket-worker-runtime'
import { createThreadRuntime, type ThreadRuntime, type ThreadRunAdmission } from './main/host/thread-runtime'
import { createLoopHost } from './main/host/loop-host'
import { createJobControlRuntime, buildJobControlConfig, type JobControlRuntime } from './main/host/job-control-runtime'
import { createBotPollingRuntime, type BotPollingRuntime } from './main/host/bot-polling-runtime'
import { createTelegramRemoteRuntime } from './main/host/telegram-remote-runtime'
import { createTelegramRemoteDispatch } from './main/host/telegram-remote-dispatch'
import { steerExistingRoom } from './main/host/room-steering-runtime'
import { renderProjectMemoryBucket } from './main/host/project-memory-renderer'
import { createRoomJobRuntime, type RoomJobRuntime } from './main/host/room-job-runtime'
import { createToolContextRuntime, type ToolContextRuntime } from './main/host/tool-context-runtime'
import { createProjectSkillsRuntime } from './main/host/project-skills-runtime'
import { createObserverHub } from './agent/observer-hooks'
import { hostPluginRuntime } from './agent/plugin-runtime'
import { normalizeArtifactRecord } from './agent/artifacts'
import { createAppWindowRuntime } from './main/host/app-window'
import { rendererWindowAvailable, sendToRenderer } from './main/host/renderer-events'
import { headlessBootstrapMessages, prepareHeadlessRemoteControl } from './main/host/headless-bootstrap'
import { effectiveContextLimit, parseJsonLoose, roomContextLimit } from './main/host/context-limit'
import { createSecurityPurgeRuntime, buildSecurityPurgeConfig } from './main/host/security-purge-runtime'
import { createApprovalRuntime, isHighRiskTool, type JobHandle } from './main/host/approval-runtime'
import { createDurableApprovalRuleStore, type ApprovalRuleDetails } from './main/host/approval-rule-store'
import { durablePairingMutation } from './main/host/durable-pairing'
import { registerIncidentIpc } from './main/host/incidents-ipc'
import { createEngineRuntime, engineService } from './main/host/engine-runtime'
import { createLearningQuitGuard } from './main/host/learning-quit'
import { shutdownComputerUse, computerHelperPath } from './main/host/computer-use-host'
import { installNativeTextEditing, ensureApplicationEditMenu } from './main/host/native-text-editing'
import { registerComposerDraftIpc, requestRendererDraftFlush, observeComposerDraftRenderer } from './main/host/ipc/composer-draft-ipc'
import { createAttachmentTextService } from './main/host/attachment-text'
import { registerEngineIpc } from './main/host/ipc/engine-ipc'
import { registerModelBenchmarkIpc } from './main/host/ipc/model-benchmark-ipc'
import { initializePhoneHost, phoneHost } from './main/host/phone-host'
import { registerPhoneIpc } from './main/host/ipc/phone-ipc'
import { initializeBotVmHost, getBotVmHost } from './main/host/bot-vm-host'
import { registerBotVmIpc } from './main/host/ipc/bot-vm-ipc'
import { assertBotLifecycleIdle } from './main/host/bot-run-boundary'
import { captureBotConfig } from '../shared/bot-policy'
import { isRestrictedBot } from '../shared/bot-tool-policy'
import { initializeUserQuestionHost, getUserQuestionHost } from './main/host/user-question-host'
import { createUserQuestionPersistence } from './main/host/user-question-persistence'
import { registerUserQuestionIpc } from './main/host/ipc/user-question-ipc'
import { isExternalProvider } from '../shared/provider-trust'
import { assertTicketRelations, describeTicketForRoom, mkTicket, summarizeTicketWorkerOutcome, ticketEvidenceFromArgs } from './main/host/ticket-helpers'
import { createRoomSupervisorHelpers, type RoomSupervisorHelpers } from './main/host/room-supervisor-helpers'
import { ensureRoomWorktree } from './main/host/room-worktree'
import { createWorkspaceRuntimeIpc, type WorkspaceRuntimeIpc } from './main/host/workspace-runtime-ipc'
import { sanitizeProjectCreateInput, sanitizeProjectUpdatePatch, validateProjectProviderDefaults } from './main/host/project-patch-policy'
import { inspectGitRepository, qq, resolveWorkspaceCwd, sh, shStrict } from './main/host/workspace'
import {
  auditModelRetry,
  auditModelRoute,
  auditScopedModelRoute,
  listProviderModels,
  modelRouteAccountLabel,
  modelRouteAutoFailoverEnabled,
  modelRouteFailoverText,
  modelRouteMemoryForDecision,
  modelRouteResetPolicy,
  modelRouter,
  modelRouterCooldownSnapshot,
  rememberModelRouteHistory,
  rememberProviderModels,
  resolveProjectProvider,
  routeHandoffPreview,
  runtimeProvider,
  runtimeProviderWithFreshModels,
  selectedProviderAccountId,
  ticketWorkOptionsWithProjectRoute,
} from './main/host/provider-runtime'
import { APP_NAME, HEADLESS_MODE } from './main/early-electron-paths'
import { createMainAppAgent, type MainAppAgent } from './main-app-agent'
import { createMainAppHost } from './main-app-host'
import { createMainAppServices } from './main-app-services'
import { registerMainAppLifecycle } from './main-app-lifecycle'
import type { MainAppRemoteHostApi } from './main-app-workspace'

// The local desktop GUI is operated by the trusted machine owner, so it runs as
// 'owner' (may save settings + change policies). The headless/remote server keeps
// the safer 'operator' default. Set before any IPC handler runs, otherwise the
// owner-gated `settings:save` throws and settings silently never persist.
process.env.VONTRA_SECURITY_ROLE = securityRoleForLaunch(process.env, {
  headless: HEADLESS_MODE,
})
let agentRuntimes: MainAppAgent

function findApprovalRule(scope: 'tool' | 'connector', key: string, context: ApprovalRuleContext = {}) {
  return agentRuntimes.findApprovalRule(scope, key, context)
}

function rememberApprovalRule(scope: 'tool' | 'connector', key: string, decision: 'allow' | 'deny', duration: 'always' = 'always', details: ApprovalRuleDetails = {}) {
  return agentRuntimes.rememberApprovalRule(scope, key, decision, duration, details)
}

function botControlRuntime() {
  return agentRuntimes.botControlRuntime()
}

function startThreadRun(payload: StartRunPayload, existingJob?: Job, admission?: ThreadRunAdmission): Promise<{ runId: string }> {
  return hostRuntimes.startThreadRun(payload, existingJob, admission)
}

async function purgeLocalMemory(): Promise<SecurityPurgeResult> {
  return agentRuntimes.purgeLocalMemory()
}

const connectorRuntime = createConnectorRuntime({
  findApprovalRule,
  rememberApprovalRule,
  remotePublish: (event) => remoteServer.publish({ kind: 'connector', data: event }),
  emitOutboundWebhook: (event) => emitOutboundWebhooks('connector', event),
  // The function is initialized later during main-process bootstrap; defer lookup until an
  // operator actually removes an account. Missing/destroyed window wiring fails closed.
  confirmSensitiveAction: (input) => confirmSensitiveAction(input),
  reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['connector:operation'] }),
})
const {
  connectorPolicyForEvent,
  rememberConnectorEvents,
  recordEmailDraft,
  recordEmailEvent,
  recordCalendarEvent,
  recordMessageEvent,
  registerConnectorIpc,
} = connectorRuntime

let automationRuntime: AutomationRuntime
// Lazy-accessor bundle: replaces the runAutomation + startScheduler forwarder shims.
const automationApi = {
  runAutomation: (...args: Parameters<AutomationRuntime['runAutomation']>) => automationRuntime.runAutomation(...args),
  startScheduler: () => automationRuntime.startScheduler(),
}

// Loopback webhook listener — disabled until a signed generic endpoint or fully configured
// Meta Cloud bot ingress is enabled.
const webhookServer = createWebhookServer({
  getEndpoints: () => store.webhooks,
  onConnectorEvent: (e) => rememberConnectorEvents([e]),
  runAutomationById: (id, source) => {
    const a = store.automations.find((x) => x.id === id)
    if (a) void automationApi.runAutomation(a, {
      trigger: 'webhook',
      connectorEventId: source?.eventId ?? null,
      connectorId: source?.connectorId ?? null,
      connectorAction: source?.action ?? null,
      threadKey: source?.threadKey ?? null,
    })
  },
  audit: (kind, data) => { void auditEvent(kind, data) },
  getWhatsAppSettings: () => store.settings.botControl.whatsapp,
  onWhatsAppBotInput: (input) => {
    const result = ingestBotControl(input, botControlRuntime())
    if (result.action === 'replay_ignored') return
    store.settings.botControl.whatsapp = { ...store.settings.botControl.whatsapp, lastEventAt: Date.now(), lastError: null }
    persistSettings('whatsappCloud.lastEventAt')
    void sendWhatsAppCloudReply(input.chatId, result.reply).catch(async (error) => {
      const message = String((error as any)?.message ?? error ?? 'WhatsApp Cloud reply failed.')
      store.settings.botControl.whatsapp = { ...store.settings.botControl.whatsapp, lastError: message.slice(0, 500) }
      persistSettings('whatsappCloud.lastError')
    })
  },
})


// The `*OnThisHost` REST-mutation layer (project/thread/room/ticket create/update/archive/
// restore + remote ticket execution + remote thread/room run entry points) lives in its own
// module (remote-host-api.ts). It is constructed lazily — see `remoteHostApi` below — because
// its collaborators (abort maps, loopHost, the thread/room run entry points, the remote server
// itself) are initialized later in the bootstrap. The remoteServer config object forwards
// requests to remoteHostApi.* at runtime, by which point it is assigned.
let remoteHostApi: MainAppRemoteHostApi

// Set once registerTerminalIpc() runs (later in startup). The RC server's terminal deps reference
// it lazily — remote terminal requests only arrive at runtime, by which point it's assigned.
let terminalRemoteApi: TerminalRemoteApi | null = null
let jobControlRuntime: JobControlRuntime
// Lazy-accessor bundle: replaces 6 hoisted forwarder shims. Each arrow captures
// `jobControlRuntime` by reference and reads it at call time (after the assignment below).
const jobControlApi = {
  createLocalPrLoop: (...args: Parameters<JobControlRuntime['createLocalPrLoop']>) => jobControlRuntime.createLocalPrLoop(...args),
  settleThreadRunJob: (...args: Parameters<JobControlRuntime['settleThreadRunJob']>) => jobControlRuntime.settleThreadRunJob(...args),
  setMissionStatusLocal: (...args: Parameters<JobControlRuntime['setMissionStatusLocal']>) => jobControlRuntime.setMissionStatusLocal(...args),
  recordMissionHeartbeatLocal: (...args: Parameters<JobControlRuntime['recordMissionHeartbeatLocal']>) => jobControlRuntime.recordMissionHeartbeatLocal(...args),
  resumeAutoJobsAfterRestart: () => jobControlRuntime.resumeAutoJobsAfterRestart(),
  resolveDurableApprovalAfterRestart: (...args: Parameters<JobControlRuntime['resolveDurableApprovalAfterRestart']>) => jobControlRuntime.resolveDurableApprovalAfterRestart(...args),
}

// Per-device pairing + sessions (VST-035): a phone/laptop/browser pairs once and gets its
// own revocable session token, so the shared owner token isn't handed around. Persisted to
// the protected pairing-sessions.json (tokens are secrets) on every mutation and restored
// at app-ready, so pairings survive host restarts.
const pairingRegistry = createPairingRegistry()
async function persistPairingSessions(): Promise<void> {
  pairingRegistry.pruneExpiredLinks()
  try {
    await savePairingSessions(pairingRegistry.snapshot())
  } catch (error) {
    recordPersistenceFailure('pairingSessions', error)
    throw error
  }
}

const remoteServer = createRemoteControlServer(buildRemoteControlConfig({
  pairingRegistry,
  persistPairingSessions,
  // Forward-declared / later-assigned collaborators — resolved lazily at request time.
  spineHost: () => agentRuntimes.getSpineHost(),
  remoteHostApi: () => remoteHostApi,
  jobControlRuntime: () => jobControlRuntime,
  terminalRemoteApi: () => terminalRemoteApi,
  // Mutable run maps — created once below this construction site; passed as accessors so the
  // config built here references the live collection identity by the time requests arrive.
  aborters: () => aborters,
  roomAborters: () => agentRuntimes.roomAborters,
  runningMissions: () => agentRuntimes.runningMissions,
  setMissionStatusLocal: jobControlApi.setMissionStatusLocal,
  recordMissionHeartbeatLocal: jobControlApi.recordMissionHeartbeatLocal,
}))
const mcpHost = new McpHost()

const mobileBridgeRuntime = createMobileBridgeRuntime({
  projectWatchSnapshot: createWatchCommandProjection({activeThreadIds: () => [...aborters.keys()]}),
  watchSpeech: createWatchSpeechRuntime(getManagedKokoroService, (id) => pairingRegistry.isWatchSpeechAllowed(id)),
  setWatchSpeech: (sessionId, enabled) => durablePairingMutation(pairingRegistry, () => pairingRegistry.setWatchSpeechAllowed(sessionId, enabled), () => savePairingSessions(pairingRegistry.snapshot()), { rollbackOnFailure: enabled }),
  profileRoot: () => vontraPath(),
  remoteServer,
  ownerToken: () => store.settings.remoteControl.authToken,
  reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['mobile:bridge'] }),
  authorizeSessionToken: (token) => pairingRegistry.authorizeSessionToken(token),
  enableLoopback: async () => {
    const current = store.settings
    const currentJson = JSON.stringify(current)
    const remoteControl = {
      ...current.remoteControl, enabled: true, bindHost: '127.0.0.1' as const, allowLan: false,
      authToken: current.remoteControl.authToken || makeRemoteControlToken(),
    }
    const next = stampSettingsSecretRotations({ ...current, remoteControl }, current)
    await saveSettings(next)
    if (store.settings !== current || JSON.stringify(store.settings) !== currentJson) {
      await saveSettings(store.settings)
      throw new Error('Settings changed while enabling the mobile connection. The current configuration was preserved; retry.')
    }
    store.settings = next
  },
  audit: (kind, data) => { void auditEvent(kind, data) },
})

async function loadConfiguredPlugins(settings: Settings): Promise<void> {
  hostPluginRuntime.clear()
  const configured = settings.capabilities?.packagedPlugins ?? []
  for (const plugin of configured) {
    // Plugins execute in the Electron main process. Loading therefore requires both
    // an explicit enable and the user's persisted trust decision.
    if (plugin.enabled !== true || plugin.trusted !== true || !plugin.manifestPath) continue
    const result = await hostPluginRuntime.loadPlugin(path.dirname(path.resolve(plugin.manifestPath)))
    if (!result.ok) console.error(`[plugin-runtime] Failed to load ${plugin.name || plugin.id}: ${result.error}`)
  }
}

// SSH remote-workspace manager: owns live sessions, bridges secret/trust prompts
// to the renderer, persists newly-trusted host keys, and supplies the agent loop
// with a remote WorkspaceBackend for connected hosts.
const sshManager = new SshManager({
  getHosts: () => store.settings.sshHosts ?? [],
  getTrustedKeys: () => store.settings.trustedSshHostKeys ?? [],
  interactivePrompts: () => !HEADLESS_MODE && rendererWindowAvailable(),
  saveTrustedKey: async key => { await hostRuntimes.coreIpc.saveTrustedKey(key) },
  sendEvent: (channel, payload) => { sendToRenderer(channel, payload) },
  onStateChange: (state) => {
    if (state.phase !== 'disconnected' && state.phase !== 'error') return
    const reason = state.lastError
      ? `Remote transport lost: ${state.lastError}`
      : 'Remote transport disconnected; process state cannot be verified.'
    const result = markRemoteJobsUnverifiable(store.jobs, state.hostId, reason)
    if (!result.changed) return
    store.jobs = result.jobs
    persistJobs()
    for (const job of result.affected) agentRuntimes.emitJob(job)
  },
})
store.updateStatus = emptyUpdateStatus(app.getVersion())

// Run bookkeeping
const aborters = new Map<string, AbortController>() // threadId -> controller
const workspaceMutationGuard = new WorkspaceMutationGuard()
const pendingApprovals = new Map<string, (d: 'allow' | 'allow_always' | 'deny') => void>() // callId -> resolver
const pendingApprovalMeta = new Map<string, { threadId: string; itemId: string; tool: string; policy: ApprovalPolicyScope }>()





agentRuntimes = createMainAppAgent({
  remoteServer,
  mcpHost,
  sshManager,
  connectorRuntime,
  workspaceMutationGuard,
  pairingRegistry,
  persistPairingSessions,
  aborters,
  pendingApprovals,
  pendingApprovalMeta,
  startThreadRun,
  getThreadHost: () => hostRuntimes,
  getCheckpoints: () => hostRuntimes.checkpoints,
  getProviderStatusRuntime: () => hostRuntimes.providerStatusRuntime,
  getLoopHost: () => hostRuntimes.loopHost,
  getQuestionPersistence: () => services.questionPersistence,
  setAutomationRuntime: (runtime) => { automationRuntime = runtime },
})

const hostRuntimes = createMainAppHost({
  agent: agentRuntimes,
  remoteServer,
  mcpHost,
  webhookServer,
  sshManager,
  connectorRuntime,
  workspaceMutationGuard,
  automationApi,
  jobControlApi,
  loadConfiguredPlugins,
  purgeLocalMemory,
  setJobControlRuntime: (runtime) => { jobControlRuntime = runtime },
  setRemoteHostApi: (runtime) => { remoteHostApi = runtime },
  isDraftQuitSettled: () => lifecycleControls.isDraftQuitSettled(),
})

const services = createMainAppServices({
  agent: agentRuntimes,
  host: hostRuntimes,
  remoteServer,
  mobileBridgeRuntime,
  workspaceMutationGuard,
  setTerminalRemoteApi: (runtime) => { terminalRemoteApi = runtime },
})

const lifecycleControls = registerMainAppLifecycle({
  agent: agentRuntimes,
  host: hostRuntimes,
  services,
  remoteServer,
  webhookServer,
  mcpHost,
  mobileBridgeRuntime,
  connectorRuntime,
  workspaceMutationGuard,
  pairingRegistry,
  persistPairingSessions,
  automationApi,
  jobControlApi,
  loadConfiguredPlugins,
})
