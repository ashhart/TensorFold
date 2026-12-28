import { app, BrowserWindow, dialog } from 'electron'
import path from 'node:path'
import { promises as fs } from 'node:fs'
import { store } from './main/state'
import { bootAppState } from './main/host/boot-sequence'
import { confirmSensitiveAction } from './main/host/sensitive-action'
import { mcpLaunchConfirmation } from './main/host/ipc/mcp-ipc'
import { ensureCliPath } from './agent/cli-path'
import { migrateLegacyUserData } from './main/host/boot-helpers'
import { ensureTensorFoldStudioHome, loadSettings, saveSettings, loadThreads, loadProjects, loadRooms, loadTickets, loadAutomations, loadConnectorEvents, loadContactDirectory, loadCliSessions, loadMissions, loadJobs, loadSubAgents, loadSkills, loadCommands, loadSuggestions, loadBotControlSessions, loadProjectMemory, loadProjectMemoryCandidates, loadWebhooks, loadIncidents, loadMcpServers, loadArtifacts, loadPairingSessions, loadProviderStatus, loadSchedulerLease, writeTensorFoldStudioStateJson, purgeLegacyUserDataState, vontraPath, vontraHomeDir, makeRemoteControlToken, readProtectedJson, writeProtectedJson } from './store'
import { recoverWorkspaceBackupCheckpoints } from './main/host/workspace-backup/recovery'
import { loadClusterWorkspaceIdleState, quiesceClusterWorkspace } from './main/host/cluster-runtime'
import { enableOrchestrationJournal } from './agent/orchestration-journal'
import { wireOrchestrationEventsToWindow } from './main/host/orchestration-events'
import { sendToRenderer } from './main/host/renderer-events'
import { createEventSpineHost } from './agent/event-spine-host'
import { recoverInterruptedConnectorDeliveries } from './main/host/connector-outbound-delivery'
import { normalizeServerConfig } from './agent/mcp-client'
import { normalizeArtifactRecord } from './agent/artifacts'
import { durablePairingMutation } from './main/host/durable-pairing'
import { headlessBootstrapMessages, prepareHeadlessRemoteControl } from './main/host/headless-bootstrap'
import { cleanupMediaCache } from './agent/media-cache'
import { reconcileJobsAndMissionsAfterRestart, reconcileIncidentsAfterRestart } from './main/host/reconcile-after-restart'
import { persistJobs, persistMissions, persistIncidents, recordPersistenceFailure } from './main/host/persistence'
import { applyPowerSettings, stopCaffeinate } from './main/host/power'
import { startUpdateChecks } from './main/host/updates'
import { auditEvent } from './main/host/audit'
import { createLearningQuitGuard } from './main/host/learning-quit'
import { engineService } from './main/host/engine-runtime'
import { resumeDocumentLibrary, quiesceDocumentLibrary } from './main/host/document-library-runtime'
import { resumeModelQualifications, quiesceModelQualifications } from './main/host/model-qualification-runtime'
import { resumeModelHelpers, quiesceModelHelpers } from './main/host/model-helper-runtime'
import { stopAllWhatsAppBridges } from './agent/whatsapp-bridge'
import { closeBrowserAutomationSessions } from './main/host/browser-automation'
import { shutdownComputerUse } from './main/host/computer-use-host'
import { killAllTerminals } from './main/host/terminal-runtime'
import { closeAllCodexAppServerSessions } from './agent/codex-app-server'
import { requestRendererDraftFlush } from './main/host/ipc/composer-draft-ipc'
import { HEADLESS_MODE } from './main/early-electron-paths'
import type { MainAppAgent } from './main-app-agent'
import type { MainAppHost } from './main-app-host'
import type { MainAppServices, MainAppMobileBridge } from './main-app-services'
import type { RemoteControlServer } from './agent/remote-control'
import type { WebhookServer } from './agent/webhook-server'
import type { McpHost } from './agent/mcp-client'
import type { ConnectorRuntime } from './main/host/connector-runtime'
import type { WorkspaceMutationGuard } from './main/host/workspace-mutation-guard'
import type { PairingRegistry } from './agent/pairing-sessions'
import type { AutomationRuntime } from './main/host/automations'
import type { JobControlRuntime } from './main/host/job-control-runtime'
import type { Settings } from './agent/types'

interface MainAppLifecycleDeps {
  agent: MainAppAgent
  host: MainAppHost
  services: MainAppServices
  remoteServer: RemoteControlServer
  webhookServer: WebhookServer
  mcpHost: McpHost
  mobileBridgeRuntime: MainAppMobileBridge
  connectorRuntime: ConnectorRuntime
  workspaceMutationGuard: WorkspaceMutationGuard
  pairingRegistry: PairingRegistry
  persistPairingSessions(): Promise<void>
  automationApi: Pick<AutomationRuntime, 'startScheduler'>
  jobControlApi: Pick<JobControlRuntime, 'resumeAutoJobsAfterRestart'>
  loadConfiguredPlugins(settings: Settings): Promise<void>
}

export interface MainAppLifecycle {
  isDraftQuitSettled(): boolean
}

export function registerMainAppLifecycle(deps: MainAppLifecycleDeps): MainAppLifecycle {
const {
  agent, host, services, remoteServer, webhookServer, mcpHost, mobileBridgeRuntime,
  connectorRuntime, workspaceMutationGuard, pairingRegistry, persistPairingSessions,
  automationApi, jobControlApi, loadConfiguredPlugins,
} = deps
const {
  roomJobApi, botPollingApi, telegramRemoteRuntime, aborters, roomAborters,
  missionAborters, automationRuntime,
} = agent
const {
  checkpoints, providerStatusRuntime, workspaceApi, appWindowApi, desktopModeRuntime,
  applyTheme, handleBootFailure, attachmentTextService,
} = host
const { persistWorkspaceSnapshot, userQuestions, phones, botVms, questionPersistence } = services
app.whenReady().then(() => bootAppState({
  app,
  BrowserWindow,
  fs,
  path,
  HEADLESS_MODE,
  ensureCliPath,
  migrateLegacyUserData,
  ensureTensorFoldStudioHome,
  recoverWorkspaceBackup: async () => { await recoverWorkspaceBackupCheckpoints({ profileRoot: vontraHomeDir, readProtectedJson, writeProtectedJson, persist: persistWorkspaceSnapshot }); await loadClusterWorkspaceIdleState() },
  enableOrchestrationJournal,
  wireOrchestrationEventsToWindow,
  sendToRenderer,
  createEventSpineHost,
  vontraHomeDir,
  store,
  loadSettings,
  loadConfiguredPlugins,
  saveSettings,
  loadThreads,
  loadProjects,
  loadRooms,
  loadTickets,
  loadAutomations,
  loadConnectorEvents,
  recoverConnectorDeliveries: recoverInterruptedConnectorDeliveries,
  loadContactDirectory,
  loadCliSessions,
  loadMissions,
  loadJobs,
  loadSubAgents,
  loadSkills,
  loadCommands,
  loadSuggestions,
  loadBotControlSessions,
  loadProjectMemory,
  loadProjectMemoryCandidates,
  loadWebhooks,
  loadIncidents,
  loadMcpServers,
  loadArtifacts,
  loadPairingSessions,
  loadProviderStatus,
  loadSchedulerLease,
  recordPersistenceFailure,
  auditEvent,
  writeTensorFoldStudioStateJson,
  purgeLegacyUserDataState,
  vontraPath,
  normalizeServerConfig,
  normalizeArtifactRecord,
  pairingRegistry,
  persistPairingSessions,
  durablePairingMutation,
  checkpoints,
  providerStatusRuntime,
  mcpHost,
  confirmMcpAutoStart: (config) => confirmSensitiveAction(mcpLaunchConfirmation(config)),
  remoteServer,
  webhookServer,
  prepareHeadlessRemoteControl,
  makeRemoteControlToken,
  headlessBootstrapMessages,
  cleanupMediaCache,
  reconcileJobsAndMissionsAfterRestart,
  reconcileIncidentsAfterRestart,
  persistJobs,
  persistMissions,
  persistIncidents,
  upgradeGeneratedClaudeGuidance: workspaceApi.upgradeGeneratedClaudeGuidance,
  reconcileStuckJobs: roomJobApi.reconcileStuckJobs,
  installSessionHardening: appWindowApi.installSessionHardening,
  createWindow: appWindowApi.createWindow,
  initializeDesktopMode: () => desktopModeRuntime.applySettings({ startup: true }),
  showDesktopWindow: () => desktopModeRuntime.show(),
  applyTheme,
  applyPowerSettings,
  startScheduler: automationApi.startScheduler,
  startUpdateChecks,
  startBotControlPolling: botPollingApi.startBotControlPolling,
  resumeAutoJobsAfterRestart: jobControlApi.resumeAutoJobsAfterRestart,
  getSpineHost: agent.getSpineHost,
  setSpineHost: agent.setSpineHost,
  setBootSchedulerLease: agent.setBootSchedulerLease,
})).then(async () => { await userQuestions?.recoverInterrupted(store.threads); await mobileBridgeRuntime.initialize(); if (!quitAdmissionPause) void connectorRuntime.resumeWhatsAppAccounts().catch((error) => { void auditEvent('whatsapp.resume_failed', { message: String(error instanceof Error ? error.message : 'Saved accounts could not resume').slice(0, 220) }) }) }).catch(handleBootFailure)

// Last-resort safety net: a rejected promise or thrown error anywhere in the main
// process should be logged (and surfaced), not silently swallowed into a windowless
// app. These never re-throw, so they can't themselves crash the process.
process.on('unhandledRejection', (reason) => {
  console.error('[main] unhandledRejection', reason)
})
process.on('uncaughtException', (err) => {
  console.error('[main] uncaughtException', err)
})

let quitAdmissionPause: { release(): void } | null = null
function resumeAfterFailedQuit() {
  draftQuitSettled = false
  if (store.win && !store.win.isDestroyed()) store.win.setEnabled(true)
  // A later device fence can fail after earlier services have already stopped.
  // Reopen their admission without reconnecting phones or restarting bot VMs.
  try {
    resumeDocumentLibrary(); resumeModelQualifications(); resumeModelHelpers(); documentQuitSettled = false
    userQuestions?.resume(); questionQuitSettled = false
    phones.service.resume(); phoneQuitSettled = false
    botVms.resume(); botVmQuitSettled = false
    quitAdmissionPause?.release(); quitAdmissionPause = null
  } catch { /* retain the gate until the still-stopping service settles and Quit is retried */ }
}
const deferLearningQuit = createLearningQuitGuard({
  service: engineService,
  quit: () => app.quit(),
  failed: (error) => {
    resumeAfterFailedQuit()
    console.error('[engine] Could not finish learning before quit', error)
    dialog.showErrorBox('Living Weights is still saving', 'TensorFold could not confirm that your private model is safely saved, so it remains open; inspect the learning graph before quitting again.')
  },
})
let phoneQuitSettled = false
const deferPhoneQuit = createLearningQuitGuard({
  service: () => ({ isLearningBusy: () => !phoneQuitSettled, prepareToQuit: async () => { await phones.shutdown(); phoneQuitSettled = true } }),
  quit: () => { setImmediate(() => app.quit()) },
  failed: () => { resumeAfterFailedQuit(); dialog.showErrorBox('Phone control is stopping', 'TensorFold is waiting for its phone connection to close safely; try Quit again after it stops.') },
})
let botVmQuitSettled = false
const deferBotVmQuit = createLearningQuitGuard({
  service: () => ({ isLearningBusy: () => !botVmQuitSettled, prepareToQuit: async () => { await botVms.shutdown(); botVmQuitSettled = true } }),
  quit: () => { setImmediate(() => app.quit()) },
  failed: () => { resumeAfterFailedQuit(); dialog.showErrorBox('Bot VMs are stopping', 'TensorFold could not confirm that its isolated bot work has stopped; your VM workspaces are preserved, so inspect the bot status before quitting again.') },
})
let questionQuitSettled = false
const deferQuestionQuit = createLearningQuitGuard({
  service: () => userQuestions ? { isLearningBusy: () => !questionQuitSettled, prepareToQuit: async () => { await userQuestions.shutdown(); await questionPersistence.drain(); questionQuitSettled = true } } : null,
  quit: () => { setImmediate(() => app.quit()) },
  failed: () => { resumeAfterFailedQuit(); dialog.showErrorBox('Questions are stopping', 'TensorFold could not confirm that its pending questions were safely interrupted; try Quit again after the current save finishes.') },
})
let documentQuitSettled = false
const deferDocumentQuit = createLearningQuitGuard({
  service: () => ({ isLearningBusy: () => !documentQuitSettled, prepareToQuit: async () => { await Promise.all([quiesceDocumentLibrary(), quiesceModelQualifications(), quiesceModelHelpers(), quiesceClusterWorkspace()]); documentQuitSettled = true } }),
  quit: () => { setImmediate(() => app.quit()) },
  failed: () => { resumeAfterFailedQuit(); dialog.showErrorBox('Document indexing is stopping', 'TensorFold is waiting for document indexing to stop safely; try Quit again after the current scan finishes.') },
})
let draftQuitSettled = false
const deferDraftQuit = createLearningQuitGuard({
  service: () => ({ isLearningBusy: () => !draftQuitSettled, prepareToQuit: async () => { await requestRendererDraftFlush(store.win?.webContents ?? null); draftQuitSettled = true } }),
  quit: () => { setImmediate(() => app.quit()) },
  failed: () => { resumeAfterFailedQuit(); dialog.showErrorBox('Your draft needs attention', 'TensorFold could not save an unfinished message, so it remains open; retry saving the draft before quitting.') },
})
app.on('before-quit', (event) => {
  if (store.win && !store.win.isDestroyed()) store.win.setEnabled(false)
  quitAdmissionPause ??= workspaceMutationGuard.pauseAdmission('TensorFold is quitting')
  telegramRemoteRuntime.cancelPending()
  // Stop model work before asynchronous save/device fences can release a parked
  // question; Quit must never interpret an interrupted question as permission.
  for (const controller of aborters.values()) controller.abort()
  for (const controller of roomAborters.values()) controller.abort()
  for (const controller of missionAborters.values()) controller.abort()
  automationRuntime?.abortAll()
  if (deferLearningQuit(event)) return
  if (deferQuestionQuit(event)) return
  if (deferPhoneQuit(event)) return
  if (deferBotVmQuit(event)) return
  // The renderer cannot accept new keyboard input while device/model fences run; save last.
  if (deferDocumentQuit(event)) return
  if (deferDraftQuit(event)) return
  desktopModeRuntime.dispose()
  botPollingApi.stopBotControlPolling()
  stopAllWhatsAppBridges()
  closeBrowserAutomationSessions()
  stopCaffeinate()
  // Abort in-flight thread/room/mission/automation runs: CLI one-shot transports spawn
  // detached and are only killed via their run's abort signal, so an unaborted run would
  // outlive the app as a parentless process against the user's workspace.
  try { for (const controller of aborters.values()) controller.abort() } catch { /* best effort */ }
  try { for (const controller of roomAborters.values()) controller.abort() } catch { /* best effort */ }
  try { for (const controller of missionAborters.values()) controller.abort() } catch { /* best effort */ }
  try { automationRuntime?.abortAll() } catch { /* best effort */ }
  // The computer-use helper never outlives the app.
  try { shutdownComputerUse() } catch { /* best effort */ }
  attachmentTextService.shutdown()
  // FIX 1b: reap all live PTYs on app quit so shells don't outlive the process
  try { killAllTerminals() } catch { /* best effort */ }
  // Close every pooled codex app-server process so it doesn't outlive the app either.
  try { closeAllCodexAppServerSessions() } catch { /* best effort */ }
  // The built-in engine holds a model in memory; it gets SIGTERM now and SIGKILL at process exit.
  try { engineService()?.shutdown(false) } catch { /* best effort */ }
  void mcpHost.shutdown()
  void webhookServer.stop()
  void mobileBridgeRuntime.stop()
  void remoteServer.stop()
})
app.on('window-all-closed', () => { if (!HEADLESS_MODE && process.platform !== 'darwin' && !desktopModeRuntime.canBackground()) app.quit() })
return { isDraftQuitSettled: () => draftQuitSettled }
}
