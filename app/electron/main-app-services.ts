import { app, dialog } from 'electron'
import { store } from './main/state'
import { handle } from './main/host/ipc'
import { saveSettings, saveThreads, saveProjects, saveThreadQuestion, readProtectedJson, writeProtectedJson, vontraHomeDir } from './store'
import { registerCommandsIpc } from './main/host/commands-ipc'
import { registerTerminalIpc, liveTerminalCount, type TerminalRemoteApi } from './main/host/terminal-runtime'
import { registerMiscIpc } from './main/host/misc-ipc'
import { persistArtifacts, preserveStateForUpdate } from './main/host/persistence'
import { registerExportIpc } from './main/host/export-ipc'
import { registerIncidentIpc } from './main/host/incidents-ipc'
import { effectiveContextLimit } from './main/host/context-limit'
import { createEngineRuntime, engineService } from './main/host/engine-runtime'
import { surfaceModelOverride } from './agent/provider-accounts'
import { registerModelBenchmarkIpc } from './main/host/ipc/model-benchmark-ipc'
import { registerEngineIpc } from './main/host/ipc/engine-ipc'
import { initializePhoneHost, type PhoneHost } from './main/host/phone-host'
import { registerPhoneIpc } from './main/host/ipc/phone-ipc'
import { initializeBotVmHost, type BotVmHost } from './main/host/bot-vm-host'
import { registerBotVmIpc } from './main/host/ipc/bot-vm-ipc'
import { createUserQuestionPersistence } from './main/host/user-question-persistence'
import { initializeUserQuestionHost, getUserQuestionHost, type UserQuestionHost } from './main/host/user-question-host'
import { registerUserQuestionIpc } from './main/host/ipc/user-question-ipc'
import { assertClusterWorkspaceIdle } from './main/host/cluster-runtime'
import { assertUpdateQuiescent } from './main/host/update-quiescence'
import { registerModelHelperRuntime } from './main/host/model-helper-runtime'
import { registerModelQualificationRuntime } from './main/host/model-qualification-runtime'
import { registerWorkspaceBackupRuntime } from './main/host/workspace-backup/runtime'
import type { BackupHostState } from './main/host/workspace-backup/repository'
import { configureUpdateInstallSafety, registerUpdateInstallIpc } from './main/host/updates'
import { requestRendererDraftFlush } from './main/host/ipc/composer-draft-ipc'
import { beginComposerDraftPurge, endComposerDraftPurge } from './store/composer-drafts'
import { normalizeAgentPresets, captureBotConfig } from '../shared/bot-policy'
import { requireSecurityRole } from './main/host/audit'
import { sendToRenderer } from './main/host/renderer-events'
import { isRestrictedBot } from '../shared/bot-tool-policy'
import { isExternalProvider } from '../shared/provider-trust'
import { runtimeProvider } from './main/host/provider-runtime'
import { assertBotLifecycleIdle } from './main/host/bot-run-boundary'
import { HEADLESS_MODE } from './main/early-electron-paths'
import type { MainAppAgent } from './main-app-agent'
import type { MainAppHost } from './main-app-host'
import type { RemoteControlServer } from './agent/remote-control'
import type { WorkspaceMutationGuard } from './main/host/workspace-mutation-guard'
import type { UserQuestion } from './agent/types'

export interface MainAppMobileBridge {
  initialize(): Promise<void>
  registerIpc(): void
  stop(): Promise<void>
  activeOperations(): number
}

interface MainAppServicesDeps {
  agent: MainAppAgent
  host: MainAppHost
  remoteServer: RemoteControlServer
  mobileBridgeRuntime: MainAppMobileBridge
  workspaceMutationGuard: WorkspaceMutationGuard
  setTerminalRemoteApi(runtime: TerminalRemoteApi): void
}

export interface MainAppQuestionPersistence {
  commit(run: { threadId: string; runId: string; itemId: string }, question: UserQuestion): Promise<void>
  drain(): Promise<void>
}

export interface MainAppServices {
  terminalRemoteApi: TerminalRemoteApi
  phones: PhoneHost
  botVms: BotVmHost
  questionPersistence: MainAppQuestionPersistence
  userQuestions: UserQuestionHost | null
  persistWorkspaceSnapshot(next: BackupHostState): Promise<void>
}

export function createMainAppServices(deps: MainAppServicesDeps): MainAppServices {
const { agent, host, remoteServer, mobileBridgeRuntime, workspaceMutationGuard, setTerminalRemoteApi } = deps
const {
  aborters, pendingApprovals, pendingApprovalMeta, roomAborters, runningMissions,
  missionAborters, missionApprovalResolvers, projectSkills, observerHub, fullToolContext,
  missionApi, emitIncident, replaceMission, getMission, emitToRenderer,
} = agent
const {
  providerStatusRuntime, cancelThreadRun, guideThreadRun, startThreadRun, loopHost,
  applyEventToThread,
} = host
registerCommandsIpc()
mobileBridgeRuntime.registerIpc()
const terminalRemoteApi = registerTerminalIpc({ remoteSink: (ev) => remoteServer.publish({ kind: 'terminal', data: ev }), workspaceMutationGuard }).remoteApi
setTerminalRemoteApi(terminalRemoteApi)

registerMiscIpc({
  projectSkills,
  observerHub,
  providerStatus: providerStatusRuntime,
  cancelThreadRun,
  guideThreadRun,
  startThreadRun,
  loopHost,
  persistArtifacts,
})

registerExportIpc()

// ── Phase 6: production incident mode ────────────────────────────────────────
registerIncidentIpc({
  effectiveContextLimit,
  fullToolContext,
  applyEventToThread,
  replaceMission,
  getMission,
  runMission: missionApi.runMission,
  emitIncident,
})

// Built-in TensorFold engine: Models page, pulls, and the engine behind the built-in provider.
createEngineRuntime()
const assertCanBenchmark = () => {
  requireSecurityRole('operator', 'benchmark a local model')
  if (store.threads.some((thread) => {
    const providerId = thread.providerId ?? surfaceModelOverride(store.settings, thread.kind === 'chat' ? 'chat' : 'code')?.providerId ?? store.settings.activeProviderId
    return providerId === 'tensorfold' && !thread.orchestratorHostId && thread.workspace?.kind !== 'ssh' && (thread.status === 'running' || aborters.has(thread.id))
  })) throw new Error('Finish or stop active local conversations before benchmarking a model.')
}
registerModelBenchmarkIpc(engineService, { assertCanBenchmark, reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['engine:local'] }) })
registerEngineIpc(engineService, {
  assertCanCompare: () => {
    requireSecurityRole('operator', 'compare two local models')
    if (store.threads.some((thread) => {
      const providerId = thread.providerId ?? surfaceModelOverride(store.settings, thread.kind === 'chat' ? 'chat' : 'code')?.providerId ?? store.settings.activeProviderId
      return providerId === 'tensorfold' && !thread.orchestratorHostId && thread.workspace?.kind !== 'ssh' && (thread.status === 'running' || aborters.has(thread.id))
    })) throw new Error('Finish or stop active local conversations before comparing models.')
  },
  reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['engine:local'] }),
  assertCanEnableCortheon: () => {
    if (store.threads.some((thread) => aborters.has(thread.id) && (thread.phoneLocalOnly || thread.googleLocalOnly || thread.bot?.executionTarget === 'vm' || isRestrictedBot(thread.bot)))) {
      throw new Error('Stop active phone, isolated or restricted bot conversations before enabling Cortheon; hidden research cannot bypass their execution boundaries.')
    }
  },
})
const phones = initializePhoneHost({
  appHome: vontraHomeDir(), supported: !HEADLESS_MODE,
  authorizeThread: (id) => {
    const thread = store.threads.find((candidate) => candidate.id === id)
    if (HEADLESS_MODE || !thread || thread.kind !== 'chat' || thread.orchestratorHostId || thread.workspace?.kind === 'ssh') throw new Error('Phone control requires a chat in this local desktop app.')
    // An unpinned chat runs on the chat surface route before the active provider, as thread-run-start resolves it.
    const providerId = thread.providerId ?? surfaceModelOverride(store.settings, 'chat')?.providerId ?? store.settings.activeProviderId
    const provider = store.settings.providers.find((candidate) => candidate.id === providerId)
    if (!provider || isExternalProvider(runtimeProvider(provider, thread.providerAccountId))) throw new Error('Choose the built-in TensorFold engine or another model running on this Mac before granting phone access.')
    if (engineService()?.hasExternalResearchEnabled()) throw new Error('Turn Cortheon off in AI settings before granting phone access; phone chats keep research and model processing local.')
  },
  markChatLocal: async (id) => {
    const thread = store.threads.find((candidate) => candidate.id === id)
    if (!thread) throw new Error('This chat is no longer available.')
    if (thread.phoneLocalOnly) return
    thread.phoneLocalOnly = true
    try { await saveThreads(store.threads) } catch (error) { delete thread.phoneLocalOnly; throw error }
    sendToRenderer('thread:update', thread)
  },
  cancelThread: (id) => { cancelThreadRun(id) },
  emit: (snapshot) => { sendToRenderer('phone:event', snapshot) },
})
registerPhoneIpc(phones, { reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['phone:local'] }) })
const botVms = initializeBotVmHost({
  appHome: vontraHomeDir(), supported: !HEADLESS_MODE,
  reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['bot:vm'] }),
})
registerBotVmIpc(botVms, {
  authorizeBot: (id) => {
    if (HEADLESS_MODE || !store.settings?.agentPresets.some((bot) => bot.id === id)) throw new Error('Choose a saved bot in this local desktop app.')
  },
  authorizeBotStart: (id) => {
    const preset = store.settings?.agentPresets.find((bot) => bot.id === id)
    if (HEADLESS_MODE || !preset || preset.executionTarget !== 'vm') throw new Error('Choose a saved VM bot in this local desktop app.')
    assertBotLifecycleIdle(id)
    captureBotConfig(preset, store.settings.providers)
  },
  cancelBotRuns: (id) => {
    for (const thread of store.threads) if (thread.bot?.presetId === id) aborters.get(thread.id)?.abort()
  },
  reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['bot:vm'] }),
})
const isQuestionRunActive = (threadId: string, runId: string) => {
  const controller = aborters.get(threadId)
  return !!controller && !controller.signal.aborted && store.threads.find((thread) => thread.id === threadId)?.activeRunContract?.runId === runId
}
const questionPersistence = createUserQuestionPersistence({
  getThread: (id) => store.threads.find((thread) => thread.id === id) ?? null,
  save: (run, patch) => saveThreadQuestion(() => store.threads, run, patch),
  emit: (run, patch) => {
    // A slow encrypted write must not raise a fresh attention notice after Stop.
    if (patch.question?.state !== 'interrupted' && !isQuestionRunActive(run.threadId, run.runId)) return
    if (patch.question?.state === 'pending' && !getUserQuestionHost()?.isWaiting(patch.question.id)) return
    emitToRenderer({ ...run, type: 'item_update', id: run.itemId, patch })
  },
})
const userQuestions = HEADLESS_MODE ? null : initializeUserQuestionHost({
  getThread: (id) => store.threads.find((thread) => thread.id === id) ?? null,
  isRunActive: isQuestionRunActive,
  commitQuestion: questionPersistence.commit,
})
if (userQuestions) registerUserQuestionIpc(userQuestions, { reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['user:question'] }) })
function assertWorkspaceIdle(): void {
  assertClusterWorkspaceIdle()
  assertUpdateQuiescent({
    ready: app.isReady() && !!store.settings,
    threadControllers: aborters.size,
    roomControllers: roomAborters.size,
    missionControllers: missionAborters.size,
    runningMissions: runningMissions.size,
    pendingApprovals: pendingApprovals.size + pendingApprovalMeta.size + missionApprovalResolvers.size,
    runningThreads: store.threads.filter((thread) => thread.status === 'running').length,
    activeJobs: store.jobs.filter((job) => ['queued', 'running', 'waiting_approval'].includes(job.status)).length,
    runningAutomations: store.automations.filter((automation) => automation.runs?.some((run) => run.status === 'running')).length,
    liveTerminals: liveTerminalCount(),
    mobileOperations: mobileBridgeRuntime.activeOperations(),
    engineRequests: engineService()?.supervisor.activeRequestCount ?? 0,
    modelLoading: engineService()?.supervisor.status().state === 'starting',
    modelDownloads: engineService()?.pullList().filter((pull) => ['queued', 'running', 'verifying'].includes(pull.state)).length ?? 0,
  })
}
async function persistWorkspaceSnapshot(next: BackupHostState): Promise<void> {
  next.settings.agentPresets = normalizeAgentPresets(next.settings.agentPresets ?? [], true)
  const results = await Promise.allSettled([saveSettings(next.settings), saveThreads(next.threads), saveProjects(next.projects)])
  if (results.some(result => result.status === 'rejected')) throw new Error('Workspace storage could not complete; restore will roll back the reviewed items.')
}
registerModelHelperRuntime({ reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['models:helper'] }), assertIdle: assertWorkspaceIdle })
registerModelQualificationRuntime({ reserveOperation: () => workspaceMutationGuard.reserveStart({ workspaceKeys: ['models:qualification'] }), assertIdle: assertWorkspaceIdle })
registerWorkspaceBackupRuntime({
  handle,
  authorize: () => requireSecurityRole('owner', 'back up or restore this workspace'),
  profileRoot: vontraHomeDir,
  getState: () => ({ settings: store.settings, threads: store.threads, projects: store.projects }),
  setState: next => { store.settings = next.settings; store.threads = next.threads; store.projects = next.projects },
  persist: persistWorkspaceSnapshot,
  readProtectedJson, writeProtectedJson,
  flushDrafts: event => requestRendererDraftFlush(event.sender),
  pauseDraftWrites: beginComposerDraftPurge,
  resumeDraftWrites: endComposerDraftPurge,
  acquireLease: () => workspaceMutationGuard.acquireGlobal('Workspace backup or restore'),
  assertIdle: assertWorkspaceIdle,
  chooseOpen: async () => { const result = await dialog.showOpenDialog({ title: 'Choose an encrypted workspace backup', properties: ['openFile'], filters: [{ name: 'TensorFold backup', extensions: ['tfbackup'] }] }); return result.canceled ? null : result.filePaths[0] ?? null },
  chooseSave: async () => { const result = await dialog.showSaveDialog({ title: 'Save encrypted workspace backup', defaultPath: 'tensorfold-workspace.tfbackup', filters: [{ name: 'TensorFold backup', extensions: ['tfbackup'] }] }); return result.canceled ? null : result.filePath ?? null },
  publishRestored: () => { sendToRenderer('composer-drafts:reset', null); setImmediate(() => store.win?.webContents.reload()) },
})
configureUpdateInstallSafety({
  acquireLease: () => workspaceMutationGuard.acquireGlobal('App update installation'),
  assertIdle: assertWorkspaceIdle,
  preserve: preserveStateForUpdate,
})
registerUpdateInstallIpc()


// ---------------------------------------------------------------- lifecycle

return { terminalRemoteApi, phones, botVms, questionPersistence, userQuestions, persistWorkspaceSnapshot }
}
