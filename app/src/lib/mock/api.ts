import { createMockClusterApi } from './clusters'
import { validateDocumentSourceIds } from '../../../shared/document-collections'
import { createMockModelQualificationApi } from './model-qualification'
import { createMockWorkspaceBackupApi } from './workspace-backup'
import { createMockReadableExportApi } from './readable-export'
import { createMockConversationSearchApi } from './conversation-search'
import { createMockDocumentLibraryApi } from './document-library'
import { createMockGoogleWorkspaceApi } from './google-workspace'
import { createMockTelegramRemoteApi } from './telegram-remote'
import { parseThreadMemoryPolicy, threadMemoryPolicyRevision, assertThreadMemoryTransport } from '../../../shared/thread-memory-policy'
import { modelForReadiness } from '../../../shared/model-readiness'
import type { AgentEvent, Settings, StartRunPayload, Thread, CreateMissionInput, CreatePrLoopInput, Mission, MissionCheckpoint, MissionJournalEvent, MissionPendingApproval, MissionStatus, Command, SecurityPurgeResult } from '../types'
import type { TensorFoldStudioApi } from '../ipc'
import './fixtures-core'
import './fixtures-data'
import { mockState, uid } from './state'
import { cancelSimulation, emit, simulate, thread } from './fixtures-core'
import { mockContextPressure, mockTokenUsage } from './fixtures-data'
import { CODEX_CLI_MODELS, CLAUDE_CLI_MODELS } from '../cli-models'
import { mockModelRouterSnapshot } from './connectors'
import { activeOnly, createMockLocalPrLoop, mockArchive, mockArchiveSnapshot, mockLocalMemoryCounts, mockMissionInspection, mockMissionSnapshot, mockRestore, mockSecurityControls, redactedMockSettings, updateMockMission } from './runtime'
import { createMockKnowledgeApi } from './api-knowledge'
import { createMockEngineApi } from './engine'
import { createMockModelBenchmarkApi } from './model-benchmark'
import { createMockPhoneApi } from './phone'
import { createMockWorktreeApi } from './worktrees'
import { demoApprovalThread } from './workspace-fixtures'
import { captureBotConfig } from '../../../shared/bot-policy'
import { createMockBotVmApi } from './bot-vm'
import { createMockUserQuestionApi } from './user-question'
import { createMockBotRecipeApi } from './bot-recipes'
import { createMockWhatsAppApi } from './whatsapp'
import { createMockRemoteApi } from './api-remote'
import { createMockConnectorApi } from './api-connectors'
import { createMockWorkspaceApi } from './api-workspace'
import { createMockSessionApi } from './api-session'

function isMaskedSecret(value: unknown): boolean {
  return value === '••••••••' || value === '[set]'
}

function preserveMaskedSourceSecrets<T extends { id: string }>(incoming: T[], current: T[], keys: string[]): T[] {
  const currentById = new Map(current.map((source) => [source.id, source as Record<string, unknown>]))
  return incoming.map((source) => {
    const existing = currentById.get(source.id)
    if (!existing) return source
    const next = { ...(source as Record<string, unknown>) }
    for (const key of keys) {
      if (isMaskedSecret(next[key])) next[key] = existing[key] ?? ''
    }
    return next as T
  })
}

export function createMockApi(): TensorFoldStudioApi {
  const { mockEngineReadiness, ...engineApi } = createMockEngineApi()
  const desktopModeSubs = new Set<(settings: Settings) => void>()
  return {
    modelHelperRun: async () => { throw new Error('Local helper jobs require an eligible desktop model; browser preview does not run them.') },
    modelHelperCancel: async () => {},
    reviewRunOutcome: async () => { throw new Error('Outcome review requires a completed desktop run.') },
    requestLogViewRead: async () => ({ path: null, read: false, reason: 'Reading the request log requires the desktop app.', truncated: false, entries: [] }),
    getComposerDraft: async () => { throw new Error('Persistent drafts require the desktop app.') },
    saveComposerDraft: async () => { throw new Error('Persistent drafts require the desktop app.') },
    clearComposerDraft: async () => { throw new Error('Persistent drafts require the desktop app.') },
    onComposerDraftFlush: () => () => {},
    onComposerDraftReset: () => () => {},
    acknowledgeComposerDraftFlush: async () => {},
    setDeviceWatchSpeech: async () => { throw new Error('Watch speech permissions require the desktop app.') },
    getAttachmentTextCapability: async () => ({ available: false, method: 'apple-vision', reason: 'Local text extraction requires the macOS desktop app.', maxBytes: 20 * 1024 * 1024, maxPages: 8 }),
    extractAttachmentText: async () => ({ ok: false, error: 'Local text extraction requires the macOS desktop app.' }),
    prepareMessageEdit: async () => { throw new Error('Editing saved messages requires the desktop app.') },
    editMessage: async () => { throw new Error('Editing saved messages requires the desktop app.') },
    ...createMockBotRecipeApi(),
    ...createMockWhatsAppApi(() => mockState.settings, uid),
    ...createMockGoogleWorkspaceApi(uid),
    ...createMockTelegramRemoteApi(() => mockState.settings, () => mockState.threads, () => mockState.mockRooms),
    ...createMockBotVmApi(),
    ...createMockUserQuestionApi(),
    ...createMockPhoneApi(),
    platform: 'browser',
    getSecurityControls: async () => mockSecurityControls(),
    writeClipboard: async (text: string) => {
      try {
        await navigator.clipboard?.writeText(text)
        return { ok: true }
      } catch {
        return { ok: false }
      }
    },
    purgeLocalMemory: async (): Promise<SecurityPurgeResult> => {
      const counts = mockLocalMemoryCounts()
      mockState.threads = []
      mockState.projects = []
      mockState.mockRooms = []
      mockState.mockTickets = []
      mockState.mockJobs = []
      mockState.mockAutomations = []
      mockState.mockConnectorEvents = []
      mockState.mockMissions = []
      mockState.mockProjectMemory = []
      mockState.mockProjectMemoryCandidates = []
      mockState.mockIncidents = []
      mockState.settings = {
        ...mockState.settings,
        whatsapp: {
          ...mockState.settings.whatsapp,
          sources: mockState.settings.whatsapp.sources.map((source) => ({
            ...source,
            paired: false,
            phoneNumber: null,
            credentialRotatedAt: null,
            lastError: 'Linked-device credentials were removed by the local-state purge; pair again.',
          })),
        },
      }
      return {
        ok: true,
        purgedAt: Date.now(),
        counts,
        removedPaths: ['/Users/example/.vontra/archives', '/Users/example/.vontra/rooms', '/Users/example/.vontra/updates', '/Users/example/.vontra/whatsapp-auth'],
        preservedCredentialsAndSettings: ['App settings and configured provider/cloud credentials (linked WhatsApp device credentials are removed)'],
        preservedResiduals: [],
      }
    },
    // Mirror the Electron path: never hand the renderer real keys; treat a masked
    // key on save as "unchanged" so a mask round-trip can't clobber the stored key.
    getSettings: async () => redactedMockSettings(),
    desktopModeSet: async (mode, onboardingComplete) => {
      if (mode !== 'minimal' && mode !== 'full') throw new Error('Choose Minimal or Full mode.')
      mockState.settings = { ...mockState.settings, desktopMode: mode, ...(onboardingComplete === undefined ? {} : { desktopOnboardingComplete: onboardingComplete === true }) }
      const settings = redactedMockSettings()
      for (const cb of desktopModeSubs) cb(settings)
      return settings
    },
    desktopModeHide: async () => ({ hidden: false }), // Browser previews have no system tray.
    onDesktopModeChanged: (cb) => { desktopModeSubs.add(cb); return () => desktopModeSubs.delete(cb) },
    onDesktopNavigate: () => () => {},
    saveSettings: async (s) => {
      const providers = s.providers.map((p) => {
        const cur = mockState.settings.providers.find((x) => x.id === p.id)
        const masked = p.apiKey === '••••••••' || p.apiKey === '[set]'
        const accounts = p.accounts?.map((account) => {
          const curAccount = cur?.accounts?.find((x) => x.id === account.id)
          const accountMasked = account.apiKey === '••••••••' || account.apiKey === '[set]'
          return {
            ...account,
            apiKey: accountMasked ? (curAccount?.apiKey ?? '') : account.apiKey,
            env: Object.fromEntries(Object.entries(account.env ?? {}).map(([key, value]) => [key, value === '••••••••' || value === '[set]' ? (curAccount?.env?.[key] ?? '') : value])),
          }
        })
        return {
          ...p,
          apiKey: masked ? (cur?.apiKey ?? '') : p.apiKey,
          cliEnv: Object.fromEntries(Object.entries(p.cliEnv ?? {}).map(([key, value]) => [key, value === '••••••••' || value === '[set]' ? (cur?.cliEnv?.[key] ?? '') : value])),
          accounts,
        }
      })
      const botControl = {
        ...s.botControl,
        telegram: {
          ...s.botControl.telegram,
          botToken: s.botControl.telegram.botToken === '••••••••' || s.botControl.telegram.botToken === '[set]'
            ? mockState.settings.botControl.telegram.botToken
            : s.botControl.telegram.botToken,
        },
        whatsapp: {
          ...s.botControl.whatsapp,
          accessToken: s.botControl.whatsapp.accessToken === '••••••••' || s.botControl.whatsapp.accessToken === '[set]'
            ? mockState.settings.botControl.whatsapp.accessToken
            : s.botControl.whatsapp.accessToken,
          verifyToken: s.botControl.whatsapp.verifyToken === '••••••••' || s.botControl.whatsapp.verifyToken === '[set]'
            ? mockState.settings.botControl.whatsapp.verifyToken
            : s.botControl.whatsapp.verifyToken,
          appSecret: s.botControl.whatsapp.appSecret === '••••••••' || s.botControl.whatsapp.appSecret === '[set]'
            ? mockState.settings.botControl.whatsapp.appSecret
            : s.botControl.whatsapp.appSecret,
        },
      }
      const voice = {
        ...s.voice,
        apiKey: s.voice.apiKey === '••••••••' || s.voice.apiKey === '[set]'
          ? mockState.settings.voice.apiKey
          : s.voice.apiKey,
        elevenLabsApiKey: s.voice.elevenLabsApiKey === '••••••••' || s.voice.elevenLabsApiKey === '[set]'
          ? mockState.settings.voice.elevenLabsApiKey
          : s.voice.elevenLabsApiKey,
      }
      const remoteControl = {
        ...s.remoteControl,
        authToken: s.remoteControl.authToken === '••••••••' || s.remoteControl.authToken === '[set]'
          ? mockState.settings.remoteControl.authToken
          : s.remoteControl.authToken,
        lastStartedAt: s.remoteControl.enabled ? (s.remoteControl.lastStartedAt ?? Date.now()) : s.remoteControl.lastStartedAt,
        lastError: null,
      }
      const remoteClient = {
        ...s.remoteClient,
        authToken: s.remoteClient.authToken === '••••••••' || s.remoteClient.authToken === '[set]'
          ? mockState.settings.remoteClient.authToken
          : s.remoteClient.authToken,
      }
      const remoteOrchestrators = s.remoteOrchestrators.map((host) => {
        const current = mockState.settings.remoteOrchestrators.find((item) => item.id === host.id)
        return {
          ...host,
          authToken: host.authToken === '••••••••' || host.authToken === '[set]' ? (current?.authToken ?? mockState.settings.remoteClient.authToken ?? '') : host.authToken,
        }
      })
      const email = { ...s.email, sources: preserveMaskedSourceSecrets(s.email.sources, mockState.settings.email.sources, ['password']) }
      const slack = { ...s.slack, sources: preserveMaskedSourceSecrets(s.slack.sources, mockState.settings.slack.sources, ['token']) }
      const discord = { ...s.discord, sources: preserveMaskedSourceSecrets(s.discord.sources, mockState.settings.discord.sources, ['token']) }
      const mattermost = { ...s.mattermost, sources: preserveMaskedSourceSecrets(s.mattermost.sources, mockState.settings.mattermost.sources, ['token']) }
      const matrix = { ...s.matrix, sources: preserveMaskedSourceSecrets(s.matrix.sources, mockState.settings.matrix.sources, ['token']) }
      const googlechat = { ...s.googlechat, sources: preserveMaskedSourceSecrets(s.googlechat.sources, mockState.settings.googlechat.sources, ['webhookUrl', 'accessToken']) }
      Object.assign(mockState.settings, { ...s, providers, botControl, voice, remoteControl, remoteClient, remoteOrchestrators, email, slack, discord, mattermost, matrix, googlechat })
      return redactedMockSettings()
    },
    revokeApprovalRule: async (id) => {
      mockState.settings.approvalRules = mockState.settings.approvalRules.filter((rule) => rule.id !== id)
      return redactedMockSettings()
    },
    ...createMockRemoteApi(),
    getThreads: async () => activeOnly(mockState.threads),
    getArchives: async () => mockArchiveSnapshot(),
    archiveItem: async (kind, id) => mockArchive(kind, id),
    restoreItem: async (kind, id) => mockRestore(kind, id),
    createThread: async (cwd, kind = 'task', projectId = null, _commandId, incognito = false) => {
      const proj = projectId ? mockState.projects.find((p) => p.id === projectId) : null
      const t = thread(kind === 'chat' ? 'New chat' : 'New task', cwd || proj?.cwd || mockState.settings.defaultCwd || '~', 0, 'idle', [], kind, projectId)
      t.documentSourceIds = []
      if (incognito) t.incognito = true
      mockState.threads = [t, ...mockState.threads]
      return t
    },
    createBotChat: async (presetId) => {
      const preset = mockState.settings.agentPresets.find((candidate) => candidate.id === presetId)
      if (!preset) throw new Error('Bot not found.')
      const bot = captureBotConfig(preset, mockState.settings.providers)
      const t = thread(`${bot.name} chat`, bot.executionTarget === 'vm' ? '/workspace' : '', 0, 'idle', [], 'chat', null)
      Object.assign(t, { documentSourceIds: [], bot, providerId: bot.providerId, providerAccountId: bot.providerAccountId, model: bot.model, workspace: null })
      mockState.threads = [t, ...mockState.threads]
      return t
    },
    setThreadProject: async (id, projectId) => { const t = mockState.threads.find((x) => x.id === id); if (t) { t.projectId = projectId; const proj = projectId ? mockState.projects.find((p) => p.id === projectId) : null; if (proj?.cwd) t.cwd = proj.cwd } },
    deleteThread: async (id) => { mockArchive('thread', id) },
    renameThread: async (id, title) => { const t = mockState.threads.find((x) => x.id === id); if (t) { t.title = title; t.updatedAt = Date.now() } },
    setThreadEngine: async (id, engine) => { const t = mockState.threads.find((x) => x.id === id); if (t) t.engine = engine === 'native' ? undefined : engine },
    ompStatus: async () => ({ available: true, binary: '/usr/local/bin/omp', version: 'omp v18.1.18 (demo)' }),
    configureThread: async (id, providerId, model, providerAccountId = null) => {
      const t = mockState.threads.find((x) => x.id === id)
      if (t) { t.providerId = providerId; t.providerAccountId = providerAccountId; t.model = model }
    },
    setThreadMemoryPolicy: async (id, policy, expectedRevision) => {
      const thread = mockState.threads.find((t) => t.id === id)
      if (!thread || thread.archivedAt) throw new Error('Choose an active chat.')
      if (thread.status === 'running') throw new Error('Stop this run before changing memory choices.')
      if (threadMemoryPolicyRevision(thread) !== expectedRevision) throw new Error('Memory choices changed in another window.')
      const requested = parseThreadMemoryPolicy(policy)
      assertThreadMemoryTransport({ ...thread, memoryPolicy: requested }, mockState.settings.providers.find((p) => p.id === thread.providerId))
      Object.assign(thread, { memoryPolicy: requested, memoryPolicyRevision: expectedRevision + 1 })
      return thread
    },
    patchThread: async (id, patch) => {
      const t = mockState.threads.find((x) => x.id === id)!
      if (t && Object.prototype.hasOwnProperty.call(patch, 'documentSourceIds')) {
        const ids = validateDocumentSourceIds(patch.documentSourceIds)
        if (!ids || t.status === 'running' || t.archivedAt || t.bot || t.orchestratorHostId || t.workspace?.kind === 'ssh' || t.phoneLocalOnly || t.googleLocalOnly) throw new Error('Stop the eligible local chat before choosing document collections.')
        if (ids.some(id => !mockState.settings.documents.sources.some(source => source.id === id && source.enabled))) throw new Error('Choose enabled document collections configured in this profile.')
      }
      if (t) Object.assign(t, patch)
      return t
    },
    setThreadWorkspace: async (id, workspace, cwd) => {
      const t = mockState.threads.find((x) => x.id === id)!
      if (t) { t.workspace = workspace; t.cwd = workspace?.path ?? cwd ?? t.cwd }
      return t
    },
    appendThreadNotice: async (id, text) => { const t = mockState.threads.find((x) => x.id === id); if (t) t.timeline.push({ id: `notice-${t.timeline.length}`, kind: 'notice', text, createdAt: Date.now() } as any) },
    compactThread: async (id) => {
      const t = mockState.threads.find((x) => x.id === id)
      if (!t) throw new Error('Thread not found')
      const item = { id: uid(), kind: 'notice' as const, text: 'Context compacted. Folded earlier messages into a running summary.', createdAt: Date.now() }
      t.timeline = [...t.timeline, item]
      t.compactions = [...(t.compactions ?? []), { id: uid(), at: Date.now(), trigger: 'manual', messagesFolded: 4, tokensBefore: 9200, tokensAfter: 2100, summaryExcerpt: 'Demo context summary.', kindsDropped: ['assistant', 'tool'] }]
      emit({ runId: 'demo', threadId: id, type: 'item_add', item } as AgentEvent)
      return { ok: true, thread: t }
    },
    startRun: async ({ threadId, userText }: StartRunPayload) => {
      emit({ runId: 'demo', threadId, type: 'item_add', item: { id: uid(), kind: 'user', text: userText, createdAt: Date.now() } })
      simulate(threadId, userText)
      return { runId: 'demo' }
    },
    cueRun: async ({ threadId, userText }) => {
      const id = uid()
      emit({ runId: 'demo', threadId, type: 'item_add', item: { id, kind: 'cue', title: 'Guide', text: userText, state: 'pending', meta: 'queued', createdAt: Date.now() } })
      setTimeout(() => emit({ runId: 'demo', threadId, type: 'item_update', id, patch: { state: 'ok', meta: 'applied' } }), 350)
      return { queued: true, queueDepth: 1 }
    },
    cancelRun: async (threadId) => { cancelSimulation(threadId) },
    approve: async (callId) => {
      const threadId = demoApprovalThread(callId)
      if (!threadId) return
      emit({ runId: 'demo-waiting', threadId, type: 'status', status: 'done' })
      emit({ runId: 'demo-waiting', threadId, type: 'done' })
    },
    pickDirectory: async () => '/Users/example/Projects/web-dashboard',
    getTokenUsage: async () => mockTokenUsage(),
    getContextPressure: async () => mockContextPressure(),
    getModelRouterSnapshot: async () => mockModelRouterSnapshot(),
    ...createMockConnectorApi(),
    getMissionSnapshot: async () => mockMissionSnapshot(),
    inspectMission: async (id: string) => mockMissionInspection(id),
    createMission: async (input: CreateMissionInput) => {
      const now = Date.now()
      const mission: Mission = {
        id: uid(), title: input.title || 'Untitled mission', objective: input.objective || '', status: 'queued', runBudgetClass: input.runBudgetClass || 'mission',
        stopCondition: input.stopCondition || '', repeatMode: input.repeatMode || 'until_condition', contextMode: input.contextMode || 'build_on_previous',
        roleProfileId: input.roleProfileId || 'operator', fanOutBudget: input.fanOutBudget || 'single',
        maxRuns: input.maxRuns ?? 15, costCapUsd: input.costCapUsd ?? null, expiresAt: input.expiresAt ?? null, destructiveApprovalRequired: input.destructiveApprovalRequired ?? true,
        budget: { executionClass: input.runBudgetClass || 'mission', label: input.runBudgetClass || 'Mission', maxWallSeconds: 3600, heartbeatIntervalSeconds: 30, stallGraceSeconds: 120, requiresHeartbeat: true, startedAt: null, deadlineAt: null },
        heartbeat: { intervalSeconds: 30, stallGraceSeconds: 120, required: true, count: 0, lastBeatAt: null, nextDueAt: null, missedSince: null },
        checkpoints: [], journal: [{ id: uid(), kind: 'created', actor: 'system', message: 'Mission queued.', createdAt: now, status: 'queued' }], scratchMemory: [], pendingApprovals: [],
        threadId: input.threadId ?? null, projectId: input.projectId ?? null, cwd: input.cwd ?? null, providerId: input.providerId ?? mockState.settings.activeProviderId, model: input.model ?? mockState.settings.activeModel,
        createdAt: now, updatedAt: now, startedAt: null, finishedAt: null, metadata: input.metadata,
      }
      mockState.mockMissions = [mission, ...mockState.mockMissions]
      return mission
    },
    createLocalPrLoop: async (input: CreatePrLoopInput) => createMockLocalPrLoop(input),
    setMissionStatus: async (id, status: MissionStatus, message) => updateMockMission(id, (mission) => ({ ...mission, status, updatedAt: Date.now(), startedAt: status === 'running' ? mission.startedAt ?? Date.now() : mission.startedAt, finishedAt: ['completed', 'failed', 'cancelled'].includes(status) ? Date.now() : mission.finishedAt, journal: [...mission.journal, { id: uid(), kind: status === 'running' ? 'started' : status === 'paused' ? 'paused' : status === 'completed' ? 'completed' : status === 'cancelled' ? 'cancelled' : 'status', actor: 'user', message: message || `Mission marked ${status}.`, createdAt: Date.now(), status }] })),
    recordMissionHeartbeat: async (id, message) => updateMockMission(id, (mission) => ({ ...mission, heartbeat: { ...mission.heartbeat, count: mission.heartbeat.count + 1, lastBeatAt: Date.now(), nextDueAt: Date.now() + mission.heartbeat.intervalSeconds * 1000, missedSince: null }, updatedAt: Date.now(), journal: [...mission.journal, { id: uid(), kind: 'heartbeat', actor: 'agent', message: message || 'Heartbeat recorded.', createdAt: Date.now(), status: mission.status }] })),
    addMissionCheckpoint: async (id, checkpoint: Partial<MissionCheckpoint> & { label: string; summary: string }) => updateMockMission(id, (mission) => {
      const nextCheckpoint: MissionCheckpoint = { id: uid(), sequence: mission.checkpoints.length + 1, label: checkpoint.label, summary: checkpoint.summary, status: checkpoint.status || mission.status, createdAt: Date.now(), data: checkpoint.data, artifactRefs: checkpoint.artifactRefs }
      return { ...mission, checkpoints: [...mission.checkpoints, nextCheckpoint], updatedAt: Date.now(), journal: [...mission.journal, { id: uid(), kind: 'checkpoint', actor: 'agent', message: checkpoint.summary, checkpointId: nextCheckpoint.id, createdAt: Date.now(), status: nextCheckpoint.status }] }
    }),
    appendMissionJournal: async (id, event: Partial<MissionJournalEvent> & { message: string }) => updateMockMission(id, (mission) => ({ ...mission, updatedAt: Date.now(), journal: [...mission.journal, { id: uid(), kind: event.kind || 'note', actor: event.actor || 'user', message: event.message, createdAt: Date.now(), status: event.status, checkpointId: event.checkpointId, approvalId: event.approvalId, data: event.data }] })),
    requestMissionApproval: async (id, approval: Partial<MissionPendingApproval> & { callId: string; title: string; summary: string }) => updateMockMission(id, (mission) => ({ ...mission, status: 'waiting_approval', updatedAt: Date.now(), pendingApprovals: [...mission.pendingApprovals, { id: uid(), callId: approval.callId, itemId: approval.itemId, title: approval.title, summary: approval.summary, requestedAt: Date.now(), expiresAt: approval.expiresAt ?? null, data: approval.data }] })),
    resolveMissionApproval: async (id, approvalId, decision) => updateMockMission(id, (mission) => ({ ...mission, status: mission.pendingApprovals.length <= 1 ? 'running' : 'waiting_approval', updatedAt: Date.now(), pendingApprovals: mission.pendingApprovals.filter((approval) => approval.id !== approvalId && approval.callId !== approvalId), journal: [...mission.journal, { id: uid(), kind: 'approval_resolved', actor: 'user', message: `${approvalId}: ${decision}.`, createdAt: Date.now(), status: mission.status, approvalId, data: { decision } }] })),
    testProviderResponse: async () => { throw new Error('Response testing runs in the desktop app; this browser preview does not contact model endpoints or measure latency.') },
    fetchModels: async (provider) => {
      await new Promise((r) => setTimeout(r, 700))
      if (provider.transport === 'codex-cli') return provider.models?.length ? provider.models : CODEX_CLI_MODELS
      if (provider.transport === 'claude-cli') return provider.models?.length ? provider.models : CLAUDE_CLI_MODELS
      const baseUrl = provider.baseUrl
      if (provider.source === 'openrouter' || baseUrl.includes('openrouter.ai')) return ['openrouter/free', 'openrouter/auto', 'openrouter/fusion', 'z-ai/glm-5.2', 'nvidia/nemotron-3-ultra-550b-a55b:free', 'nvidia/nemotron-3-super-120b-a12b:free', 'qwen/qwen3-coder:free', 'openai/gpt-oss-120b:free']
      if (provider.source === 'ai-gateway' || baseUrl.includes('ai-gateway.vercel.sh')) return ['openai/gpt-5.4', 'openai/gpt-5.5', 'openai/gpt-4.1', 'openai/o4-mini', 'anthropic/claude-sonnet-4.6', 'anthropic/claude-opus-4.1', 'xai/grok-4.1-fast-reasoning', 'google/gemini-2.5-pro']
      if (baseUrl.includes('9000')) return ['Qwen3-Coder-Next-MLX-8bit', 'Qwen2.5-Coder-14B-Instruct-MLX-8bit']
      if (baseUrl.includes('11434')) return ['qwen2.5-coder:14b', 'llama3.1:8b', 'deepseek-r1:7b', 'mistral-nemo']
      if (baseUrl.includes('1234')) return ['local-model', 'qwen2.5-coder-7b-instruct']
      if (baseUrl.includes('openai')) return ['gpt-4o', 'gpt-4o-mini', 'o3', 'o4-mini']
      if (baseUrl.includes('z.ai')) return ['glm-5.2', 'glm-5.1', 'glm-4.6', 'glm-4-flash', 'glm-4-air']
      return ['model-a', 'model-b']
    },
    getModelReadiness: async (input) => {
      await new Promise((r) => setTimeout(r, 120))
      const providerId = input?.providerId ?? mockState.settings.activeProviderId
      const provider = mockState.settings.providers.find((p) => p.id === providerId)
      if (!provider) return { ready: false, reason: 'no-provider', message: 'Please go to Settings and connect a cloud or local model.' }
      if (provider.source === 'tensorfold') return mockEngineReadiness(modelForReadiness(input, mockState.settings.activeProviderId, mockState.settings.activeModel))
      const name = provider.name || 'This provider'
      // Browser demo can't run local CLIs, but the default experience should still look like a
      // configured harness. Real desktop readiness uses the Electron CLI auth probe.
      if (provider.transport === 'codex-cli' || provider.transport === 'claude-cli') {
        return { ready: true, reason: 'ok', message: `${name} demo-ready.` }
      }
      const isLocal = provider.kind === 'local' || ['ollama', 'lmstudio', 'omlx'].includes(provider.source || '')
      if (!provider.baseUrl?.trim()) return { ready: false, reason: 'needs-endpoint', message: 'Please go to Settings and connect a cloud or local model.' }
      if (!isLocal && !provider.apiKey?.trim()) return { ready: true, reason: 'ok', message: `${name} demo-ready.` }
      return { ready: true, reason: 'ok', message: '' }
    },
    loginCliProvider: async () => {
      await new Promise((r) => setTimeout(r, 300))
      return { ok: false, loggedIn: false, message: 'CLI sign-in runs in the TensorFold desktop app.' }
    },
    cancelCliLogin: async () => ({ cancelled: true }),
    checkCliTransport: async () => ({ loggedIn: false, binaryPresent: false, message: 'CLI auth check unavailable in browser demo mode.' }),
    ...createMockWorktreeApi(),
    checkoutBranch: async () => ({ ok: true }),
    startLoop: async (input) => ({ id: 'mock-loop', source: input.source, surfaceId: input.surfaceId, goal: input.goal, mode: input.mode, status: 'running', cwd: '/Users/example/project', branch: 'vontra/loop-mock', phase: 'dev', cycle: 1, maxCycles: input.mode === 'ship' ? 7 : 5, checkpoints: 0, lastVerdict: null, blockers: [], log: ['Loop started (mock)'], roleThreadIds: [], createdAt: Date.now(), updatedAt: Date.now() }),
    listLoops: async () => [],
    stopLoop: async () => ({ stopped: true }),
    onLoopUpdate: () => () => {},
    // Browser demo mode has no live orchestration broker; the Command Centre still
    // snapshot-polls as the fallback, so a no-op subscription is enough not to crash.
    onOrchestrationEvent: () => () => {},
    discoverLocalProvider: async (kind) => {
      await new Promise((r) => setTimeout(r, 500))
      if (kind === 'ollama') return {
        kind,
        found: true,
        name: 'Ollama (local)',
        source: 'ollama',
        baseUrl: 'http://127.0.0.1:11434/v1',
        apiKey: 'ollama',
        models: ['qwen2.5-coder:14b', 'llama3.1:8b', 'deepseek-r1:7b'],
        defaultModel: 'qwen2.5-coder:14b',
        configPath: null,
        message: 'Demo Ollama server discovered.',
      }
      if (kind === 'lmstudio') return {
        kind,
        found: true,
        name: 'LM Studio (local)',
        source: 'lmstudio',
        baseUrl: 'http://127.0.0.1:1234/v1',
        apiKey: 'lm-studio',
        models: ['local-model', 'qwen2.5-coder-7b-instruct'],
        defaultModel: 'local-model',
        configPath: null,
        message: 'Demo LM Studio server discovered.',
      }
      return {
        kind,
        found: true,
        name: 'oMLX (local)',
        source: 'omlx',
        baseUrl: 'http://127.0.0.1:9000/v1',
        apiKey: 'demo-key',
        models: ['Qwen3-Coder-Next-MLX-8bit', 'Qwen2.5-Coder-14B-Instruct-MLX-8bit'],
        defaultModel: 'Qwen3-Coder-Next-MLX-8bit',
        configPath: '~/.omlx/settings.json',
        message: 'Demo oMLX config discovered.',
      }
    },
    discoverOmlxProvider: async () => ({
      found: true,
      baseUrl: 'http://127.0.0.1:9000/v1',
      apiKey: 'demo-key',
      models: ['Qwen3-Coder-Next-MLX-8bit', 'Qwen2.5-Coder-14B-Instruct-MLX-8bit'],
      defaultModel: 'Qwen3-Coder-Next-MLX-8bit',
      configPath: '~/.omlx/settings.json',
      message: 'Demo oMLX config discovered.',
    }),
    // Browser demo mode can't reach ElevenLabs or run a local TTS engine — there's no main
    // process to perform the HTTP call. Signal a graceful outcome so speakText() falls back to
    // the Web Speech voice instead of erroring.
    synthesizeVoice: async () => ({ ok: false, error: 'Provider speech synthesis runs in the desktop app. Falling back to the system voice.', fallback: true }),
    synthesizeLocalVoice: async () => ({ ok: false, error: 'Local TTS runs in the desktop app. Falling back to the system voice.', fallback: true }),
    getKokoroStatus: async () => ({ state: 'missing', installed: false, downloadedBytes: 0, totalBytes: 92364770, message: 'Open the desktop app to download Kokoro and read replies offline.', voices: [{ id: 'af_heart', name: 'Heart', language: 'en-US' }, { id: 'af_bella', name: 'Bella', language: 'en-US' }], modelRevision: '1939ad2a8e416c0acfeecc08a694d14ef25f2231' }),
    installKokoro: async () => ({ state: 'error', installed: false, downloadedBytes: 0, totalBytes: 92364770, message: 'Kokoro downloads run in the desktop app.', error: 'Open the TensorFold desktop app to install Kokoro.', voices: [{ id: 'af_heart', name: 'Heart', language: 'en-US' }], modelRevision: '1939ad2a8e416c0acfeecc08a694d14ef25f2231' }),
    cancelKokoroInstall: async () => ({ state: 'missing', installed: false, downloadedBytes: 0, totalBytes: 92364770, message: 'No Kokoro download is running in this preview.', voices: [{ id: 'af_heart', name: 'Heart', language: 'en-US' }], modelRevision: '1939ad2a8e416c0acfeecc08a694d14ef25f2231' }),
    removeKokoro: async () => ({ state: 'missing', installed: false, downloadedBytes: 0, totalBytes: 92364770, message: 'Kokoro is not installed in this preview.', voices: [{ id: 'af_heart', name: 'Heart', language: 'en-US' }], modelRevision: '1939ad2a8e416c0acfeecc08a694d14ef25f2231' }),
    synthesizeKokoroVoice: async () => ({ ok: false, error: 'Kokoro playback runs in the TensorFold desktop app.' }),
    cancelKokoroVoice: async () => ({ cancelled: false }),
    transcribeVoice: async () => ({ ok: false, error: 'API speech transcription runs in the desktop app.' }),
    discoverLocalTts: async (baseUrl) => ({ found: false, baseUrl: baseUrl || 'http://127.0.0.1:8080', voices: [], message: 'Local TTS discovery runs in the desktop app.' }),
    ...createMockWorkspaceApi(),
    ...createMockKnowledgeApi(),
    ...engineApi,
    ...createMockModelBenchmarkApi(),
    ...createMockReadableExportApi(),
    createArtifactPreview: async () => null,
    releaseArtifactPreview: async () => {},
    ...createMockWorkspaceBackupApi(),
    ...createMockClusterApi(),
    ...createMockModelQualificationApi(),
    ...createMockConversationSearchApi(() => mockState.threads),
    ...createMockDocumentLibraryApi(() => mockState.settings),
    ...createMockSessionApi(),
  }
}
