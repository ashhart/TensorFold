import type { ConnectorEvent, GitCommitResult, GitDiffFile, GitHygieneReport, GitHygieneSanitizeResult, GitStatus, Project, Room, Thread } from '../types'
import type { TensorFoldStudioApi } from '../ipc'
import { emit, simulate, simulateRoom, thread } from './fixtures-core'
import { autoEmit, mkAuto, mockJob, mt, replaceMockJob, ticketEmit } from './fixtures-data'
import { activeOnly, mockArchive, mockBlockedCommandReason, mockGitHygieneReport } from './runtime'
import { mockState, uid } from './state'
import { demoRunStateEvents, mockGitDiff, mockGitStatus } from './workspace-fixtures'

type WorkspaceMockApi = Pick<TensorFoldStudioApi,
  | 'getBranch'
  | 'inspectGitRepository'
  | 'initGitRepository'
  | 'scanGitHygiene'
  | 'sanitizeGitHygiene'
  | 'listFiles'
  | 'resolveInstructions'
  | 'gitStatus'
  | 'gitDiff'
  | 'revertFiles'
  | 'checkpointList'
  | 'checkpointUndoLast'
  | 'checkpointDiffLast'
  | 'checkpointTurns'
  | 'checkpointRevertTurn'
  | 'checkpointForkTurn'
  | 'previewWithheld'
  | 'handoffThread'
  | 'commit'
  | 'exec'
  | 'onAgentEvent'
  | 'listSshHosts'
  | 'sshStatus'
  | 'saveSshHost'
  | 'removeSshHost'
  | 'testSshHost'
  | 'connectSshHost'
  | 'disconnectSshHost'
  | 'resolveSshSecret'
  | 'resolveSshTrust'
  | 'listRemoteDir'
  | 'onSshStatus'
  | 'onPersistenceFailure'
  | 'onSshSecretPrompt'
  | 'onSshTrustPrompt'
  | 'windowAction'
  | 'openExternal'
  | 'getProjects'
  | 'createProject'
  | 'updateProject'
  | 'setProjectExecutionTarget'
  | 'renameProject'
  | 'deleteProject'
  | 'onProjectUpdate'
  | 'onThreadUpdate'
  | 'getRooms'
  | 'createRoom'
  | 'updateRoom'
  | 'renameRoom'
  | 'deleteRoom'
  | 'onRoomUpdate'
  | 'startRoom'
  | 'steerRoom'
  | 'mutateRoomMemory'
  | 'cancelRoom'
  | 'mergeRoomWorktree'
  | 'onRoomEvent'
  | 'getTickets'
  | 'createTicket'
  | 'updateTicket'
  | 'deleteTicket'
  | 'generateTickets'
  | 'workTicket'
  | 'onTicketUpdate'
  | 'getJobs'
  | 'retryJob'
  | 'resumeJob'
  | 'deadLetterJob'
  | 'onJobUpdate'
  | 'getAutomations'
  | 'createAutomation'
  | 'updateAutomation'
  | 'deleteAutomation'
  | 'runAutomation'
  | 'onAutomationUpdate'
  | 'onMission'
  | 'onIncident'
>

export function createMockWorkspaceApi(): WorkspaceMockApi {
  let demoRunStatesSent = false
  return {
    getBranch: async () => 'feat/dark-mode',
    inspectGitRepository: async (cwd) => ({
      cwd,
      exists: !cwd.includes('new-folder-without-git'),
      insideWorkTree: !cwd.includes('new-folder-without-git'),
      topLevel: cwd.includes('new-folder-without-git') ? null : cwd,
      branch: cwd.includes('new-folder-without-git') ? null : 'main',
      hasCommits: !cwd.includes('new-folder-without-git'),
      message: cwd.includes('new-folder-without-git') ? 'This folder is not initialized as a Git repository.' : undefined,
    }),
    initGitRepository: async (cwd) => ({ cwd, exists: true, insideWorkTree: true, topLevel: cwd, branch: 'main', hasCommits: true }),
    scanGitHygiene: async (cwd, message = ''): Promise<GitHygieneReport> => mockGitHygieneReport(cwd, message),
    sanitizeGitHygiene: async (_cwd, findings): Promise<GitHygieneSanitizeResult> => ({
      ok: true,
      changedFiles: (() => { mockState.mockGitHygieneSanitized = true; return [...new Set(findings.filter((f) => f.autoFixable && f.file).map((f) => f.file!))] })(),
      skippedFindings: findings.filter((f) => !f.autoFixable).map((f) => f.id),
    }),
    listFiles: async () => [
      'package.json', 'tsconfig.json', 'vite.config.ts', 'README.md', 'index.html',
      'src/App.tsx', 'src/main.tsx', 'src/index.css',
      'src/components/Sidebar.tsx', 'src/components/Header.tsx', 'src/components/ThemeToggle.tsx', 'src/components/Composer.tsx',
      'src/lib/store.ts', 'src/lib/theme.ts', 'src/lib/api.ts',
      'src/hooks/useTheme.ts', 'src/pages/Dashboard.tsx', 'src/pages/Settings.tsx',
      'src/styles/tokens.css', 'tests/App.test.tsx', 'tests/theme.test.ts',
    ],
    resolveInstructions: async (cwd, providerId = null, workspace = null) => {
      if (workspace?.kind === 'ssh') return { rootPath: workspace.path || cwd, providerId, nodes: [], cycles: [], resolvedContent: '', tokenEstimate: 0 }
      const shared = '# AGENTS.md (demo)\nProject conventions: use the design tokens, keep PRs small.'
      const overlay = 'Provider overlay: prefer concise diffs and cite file:line.'
      const resolvedContent = `<!-- shared: AGENTS.md -->\n${shared}\n\n<!-- imported: docs/architecture.md -->\nThe app is Electron + React; main process owns tools.${providerId ? `\n\n<!-- provider: .vontra/${providerId}.md -->\n${overlay}` : ''}`
      return {
        rootPath: cwd || '~/demo', providerId,
        nodes: [
          { id: '1', kind: 'shared', path: 'AGENTS.md', content: shared, imports: ['docs/architecture.md'], ignored: false, tokenEstimate: 28 },
          { id: '2', kind: 'imported', path: 'docs/architecture.md', content: 'The app is Electron + React; main process owns tools.', imports: [], ignored: false, tokenEstimate: 18 },
          ...(providerId ? [{ id: '3', kind: 'provider' as const, path: `.vontra/${providerId}.md`, content: overlay, imports: [], ignored: false, tokenEstimate: 14 }] : []),
        ],
        cycles: [],
        resolvedContent,
        tokenEstimate: Math.round(resolvedContent.length / 4),
      }
    },
    gitStatus: async (cwd): Promise<GitStatus> => mockGitStatus(cwd),
    gitDiff: async (cwd, paths): Promise<GitDiffFile[]> => mockGitDiff(cwd, paths),
    revertFiles: async () => {},
    checkpointList: async () => [],
    checkpointUndoLast: async () => ({ ok: false, error: 'Checkpoints require the desktop app.' }),
    checkpointDiffLast: async () => ({ ok: false, error: 'Checkpoints require the desktop app.' }),
    // Turn checkpoints are SIMULATED in the browser demo (like session import): one demo
    // checkpoint per user message, revert truncates the mock timeline, fork clones it.
    checkpointTurns: async ({ threadId }) => {
      const t = mockState.threads.find((x) => x.id === threadId)
      if (!t) return []
      const users = t.timeline.filter((i) => i.kind === 'user')
      return users.map((item, idx) => ({
        threadId,
        turn: idx + 1,
        createdAt: Date.now() - (users.length - idx) * 120_000,
        fileRef: t.kind === 'chat' ? null : `refs/vontra/checkpoints/${threadId}/turn/${idx + 1}`,
        fileSha: t.kind === 'chat' ? null : 'demo1234',
        conversationId: `demo-cvk-${threadId}-${idx + 1}`,
        fingerprint: `demo-fp-${idx + 1}`,
        messageCount: Math.max(0, t.timeline.indexOf(item)),
        branch: 'main',
        planId: null,
        label: `turn ${idx + 1}`,
      }))
    },
    checkpointRevertTurn: async ({ threadId, turn }) => {
      const t = mockState.threads.find((x) => x.id === threadId)
      if (!t) return { ok: false, turn, error: 'Thread not found.' }
      let seen = 0
      const cut = t.timeline.findIndex((i) => i.kind === 'user' && ++seen === turn)
      if (cut < 0) return { ok: false, turn, error: `No demo checkpoint for turn ${turn}.` }
      t.timeline = t.timeline.slice(0, cut)
      t.updatedAt = Date.now()
      return { ok: true, turn }
    },
    checkpointForkTurn: async ({ threadId, turn, worktree }) => {
      const src = mockState.threads.find((x) => x.id === threadId)
      if (!src) return { ok: false, error: 'Thread not found.' }
      let seen = 0
      const cut = src.timeline.findIndex((i) => i.kind === 'user' && ++seen === turn)
      if (cut < 0) return { ok: false, error: `No demo checkpoint for turn ${turn}.` }
      const demoWorktree = worktree ? `~/.vontra/worktrees/${threadId.slice(0, 8)}-turn${turn}-fork-1` : null
      const t: Thread = {
        ...src,
        id: uid(),
        title: `Fork of ${src.title}`,
        ...(demoWorktree ? { cwd: demoWorktree } : {}),
        apiMessages: [],
        timeline: [
          ...src.timeline.slice(0, cut),
          { id: uid(), kind: 'notice', text: `Forked from “${src.title}” at turn ${turn} (branch fork-1). This thread continues independently — the original is untouched.${demoWorktree ? `\nThis fork lives in its own worktree: ${demoWorktree} (simulated in the browser demo).` : ''}`, createdAt: Date.now() },
        ],
        createdAt: Date.now(),
        updatedAt: Date.now(),
        status: 'idle',
      }
      mockState.threads = [t, ...mockState.threads]
      return { ok: true, branch: 'fork-1', fileRef: null, thread: t, worktreePath: demoWorktree, worktreeError: null }
    },
    // Cross-engine handoff (VST-036) — simulated: a new thread on the target engine seeded
    // by a handoff notice (the desktop app also auto-runs the flattened transcript).
    // Demo-mode stand-in for the host's planning-guard preview: terms and emails only.
    previewWithheld: async ({ text, terms }) => {
      let total = 0
      let out = String(text ?? '').replace(/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, () => { total++; return `[EMAIL_${total}]` })
      for (const [i, term] of (terms ?? []).filter((t) => t.trim()).entries()) {
        out = out.replace(new RegExp(`\\b${term.trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'gi'), () => { total++; return `[TERM_${i + 1}]` })
      }
      return { text: out, withheld: total ? 'terms and emails (demo preview)' : '', total }
    },
    handoffThread: async ({ threadId, toProviderId, toModel }) => {
      const src = mockState.threads.find((x) => x.id === threadId)
      if (!src) throw new Error('The source thread no longer exists.')
      if (src.providerId === toProviderId) throw new Error('Handoff requires a different target engine.')
      const toProvider = mockState.settings.providers.find((p) => p.id === toProviderId)
      const t: Thread = {
        ...src,
        id: uid(),
        title: `${src.title} → ${toProvider?.name ?? toProviderId}`,
        providerId: toProviderId,
        model: toModel?.trim() || src.model,
        apiMessages: [],
        timeline: [{ id: uid(), kind: 'notice', text: `Handed off from “${src.title}” to ${toProvider?.name ?? toProviderId}. In the desktop app the flattened transcript runs as the first turn (simulated here).`, createdAt: Date.now() }],
        createdAt: Date.now(),
        updatedAt: Date.now(),
        status: 'idle',
      }
      mockState.threads = [t, ...mockState.threads]
      return t
    },
    commit: async (cwd, message): Promise<GitCommitResult> => ({ ok: true, hygiene: mockGitHygieneReport(cwd, `${message} clean`), message: message.replace(/^co-authored-by:.*$/gim, '').trim() || 'TensorFold changes' }),
    exec: async (_cwd, command) => {
      await new Promise((r) => setTimeout(r, 250))
      const blocked = mockBlockedCommandReason(command)
      if (blocked) return { output: `Blocked by TensorFold safety policy: ${blocked}.`, code: 126 }
      if (/^ls/.test(command)) return { output: 'src/        electron/    package.json\nindex.html  README.md    tsconfig.json', code: 0 }
      if (/git status/.test(command)) return { output: 'On branch main\nnothing to commit, working tree clean', code: 0 }
      return { output: `(demo) ran: ${command}\nThe desktop app runs this in your workspace and streams real output.`, code: 0 }
    },
    onAgentEvent: (cb) => {
      mockState.listener = cb
      // Replay the demo's live run states once, so the sidebar shows running and waiting rows.
      if (!demoRunStatesSent) { demoRunStatesSent = true; setTimeout(() => demoRunStateEvents().forEach(emit), 300) }
      return () => { mockState.listener = null }
    },

    // SSH remote workspaces — demo stubs (real SSH only runs in the desktop app)
    listSshHosts: async () => mockState.settings.sshHosts ?? [],
    sshStatus: async (hostId) => ({ hostId, phase: 'idle' as const }),
    saveSshHost: async (host) => {
      const list = mockState.settings.sshHosts ?? []
      const idx = list.findIndex((h) => h.id === host.id)
      mockState.settings.sshHosts = idx >= 0 ? list.map((h) => (h.id === host.id ? host : h)) : [...list, host]
      return mockState.settings.sshHosts
    },
    removeSshHost: async (hostId) => {
      mockState.settings.sshHosts = (mockState.settings.sshHosts ?? []).filter((h) => h.id !== hostId)
      return mockState.settings.sshHosts
    },
    testSshHost: async () => ({ ok: false, message: 'SSH connections only run in the desktop app.' }),
    connectSshHost: async (hostId) => ({ hostId, phase: 'error' as const, lastError: 'SSH only runs in the desktop app.' }),
    disconnectSshHost: async () => ({ ok: true }),
    resolveSshSecret: async () => ({ ok: true }),
    resolveSshTrust: async () => ({ ok: true }),
    listRemoteDir: async () => [],
    onSshStatus: () => () => {},
    onPersistenceFailure: () => () => {},
    onSshSecretPrompt: () => () => {},
    onSshTrustPrompt: () => () => {},
    windowAction: async () => {},
    openExternal: async () => {},

    getProjects: async () => activeOnly(mockState.projects),
    createProject: async (opts) => {
      const now = Date.now()
      const p: Project = {
        id: opts.id || uid(),
        name: opts.name || 'New project',
        cwd: opts.cwd || '',
        workspace: opts.workspace ?? null,
        memory: opts.memory ?? '',
        team: opts.team ?? '',
        mode: opts.mode || 'solo',
        localOnly: opts.localOnly ?? false,
        executionTarget: opts.executionTarget === 'orchestrator' ? 'orchestrator' : 'local',
        orchestratorId: opts.orchestratorId ?? null,
        defaultProviderId: opts.defaultProviderId ?? null,
        defaultProviderAccountId: opts.defaultProviderAccountId ?? null,
        defaultModel: opts.defaultModel ?? null,
        kanban: opts.kanban ?? { modelMode: 'single' },
        tags: opts.tags ?? [],
        archivedAt: opts.archivedAt ?? null,
        createdAt: opts.createdAt ?? now,
        updatedAt: now,
      }
      const existing = mockState.projects.find((project) => project.id === p.id)
      if (existing) {
        Object.assign(existing, { ...p, createdAt: existing.createdAt })
        return existing
      }
      mockState.projects = [p, ...mockState.projects]
      return p
    },
    updateProject: async (id, patch) => { const p = mockState.projects.find((x) => x.id === id)!; if (p) Object.assign(p, patch); return p },
    setProjectExecutionTarget: async (id, executionTarget, orchestratorId = null, configPatch = {}) => {
      const p = mockState.projects.find((x) => x.id === id)!
      if (p) Object.assign(p, configPatch, { executionTarget, orchestratorId: executionTarget === 'orchestrator' ? orchestratorId : null, updatedAt: Date.now() })
      return p
    },
    renameProject: async (id, name) => { const p = mockState.projects.find((x) => x.id === id); if (p) { p.name = name.trim() || 'New project'; p.updatedAt = Date.now() } },
    deleteProject: async (id) => { mockArchive('project', id) },
    onProjectUpdate: () => () => {},
    onThreadUpdate: () => () => {},
    getRooms: async () => activeOnly(mockState.mockRooms),
    createRoom: async (projectId, name) => {
      const r: Room = {
        id: uid(), projectId, name: name || 'New room', seats: [],
        rootCwd: null, workspaceCwd: null, scratchpadCwd: null,
        collaborationMode: 'frontier_plans_local_builds', deliberationEffort: 'normal', workerBudget: { maxActive: 2, maxStarts: 4 }, memory: [], memorySummary: '',
        problem: '', state: 'created', events: [], finalText: '', createdAt: Date.now(), updatedAt: Date.now(),
      }
      mockState.mockRooms = [r, ...mockState.mockRooms]
      return r
    },
    updateRoom: async (id, patch) => { const r = mockState.mockRooms.find((x) => x.id === id)!; if (r) Object.assign(r, patch); return r },
    renameRoom: async (id, name) => { const r = mockState.mockRooms.find((x) => x.id === id); if (r) { r.name = name.trim() || 'New room'; r.updatedAt = Date.now() } },
    deleteRoom: async (id) => { mockArchive('room', id) },
    onRoomUpdate: () => () => {},
    startRoom: async (roomId, problem) => {
      const room = mockState.mockRooms.find((r) => r.id === roomId)
      if (!room) throw new Error('Room not found')
      const clean = problem.trim()
      if (!clean) throw new Error('Add a room objective before starting.')
      if (!room.seats.length) throw new Error('Add at least one agent to the room first.')
      room.problem = clean
      room.workspaceCwd = room.workspaceCwd || `/Users/example/.vontra/rooms/${room.id}/code`
      room.state = 'queued'
      room.updatedAt = Date.now()
      simulateRoom(roomId, clean)
      return { ok: true, room }
    },
    steerRoom: async (roomId, text) => {
      const room = mockState.mockRooms.find((x) => x.id === roomId)!
      const item = { id: uid(), tick: room.events.length + 1, kind: 'user', seat: 'you', target: 'all', text: text.trim(), createdAt: Date.now() }
      room.events.push(item)
      return item
    },
    mutateRoomMemory: async (roomId, command) => {
      const room = mockState.mockRooms.find((x) => x.id === roomId)!
      if (command.action === 'add') room.memory = [{ id: uid(), kind: command.kind, text: command.text, source: 'manual', createdAt: Date.now(), updatedAt: Date.now() }, ...(room.memory ?? [])]
      else room.memory = (room.memory ?? []).filter((entry) => entry.id !== command.entryId)
      return room
    },
    cancelRoom: async () => {},
    mergeRoomWorktree: async () => ({ ok: true, status: 'nothing', baseBranch: 'main', merged: [], remaining: [], conflict: null, blockers: [], message: '' }),
    onRoomEvent: (cb) => { mockState.roomListener = cb; return () => { mockState.roomListener = null } },

    getTickets: async () => activeOnly(mockState.mockTickets),
    createTicket: async (t) => { const tk = mt(t.projectId, uid(), t.title || 'Untitled', t.body || '', t.type || 'task', t.status || 'todo', t.priority || 'medium', t.effort || 'medium', t.tags || [], t.parentId || null, t.roomId || null); mockState.mockTickets = [tk, ...mockState.mockTickets]; return tk },
    updateTicket: async (id, patch) => { const tk = mockState.mockTickets.find((x) => x.id === id)!; if (tk) Object.assign(tk, patch); return tk },
    deleteTicket: async (id) => { mockArchive('ticket', id) },
    generateTickets: async (projectId, idea) => {
      await new Promise((r) => setTimeout(r, 1000))
      const eid = uid()
      const created = [
        mt(projectId, eid, `Epic: ${idea.slice(0, 52)}`, idea, 'epic', 'todo', 'high', 'large', ['epic'], null),
        mt(projectId, uid(), 'Set up project scaffolding', 'Initialize the repo and base config.', 'subticket', 'ready', 'high', 'small', ['setup'], eid),
        mt(projectId, uid(), 'Implement the core feature', 'Build the main capability described in the idea.', 'subticket', 'ready', 'high', 'large', ['core'], eid),
        mt(projectId, uid(), 'Add tests + a smoke run', 'Cover the core logic and verify end to end.', 'subticket', 'ready', 'medium', 'medium', ['tests'], eid),
      ]
      mockState.mockTickets = [...created, ...mockState.mockTickets]
      return created
    },
    workTicket: async (id, opts) => {
      const tk = mockState.mockTickets.find((t) => t.id === id)
      if (!tk) throw new Error('Ticket not found')
      const proj = tk.projectId ? mockState.projects.find((p) => p.id === tk.projectId) : null
      const t = thread(tk.title, proj?.cwd || '~', 0, 'running', [], 'task', tk.projectId || null)
      mockState.threads = [t, ...mockState.threads]
      tk.threadId = t.id; tk.status = 'in_progress'; tk.runState = 'running'; tk.startedAt = Date.now(); tk.assignee = opts?.model ?? 'gpt-4o'
      mockJob('ticket', tk.id, { projectId: tk.projectId, roomId: tk.roomId ?? null, ticketId: tk.id, threadId: t.id, currentThreadId: t.id, metadata: { title: tk.title, phase: opts?.phase ?? 'build' } })
      ticketEmit({ ...tk })
      simulate(t.id, tk.title)
      setTimeout(() => {
        tk.runState = 'done'; tk.status = opts?.phase === 'review' ? 'completed' : 'review'
        mockJob('ticket', tk.id, { status: 'completed', finishedAt: Date.now(), projectId: tk.projectId, ticketId: tk.id, threadId: t.id, currentThreadId: t.id })
        ticketEmit({ ...tk })
      }, 4200)
      return t
    },
    onTicketUpdate: (cb) => { mockState.ticketListener = cb; return () => { mockState.ticketListener = null } },
    getJobs: async () => mockState.mockJobs,
    retryJob: async (id, reason, nextWakeAt, resumePlan) => {
      const job = mockState.mockJobs.find((candidate) => candidate.id === id)
      if (!job || job.status === 'completed' || job.status === 'cancelled') throw new Error('Job cannot be changed from its current state.')
      return replaceMockJob(id, {
        status: 'queued',
        nextWakeAt: nextWakeAt ?? null,
        blockedReason: reason ?? null,
        resumePlan: resumePlan ?? 'Retry from the last safe checkpoint.',
        leaseOwner: null,
        leaseExpiresAt: null,
        currentRunId: null,
      }, true)
    },
    resumeJob: async (id, resumePlan) => replaceMockJob(id, {
      status: 'queued',
      nextWakeAt: null,
      blockedReason: null,
      resumePlan: resumePlan ?? 'Resume deliberately from the current state.',
      leaseOwner: null,
      leaseExpiresAt: null,
      currentRunId: null,
    }),
    deadLetterJob: async (id, reason) => {
      const job = mockState.mockJobs.find((candidate) => candidate.id === id)
      if (!job || job.status === 'completed' || job.status === 'cancelled') throw new Error('Job cannot be changed from its current state.')
      return replaceMockJob(id, {
        status: 'dead_letter',
        blockedReason: reason || 'Moved to dead letter by user.',
        leaseOwner: null,
        leaseExpiresAt: null,
        finishedAt: Date.now(),
      }, true)
    },
    onJobUpdate: (cb) => { mockState.jobListener = cb; return () => { mockState.jobListener = null } },

    getAutomations: async () => mockState.mockAutomations,
    createAutomation: async (a) => { const auto = mkAuto({ ...a, id: uid() }); mockState.mockAutomations = [auto, ...mockState.mockAutomations]; return auto },
    updateAutomation: async (id, patch) => { const a = mockState.mockAutomations.find((x) => x.id === id)!; if (a) Object.assign(a, patch, { updatedAt: Date.now() }); return a },
    deleteAutomation: async (id) => { mockState.mockAutomations = mockState.mockAutomations.filter((a) => a.id !== id) },
    runAutomation: async (id) => {
      const a = mockState.mockAutomations.find((x) => x.id === id)
      if (!a) return { ok: false }
      const run = { id: uid(), startedAt: Date.now(), finishedAt: null as number | null, status: 'running' as const, output: '' }
      a.runs = [run as any, ...a.runs].slice(0, 20); a.lastRunAt = run.startedAt; autoEmit(a)
      setTimeout(() => {
        const r = a.runs[0] as any
        r.status = 'ok'; r.finishedAt = Date.now()
        r.output = `Demo run of "${a.name}". In the desktop app this runs ${a.mode === 'agent' ? 'a full agent loop' : 'a single completion'} on ${a.model} and delivers to ${a.deliverTo}.`
        if (a.deliverTo !== 'inbox') {
          const target = a.deliverTo === 'telegram' ? 'Telegram' : 'Email'
          const event: ConnectorEvent = {
            id: uid(), connectorId: a.deliverTo, pluginName: target, action: 'automation_result_ready',
            direction: 'outbound', classification: 'approval', priority: 'normal', trustLevel: 'suggest',
            requiresApproval: true, approvalId: `automation-${a.id}-${r.id}`,
            title: `${a.name} result ready`, summary: r.output.slice(0, 500), actor: target,
            threadKey: `automation:${a.id}`, payloadKeys: ['automationId', 'runId', 'output'], createdAt: Date.now(),
          }
          mockState.mockConnectorEvents = [event, ...mockState.mockConnectorEvents].slice(0, 80)
        }
        a.lastStatus = 'ok'; autoEmit(a)
      }, 1600)
      return { ok: true }
    },
    onAutomationUpdate: (cb) => { mockState.autoListener = cb; return () => { mockState.autoListener = null } },
    onMission: () => () => {},
    onIncident: () => () => {},
  }
}
