import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as tickets from '../../agent/tickets'
import { requireTicketDependenciesReady } from '../../../shared/ticket-dependencies'
import { lexicalLocalWorkspaceKey } from './workspace-mutation-guard'
import * as reasoning from '../../../shared/reasoning-effort'
import * as botPolicy from '../../../shared/bot-policy'

const source = path.join(path.dirname(fileURLToPath(import.meta.url)), 'ticket-worker-runtime.ts')
const code = ts.transpileModule(readFileSync(source, 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

async function startWorker(phase: 'build' | 'review', seat: string, assignee: string | null) {
  const provider = { id: 'fixture', name: 'Fixture', kind: 'local', baseUrl: 'http://127.0.0.1:1/v1', models: ['fixture'] }
  const seats = ['Builder', 'Reviewer'].map((name) => ({ id: name.toLowerCase(), name, role: name, providerId: provider.id, model: 'fixture' }))
  const ticket: any = { id: 'ticket', projectId: 'project', roomId: 'room', title: 'Review input', body: '', type: 'task',
    status: phase === 'review' ? 'review' : 'ready', priority: 'medium', effort: 'small', tags: [], parentId: null, assignee,
    threadId: null, allowedCapabilities: ['read'], requiredEvidence: [], acceptanceCriteria: [], dependsOn: [], order: 1,
    createdAt: 1, updatedAt: 1 }
  const store: any = {
    projects: [{ id: 'project', name: 'Synthetic project', cwd: '/synthetic-root/project' }],
    rooms: [{ id: 'room', projectId: 'project', seats, state: 'running' }], tickets: [ticket], threads: [],
    settings: { providers: [provider], reasoningEffort: 'medium', approvalMode: 'suggest', temperature: 0 },
  }
  let finish!: () => void
  const done = new Promise<void>((resolve) => { finish = resolve })
  const imports: Record<string, any> = {
    'node:crypto': { randomUUID }, 'node:path': path,
    '../../agent/response-language': { selectedResponseLocale: () => 'en' },
    '../../agent/loop': { runAgent: async () => {} },
    '../../agent/security': { assertProviderEndpoint() {}, auditPreview: (value: string) => value },
    '../../agent/tickets': tickets, '../../agent/ticket-tool-policy': { restrictTicketToolContext: (base: any) => base },
    '../state': { store }, './audit': { requireSecurityRole() {}, auditEvent: async () => {} },
    './room-worktree': { ensureRoomWorktree: async () => '/synthetic-root/room' },
    '../../../shared/ticket-dependencies': { requireTicketDependenciesReady },
    '../../../shared/bot-policy': botPolicy,
    '../../agent/bot-tool-scope': { scopeBotToolContext: (_bot: any, base: any) => base },
    './ticket-bot': { captureTicketBot: () => undefined, assertTicketBotReady: () => {}, sameTicketBot: () => true },
    './workspace': { resolveWorkspaceCwd: async (cwd: string) => cwd, inspectGitRepository: async () => ({ branch: 'fixture' }) },
    './ticket-helpers': { summarizeTicketWorkerOutcome: () => ({ text: 'Synthetic result', evidence: [],
      codeChanged: false, testsPassed: false, signals: { commands: [], blockers: [], files: [], diffs: [] } }) },
    './workspace-mutation-guard': { lexicalLocalWorkspaceKey },
    './renderer-events': { sendToRenderer() {} },
    '../../../shared/reasoning-effort': reasoning,
    './provider-runtime': {
      ticketWorkOptionsWithProjectRoute: (_project: any, opts: any) => opts,
      resolveProjectProvider: () => ({ baseProvider: provider, provider, providerAccountId: null, model: 'fixture' }),
      runtimeProviderWithFreshModels: async () => provider,
      modelRouteAccountLabel: () => 'Fixture', modelRouteAutoFailoverEnabled: () => false,
      modelRouteFailoverText: () => '', modelRouteResetPolicy: () => 'rotate_on_limit',
      modelRouter: { select: () => ({ selected: true, selectedAccountId: null, audit: { action: 'keep', reason: 'Fixture' } }) },
    },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    assert.ok(id in imports, `unexpected import ${id}`)
    return imports[id]
  }, module, module.exports)
  const noop = () => {}
  const runtime = module.exports.createTicketWorkerRuntime({
    persistThreads: noop, persistTickets: noop, emitTicket: noop, appendRoomSupervisorEvent: noop,
    claimJob: () => ({ id: 'job', status: 'running' }), patchJob: (job: any) => job,
    fullToolContext: () => ({}), drainThreadCues: () => [], waitForThreadCue: async () => {},
    approvalResolver: () => async () => 'deny', timelineErrorSince: () => null,
    timelineError: () => new Error('Unexpected timeline error'), isHighRiskTool: () => false,
    emitToRenderer: noop, addThreadNotice: noop, auditModelRoute: async () => {},
    markRouteErrorRecovered: noop, injectThreadRouteHandoff: () => '', aborters: new Map(),
    workspaceMutationGuard: { assertThreadStartAllowed: noop, reserveStart: () => ({ addWorkspaceKeys: noop, addThreadId: noop, release: noop }) },
    applyEventToThread: noop, activeJob: () => null, finishJob: () => finish(),
    markUndrainedCues: noop, effectiveContextLimit: () => 16_384,
  })
  await runtime.startTicketWork({ ticketId: ticket.id, opts: { phase }, source: { roomId: 'room', seat } })
  const atStart = ticket.assignee
  await done
  return { atStart, settled: ticket.assignee }
}

assert.deepEqual(await startWorker('review', 'Reviewer', 'Builder'), { atStart: 'Builder', settled: 'Builder' }, 'a room review keeps the builder claim')
assert.deepEqual(await startWorker('build', 'Builder', null), { atStart: 'Builder', settled: 'Builder' }, 'a room build claims the ticket')
assert.deepEqual(await startWorker('review', 'Reviewer', null), { atStart: 'Reviewer', settled: 'Reviewer' }, 'an unclaimed review is recorded')
console.log('PASS ticket-worker-runtime: a room review worker keeps the builder claim on the ticket')
