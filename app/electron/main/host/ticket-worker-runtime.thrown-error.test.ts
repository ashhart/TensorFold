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

type Failure = 'agent' | 'failover-setup' | 'none'

async function runWorker(phase: 'build' | 'review', failure: Failure) {
  const provider = { id: 'fixture', name: 'Fixture', kind: 'local', baseUrl: 'http://127.0.0.1:1/v1', models: ['fixture'] }
  const ticket: any = { id: 'ticket', projectId: 'project', roomId: null, title: 'Synthetic ticket', body: '', type: 'task',
    status: phase === 'review' ? 'review' : 'ready', priority: 'medium', effort: 'small', tags: [], parentId: null, assignee: null,
    threadId: null, allowedCapabilities: ['read'], requiredEvidence: [], acceptanceCriteria: [], dependsOn: [], order: 1,
    createdAt: 1, updatedAt: 1 }
  const store: any = {
    projects: [{ id: 'project', name: 'Synthetic project', cwd: '/synthetic-root/project' }],
    rooms: [], tickets: [ticket], threads: [],
    settings: { providers: [provider], reasoningEffort: 'medium', approvalMode: 'suggest', temperature: 0 },
  }
  let finished!: (status: string) => void
  const done = new Promise<string>((resolve) => { finished = resolve })
  const rendererErrors: string[] = []
  const imports: Record<string, any> = {
    'node:crypto': { randomUUID }, 'node:path': path,
    '../../agent/response-language': { selectedResponseLocale: () => 'en' },
    '../../agent/loop': { runAgent: async () => { if (failure !== 'none') throw new Error('Synthetic agent setup failure') } },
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
      resolveProjectProvider: () => ({ baseProvider: provider, provider, providerAccountId: 'first', model: 'fixture' }),
      runtimeProviderWithFreshModels: async () => { throw new Error('Synthetic failover account refresh failure') },
      modelRouteAccountLabel: () => 'Fixture', modelRouteAutoFailoverEnabled: () => true,
      modelRouteFailoverText: () => '', modelRouteResetPolicy: () => 'rotate_on_limit',
      modelRouter: {
        select: () => ({ selected: true, selectedAccountId: 'first', audit: { action: 'keep', reason: 'Fixture' } }),
        routeAfterError: () => failure === 'failover-setup'
          ? { signal: { kind: 'rate_limit', resetAt: null }, audit: [], route: { selected: true, selectedAccountId: 'second', audit: { action: 'failover', reason: 'Fixture' } } }
          : { signal: null, audit: [], route: { selected: false, selectedAccountId: null, audit: { action: 'keep', reason: 'Fixture' } } },
      },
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
    emitToRenderer: (event: any) => { if (event.type === 'error') rendererErrors.push(event.message) },
    addThreadNotice: noop, auditModelRoute: async () => {},
    markRouteErrorRecovered: noop, injectThreadRouteHandoff: () => '', aborters: new Map(),
    workspaceMutationGuard: { assertThreadStartAllowed: noop, reserveStart: () => ({ addWorkspaceKeys: noop, addThreadId: noop, release: noop }) },
    applyEventToThread: noop, activeJob: () => null, finishJob: (_job: any, status: string) => finished(status),
    markUndrainedCues: noop, effectiveContextLimit: () => 16_384,
  })
  const thread = await runtime.startTicketWork({ ticketId: ticket.id, opts: { phase } })
  const job = await done
  return { job, ticket: ticket.status, thread: thread.status, rendererErrors }
}

// An error thrown before the agent loop writes no timeline error item; it must not settle the ticket as done.
assert.deepEqual(await runWorker('review', 'agent'), { job: 'failed', ticket: 'needs_clarification', thread: 'error', rendererErrors: ['Synthetic agent setup failure'] })
assert.deepEqual(await runWorker('build', 'agent'), { job: 'failed', ticket: 'needs_clarification', thread: 'error', rendererErrors: ['Synthetic agent setup failure'] })
assert.deepEqual(await runWorker('build', 'failover-setup'), { job: 'failed', ticket: 'needs_clarification', thread: 'error', rendererErrors: ['Synthetic failover account refresh failure'] })
assert.deepEqual(await runWorker('review', 'none'), { job: 'completed', ticket: 'completed', thread: 'idle', rendererErrors: [] })
assert.deepEqual(await runWorker('build', 'none'), { job: 'completed', ticket: 'review', thread: 'idle', rendererErrors: [] })
console.log('PASS ticket-worker-runtime: a ticket run that throws settles as failed, not done')
