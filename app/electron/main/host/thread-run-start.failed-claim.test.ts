// Run: node electron/main/host/thread-run-start.failed-claim.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as jobs from '../../agent/jobs'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./thread-run-start.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const noop = () => {}
const unused = (...names: string[]) => Object.fromEntries(names.map(name => [name, () => { throw new Error(`unexpected call to ${name}`) }]))
const provider = { id: 'provider-a', name: 'Synthetic', kind: 'openai', baseUrl: 'https://example.invalid/v1', models: ['model-a'] }
const thread: any = {
  id: 'thread-a', title: 'Synthetic chat', kind: 'chat', status: 'idle', cwd: '/synthetic-root', providerId: 'provider-a', providerAccountId: null,
  model: 'model-a', timeline: [], apiMessages: [], createdAt: 1, updatedAt: 1,
}
const store: any = {
  threads: [thread], projects: [], tickets: [], jobs: [],
  settings: { providers: [provider], activeProviderId: 'provider-a', activeModel: 'model-a', agentPresets: [], approvalMode: 'ask', reasoningEffort: 'medium' },
}
let settled = 0
const modules: Record<string, unknown> = {
  '../../agent/conversation-quotation': { resolveMessageQuotes: () => [] },
  '../../agent/run-outcome-review': { assertRecoveryAllowsNewRun: noop },
  '../../agent/message-edit': { apiUserMessageRef: () => undefined },
  '../../../shared/thread-memory-policy': { assertThreadMemoryTransport: noop, captureThreadMemoryPolicy: () => ({}), threadMemoryPolicyRevision: () => 0 },
  '../../../shared/google-workspace-privacy': { assertGoogleContextTransport: noop },
  '../../store': { saveThreadMemoryPolicy: async () => thread, vontraPath: (...parts: string[]) => ['/synthetic-root', ...parts].join('/') },
  'node:crypto': { randomUUID },
  '../../agent/jobs': jobs,
  '../../agent/content': { buildUserContent: (text: string) => text },
  '../../agent/attachment-policy': { normalizeAttachments: () => [] },
  '../../agent/thread-journal': { appendThreadEvent: async () => {} },
  '../../agent/provider-accounts': { resolveProviderModel: (_provider: unknown, _account: unknown, model: string) => model, surfaceModelOverride: () => null },
  '../../agent/local-endpoint': { assertLocalEndpointAvailable: async () => {} },
  '../../agent/model-router': { routeSpendStatus: () => ({ warning: null }) },
  '../../agent/security': { assertProviderEndpointResolved: async () => {} },
  '../../agent/web-fetch-vetting': { isLocalComposerPayload: () => false },
  '../../agent/trace': { ensureAgentEventTrace: (event: unknown) => event },
  '../../agent/run-contract': { buildAgentRunContract: () => ({ id: 'contract-a', surface: 'chat', targetKind: 'thread', model: 'model-a' }), buildEventReceipt: () => ({}) },
  './checkpoint-runtime': { threadTurnNumber: () => 1 },
  '../state': { store },
  './audit': { auditEvent: async () => {}, requireSecurityRole: noop },
  './provider-runtime': {
    modelRouter: { select: () => ({ selected: true, selectedAccountId: null, requestedAccountId: null, candidates: [], audit: { action: 'select', reason: '' } }) },
    modelRouteAutoFailoverEnabled: () => false,
    runtimeProviderWithFreshModels: async (value: unknown) => value,
    selectedProviderAccountId: () => null,
    ...unused('auditModelRetry', 'auditModelRoute', 'modelRouteAccountLabel', 'modelRouteFailoverText', 'modelRouteResetPolicy'),
  },
  './workspace-mutation-guard': unused('canonicalLocalWorkspaceKey', 'lexicalLocalWorkspaceKey', 'sshWorkspaceKey'),
  '../../../shared/bot-policy': { botRunApprovalMode: () => 'ask' },
  '../../../shared/bot-tool-policy': { botUsesGuardedExecution: () => false, isRestrictedBot: () => false },
  './bot-vm-host': unused('getBotVmHost'),
  './bot-run-boundary': unused('assertBotLifecycleIdle', 'reserveBotVmRun'),
  './engine-runtime': unused('engineService'),
  '../../agent/engine/provider': { isEngineProvider: () => false },
  './thread-journal-crypto': { encodeJournalEvent: () => null, journalKey: () => '' },
  './thread-run-policy': { recordPreTurnCheckpoint: async () => {}, assertSshThreadTransportSupported: noop, assertIncognitoThreadTransportSupported: noop, ...unused('resolveThreadRunCwd') },
  './thread-run-execution': { createThreadRouteRunner: () => async () => {} },
  './thread-run-settlement': { settleThreadExecution: () => { settled++ } },
  '../../../shared/bot-reasoning': { botRunReasoningEffort: () => 'medium' },
}
const module = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => {
  if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
  return modules[id]
}, module, module.exports)

const aborters = new Map<string, AbortController>()
let persisted = 0
let released = 0
function replaceJobResult(result: { jobs: any[]; job: any }) {
  if (!result.job) throw new Error('Job cannot be changed from its current state.')
  store.jobs = result.jobs
  return result.job
}
const startThreadRun = module.exports.createThreadRunStarter({
  aborters,
  jobLeaseOwner: 'host-a',
  sshManager: { ensureConnected: async () => {} },
  emitToRenderer: noop,
  persistThreads: () => { persisted++ },
  claimJob: (ref: any) => {
    const queued = jobs.enqueueJob(store.jobs, ref)
    return replaceJobResult(jobs.claimJobLease(queued.jobs, queued.job.id, 'host-a'))
  },
  patchJob: (job: any, patch: any) => job && replaceJobResult(jobs.updateJob(store.jobs, job.id, patch)),
  replaceJobResult,
  effectiveContextLimit: () => 100_000,
  workspaceMutationGuard: { assertThreadStartAllowed: noop, reserveStart: () => ({ release: () => { released++ }, addWorkspaceKeys: noop }) },
}, { addThreadNotice: noop, applyEventToThread: noop, maybeAutoTitle: noop })

// A saved job is resumed while another host still holds its lease, so the claim fails after the turn was added.
const queued = jobs.enqueueJob([], { kind: 'thread', owner: thread.id, threadId: thread.id, currentThreadId: thread.id })
store.jobs = jobs.claimJobLease(queued.jobs, queued.job.id, 'host-b').jobs
await assert.rejects(() => startThreadRun({ threadId: thread.id, userText: 'Synthetic request' }, queued.job), /Job cannot be changed/)
assert.equal(aborters.has(thread.id), false)
assert.equal(released, 1, 'the workspace reservation is released')
assert.notEqual(thread.status, 'running', 'a failed start does not leave the thread running with no run to stop')
assert.equal(thread.status, 'error')
assert.ok(persisted > 0, 'the settled status is saved')
assert.equal(settled, 0)

// With the lease free again, the same thread starts normally and stays running while its run is in flight.
store.jobs = []
await startThreadRun({ threadId: thread.id, userText: 'Synthetic retry' })
assert.equal(thread.status, 'running')
assert.equal(aborters.has(thread.id), true)
assert.equal(settled, 1)
console.log('PASS thread-run-start: a start whose job claim fails does not leave the thread running')
