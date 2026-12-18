// Run: node electron/main/host/thread-run-settlement.failover-setup.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./thread-run-settlement.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

async function settle(endpointError: Error | null) {
  const provider = { id: 'synthetic-provider', name: 'Synthetic provider', kind: 'cloud', baseUrl: 'https://provider.example.invalid/v1', models: ['m'] }
  const store = { settings: { providers: [provider], reasoningEffort: 'medium' } }
  const errorItem: any = { id: 'error-1', kind: 'error', text: 'Rate limit reached for account-one.', createdAt: 1 }
  const thread: any = {
    id: 'thread-1', title: 'Synthetic thread', kind: 'chat', providerId: provider.id, providerAccountId: 'account-one', model: 'm',
    timeline: [errorItem], apiMessages: [], runRecovery: { runId: 'run-1', retry: 'safe', state: 'running' },
  }
  const rendererEvents: any[] = []
  const retries: string[] = []
  let settledOutcome = ''
  let settled!: () => void
  const done = new Promise<void>(resolve => { settled = resolve })
  const modules: Record<string, unknown> = {
    'node:crypto': { randomUUID },
    '../../../shared/thread-memory-policy': { canContributeThreadMemory: () => false },
    '../../agent/thread-journal': { compactThreadJournal: async () => {} },
    '../../agent/security': {
      assertProviderEndpointResolved: async (candidate: any) => { if (candidate.accountId === 'account-two' && endpointError) throw endpointError },
    },
    '../../agent/run-contract': {
      buildAgentRunReceipt: () => ({ id: 'receipt', verdict: 'ok', summary: 'Synthetic', needsReview: false, eventReceipts: [] }),
      buildEventReceipt: (receipt: unknown) => receipt,
    },
    '../../agent/engine/provider': { isEngineProvider: () => false },
    '../state': { store },
    './provider-runtime': {
      auditModelRetry: async () => {}, auditModelRoute: async () => {}, modelRouteAccountLabel: (_: unknown, id: string) => id,
      modelRouteAutoFailoverEnabled: () => true, modelRouteFailoverText: () => 'Synthetic failover.', modelRouteResetPolicy: () => 'stay',
      rememberProviderModels() {}, runtimeProviderWithFreshModels: async (base: any, accountId: string) => ({ ...base, accountId }),
      modelRouter: {
        routeAfterError: () => ({
          signal: { kind: 'rate_limit', resetAt: null },
          route: { selected: {}, selectedAccountId: 'account-two', audit: { reason: 'Synthetic limit.' } },
          audit: [],
        }),
      },
    },
    '../../../shared/bot-reasoning': { botRunReasoningEffort: () => undefined },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
    return modules[id]
  }, module, module.exports)
  const err = Object.assign(new Error(errorItem.text), { timelineItemId: errorItem.id })
  module.exports.settleThreadExecution(Promise.reject(err), {
    deps: {
      aborters: new Map(), sshManager: {}, emitToRenderer: (event: unknown) => rendererEvents.push(event), persistThreads() {},
      patchJob: (job: object, patch: object) => ({ ...job, ...patch }), effectiveContextLimit: () => 8192,
      settleThreadRunJob: (_job: unknown, _thread: unknown, outcome: string) => { settledOutcome = outcome; settled() },
    },
    support: {
      addThreadNotice() {}, markUndrainedCues() {}, injectThreadRouteHandoff() {}, availableModelsFromProviderError: () => [],
      compactThreadJournalTail: async () => {}, reviewViewedSkills() {}, proposePostRunMemory() {}, maybeAutoTitle() {},
      timelineErrorSince: (t: any, start: number) => t.timeline.slice(start).find((item: any) => item.kind === 'error' && item.text?.trim()) ?? null,
      markRouteErrorRecovered: (t: any, e: any, _runId: string, text: string) => {
        const item = t.timeline.find((candidate: any) => candidate.id === e?.timelineItemId && candidate.kind === 'error')
        if (item) Object.assign(item, { kind: 'notice', text })
      },
    },
    thread, controller: new AbortController(), runId: 'run-1', runTimelineStart: 0, workspace: null, runContract: {},
    memoryPolicy: {}, memoryRevision: 0, localHelpersOnly: true, payload: { userText: 'Synthetic request' },
    jobHandle: { get: () => ({ id: 'job-1' }), set() {} }, review: { viewedSkillNames: new Set() }, runLease: { release() {} },
    releaseBotVmRun() {}, baseProvider: provider, project: null, threadRouteRole: 'chat', emit() {},
    initialRoute: { provider, providerAccountId: 'account-one', model: 'm' },
    runWithRoute: async (route: any) => { retries.push(route.providerAccountId) },
  })
  await done
  return { thread, errorItem, rendererEvents, retries, settledOutcome }
}

const refused = await settle(new Error('Cloud provider host resolves to a private or non-public address; refusing to send credentials.'))
assert.deepEqual(refused.retries, [], 'no retry runs when the failover endpoint is refused')
assert.equal(refused.errorItem.kind, 'error', 'the run error is not relabelled as recovered')
assert.equal(refused.thread.status, 'error')
assert.equal(refused.settledOutcome, 'failed', 'a failover that never started settles the run as failed')
assert.equal(refused.thread.providerAccountId, 'account-one')
assert.ok(refused.rendererEvents.some(event => event.type === 'error' && /private or non-public/.test(event.message)))

const recovered = await settle(null)
assert.deepEqual(recovered.retries, ['account-two'])
assert.equal(recovered.errorItem.kind, 'notice')
assert.match(recovered.errorItem.text, /^Recovered provider limit on account-one for m; retrying on account-two\.$/)
assert.equal(recovered.thread.providerAccountId, 'account-two')
assert.equal(recovered.settledOutcome, 'completed')
console.log('PASS thread run settlement: a failover whose setup fails keeps the run error and settles as failed')
