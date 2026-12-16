// Run: node electron/main/host/thread-run-settlement.setup-error.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./thread-run-settlement.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const SSH_LOST = 'The SSH workspace disconnected during startup. Reconnect it before running the agent.'
interface Scenario { error: Error; timeline?: any[]; liveModels?: string[]; retry?: (route: any, model?: string) => Promise<void>; aborted?: boolean }

async function settle(scenario: Scenario) {
  const provider = { id: 'synthetic-provider', name: 'Synthetic provider', kind: 'cloud', baseUrl: 'https://provider.example.invalid/v1', models: ['m'] }
  const store = { settings: { providers: [provider], reasoningEffort: 'medium' } }
  const thread: any = {
    id: 'thread-1', title: 'Synthetic thread', kind: 'chat', providerId: provider.id, providerAccountId: null, model: 'm',
    timeline: [...scenario.timeline ?? []], apiMessages: [], runRecovery: { runId: 'run-1', retry: 'safe', state: 'running' },
  }
  const rendererEvents: any[] = []
  const memoryProposals: string[] = []
  let settledOutcome = ''
  let settled!: () => void
  const done = new Promise<void>(resolve => { settled = resolve })
  const modules: Record<string, unknown> = {
    'node:crypto': { randomUUID },
    '../../../shared/thread-memory-policy': { canContributeThreadMemory: () => false },
    '../../agent/thread-journal': { compactThreadJournal: async () => {} },
    '../../agent/security': { assertProviderEndpointResolved: async () => {} },
    '../../agent/run-contract': {
      buildAgentRunReceipt: () => ({ id: 'receipt', verdict: 'ok', summary: 'Synthetic', needsReview: false, eventReceipts: [] }),
      buildEventReceipt: (receipt: unknown) => receipt,
    },
    '../../agent/engine/provider': { isEngineProvider: () => false },
    '../state': { store },
    './provider-runtime': {
      auditModelRetry: async () => {}, auditModelRoute: async () => {}, modelRouteAccountLabel: (_: unknown, id: string) => id,
      modelRouteAutoFailoverEnabled: () => false, modelRouteFailoverText: () => 'Synthetic failover.', modelRouteResetPolicy: () => 'stay',
      rememberProviderModels() {}, runtimeProviderWithFreshModels: async (base: any) => base,
      modelRouter: { routeAfterError: () => ({ signal: null, route: { selected: null, selectedAccountId: null, audit: { reason: '' } }, audit: [] }) },
    },
    '../../../shared/bot-reasoning': { botRunReasoningEffort: () => undefined },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
    return modules[id]
  }, module, module.exports)
  const controller = new AbortController()
  if (scenario.aborted) controller.abort()
  module.exports.settleThreadExecution(Promise.reject(scenario.error), {
    deps: {
      aborters: new Map(), sshManager: {}, emitToRenderer: (event: unknown) => rendererEvents.push(event), persistThreads() {},
      patchJob: (job: object, patch: object) => ({ ...job, ...patch }), effectiveContextLimit: () => 8192,
      settleThreadRunJob: (_job: unknown, _thread: unknown, outcome: string) => { settledOutcome = outcome; settled() },
    },
    support: {
      addThreadNotice() {}, markUndrainedCues() {}, injectThreadRouteHandoff() {},
      availableModelsFromProviderError: () => scenario.liveModels ?? [],
      compactThreadJournalTail: async () => {}, reviewViewedSkills() {}, maybeAutoTitle() {},
      proposePostRunMemory: () => { memoryProposals.push(thread.id) },
      timelineErrorSince: (t: any, start: number) => t.timeline.slice(start).find((item: any) => item.kind === 'error' && item.text?.trim()) ?? null,
      markRouteErrorRecovered: (t: any, e: any, _runId: string, text: string) => {
        const item = t.timeline.find((candidate: any) => candidate.id === e?.timelineItemId && candidate.kind === 'error')
        if (item) Object.assign(item, { kind: 'notice', text })
      },
    },
    thread, controller, runId: 'run-1', runTimelineStart: 0, workspace: null, runContract: {},
    memoryPolicy: {}, memoryRevision: 0, localHelpersOnly: true, payload: { userText: 'Synthetic request' },
    jobHandle: { get: () => ({ id: 'job-1' }), set() {} }, review: { viewedSkillNames: new Set() }, runLease: { release() {} },
    releaseBotVmRun() {}, baseProvider: provider, project: null, threadRouteRole: 'chat',
    emit: (event: any) => { if (event.type === 'item_add') thread.timeline.push(event.item); rendererEvents.push(event) },
    initialRoute: { provider, providerAccountId: null, model: 'm' },
    runWithRoute: scenario.retry ?? (async () => { throw new Error('unexpected retry') }),
  })
  await done
  const errors = thread.timeline.filter((item: any) => item.kind === 'error').map((item: any) => item.text)
  return { thread, errors, rendererEvents, settledOutcome, memoryProposals }
}

const setup = await settle({ error: new Error(SSH_LOST) })
assert.equal(setup.settledOutcome, 'failed', 'a run whose route throws before the agent loop settles as failed')
assert.equal(setup.thread.status, 'error')
assert.deepEqual(setup.errors, [SSH_LOST], 'the setup failure is kept in the thread timeline')
assert.ok(setup.rendererEvents.some(event => event.type === 'error' && event.message === SSH_LOST))
assert.deepEqual(setup.memoryProposals, [], 'a failed run proposes no memory')

const rejected = { id: 'error-1', kind: 'error', text: 'Model "m" is not available.', createdAt: 1 }
const retried: string[] = []
const fallback = await settle({
  error: Object.assign(new Error(rejected.text), { timelineItemId: rejected.id }),
  timeline: [{ ...rejected }], liveModels: ['m', 'm2'],
  retry: async (_route, model) => { retried.push(String(model)); throw new Error(SSH_LOST) },
})
assert.deepEqual(retried, ['m2'])
assert.equal(fallback.settledOutcome, 'failed', 'a model retry that throws before the agent loop settles as failed')
assert.deepEqual(fallback.errors, [SSH_LOST])

const recorded = await settle({
  error: Object.assign(new Error('Synthetic provider error.'), { timelineItemId: 'error-2' }),
  timeline: [{ id: 'error-2', kind: 'error', text: 'Synthetic provider error.', createdAt: 1 }],
})
assert.equal(recorded.settledOutcome, 'failed')
assert.deepEqual(recorded.errors, ['Synthetic provider error.'], 'an error the agent loop already recorded is not added twice')

const cancelled = await settle({ error: new Error('Synthetic cancel.'), aborted: true })
assert.equal(cancelled.settledOutcome, 'paused', 'a cancelled run still settles as paused')
assert.deepEqual(cancelled.errors, [], 'a cancelled run gets no error item')
console.log('PASS thread run settlement: a run that fails before the agent loop settles as failed')
