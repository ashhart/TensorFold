// Run: node electron/main/host/automations.catch-up-cancel.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as scheduler from '../../agent/automation-scheduler'
import * as runSettlement from '../../agent/run-settlement'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./automations.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const unused = (...names: string[]) => Object.fromEntries(names.map(name => [name, () => { throw new Error(`unexpected call to ${name}`) }]))

async function catchUp(interrupt: (runtime: any, automation: any, store: any) => void) {
  const store: any = {
    settings: { providers: [], activeProviderId: null, activeModel: null, agentPresets: [], reasoningEffort: 'medium', uiPreferences: {} },
    automations: [], jobs: [], missions: [], rooms: [], connectorEvents: [],
  }
  const claimed: string[] = []
  let release!: () => void
  const firstRunHeld = new Promise<void>(resolve => { release = resolve })
  const modules: Record<string, unknown> = {
    './automation-definition': { mkAutomation: (p: unknown) => p, computeNextRun: () => Date.now() + 60_000 },
    './automation-completion': {
      evaluateRunCompletion: async () => { if (claimed.length === 1) await firstRunHeld; return { verdict: 'done', reason: 'Synthetic.' } },
    },
    './automation-delivery': { deliverAutomationResult: async () => {} },
    '../../../shared/bot-policy': unused('captureBotConfig'),
    '../../agent/response-language': unused('selectedResponseLocale'),
    '../../agent/compaction': unused('estimateTokens'),
    './personal-routine-context': { assertRoutineSources() {}, personalRoutinePrompt: () => 'Synthetic digest.', routineSourceRevision: () => 'r1' },
    'node:crypto': { randomUUID },
    '../../agent/automation-scheduler': scheduler,
    '../../agent/loop': unused('runAgent'),
    '../../agent/openai': unused('streamChat'),
    '../../agent/prompt-style': unused('ensureTensorFoldStudioStylePrompt'),
    '../../agent/run-settlement': runSettlement,
    '../../agent/provider-accounts': unused('resolveProviderModel'),
    '../../agent/host-digest': { buildHostDigest: () => 'Synthetic digest output.' },
    '../../agent/security': unused('assertProviderEndpoint', 'auditPreview'),
    '../state': { store },
    './engine-runtime': unused('engineService'),
    '../../agent/engine/provider': unused('isEngineProvider'),
    './audit': unused('auditEvent', 'requireSecurityRole'),
    './ipc': unused('handle'),
    './persistence': { persistAutomations() {} },
    './workspace': unused('resolveWorkspaceCwd'),
    './automation-patch-policy': unused('sanitizeAutomationCreateInput', 'sanitizeAutomationUpdatePatch', 'validateAutomationProviderRoute'),
    './provider-runtime': {
      selectedProviderAccountId: () => null,
      ...unused('modelRouteAccountLabel', 'modelRouteAutoFailoverEnabled', 'modelRouteResetPolicy', 'rememberModelRouteHistory', 'routeHandoffPreview', 'runtimeProviderWithFreshModels'),
      modelRouter: {},
    },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
    return modules[id]
  }, module, module.exports)
  const runtime = module.exports.createAutomationRuntime({
    threadJobHeartbeatMs: 30_000,
    claimJob: (ref: { automationId: string }) => { claimed.push(ref.automationId); return { id: `job-${claimed.length}` } },
    patchJob: (job: unknown) => job, heartbeatJob: (job: unknown) => job, finishJob() {}, emitAutomation() {},
    effectiveContextLimit: () => 8_192, fullToolContext: () => ({}), applyEventToThread() {}, timelineErrorSince: () => null,
    timelineError: () => new Error('timeline error'), isHighRiskTool: () => false, rememberConnectorEvents() {},
  })
  const automation = {
    id: 'auto-catch-up', name: 'Synthetic catch-up', prompt: 'summarize', scheduleKind: 'interval', everyMinutes: 1, atHour: 9, atMinute: 0,
    providerId: null, providerAccountId: null, model: null, mode: 'digest', cwd: null, deliverTo: 'inbox', enabled: true,
    lastRunAt: Date.now() - 190_000, nextRunAt: null, lastStatus: null, runs: [], misfire: 'run_each', createdAt: 1, updatedAt: 1,
  }
  store.automations = [automation]
  const tick: { current?: () => void } = {}
  const realSetInterval = globalThis.setInterval
  globalThis.setInterval = ((fn: () => void) => { tick.current = fn; return { unref() {} } }) as unknown as typeof setInterval
  try { runtime.startScheduler() } finally { globalThis.setInterval = realSetInterval }
  assert.ok(tick.current, 'startScheduler registers the tick interval')
  tick.current()
  assert.deepEqual(claimed, ['auto-catch-up'], 'the first catch-up run starts at once')
  interrupt(runtime, automation, store)
  release()
  for (let i = 0; i < 50; i++) await new Promise(resolve => setImmediate(resolve))
  return { claimed: claimed.length, runs: automation.runs as Array<{ status: string }> }
}

const uninterrupted = await catchUp(() => {})
assert.equal(uninterrupted.claimed, 3, 'an uninterrupted run_each batch still runs every missed fire')
assert.ok(uninterrupted.runs.every(run => run.status === 'ok'))

const cancelled = await catchUp(runtime => runtime.abort('auto-catch-up'))
assert.equal(cancelled.claimed, 1, 'cancelling the running automation stops the rest of its catch-up batch')
assert.equal(cancelled.runs[0].status, 'error')

const deleted = await catchUp((runtime, automation, store) => {
  runtime.abort(automation.id)
  store.automations = store.automations.filter((item: { id: string }) => item.id !== automation.id)
})
assert.equal(deleted.claimed, 1, 'a deleted automation runs no further catch-up runs')

const disabled = await catchUp((_runtime, automation) => { automation.enabled = false })
assert.equal(disabled.claimed, 1, 'a disabled automation runs no further catch-up runs')

const purged = await catchUp(runtime => runtime.abortAll())
assert.equal(purged.claimed, 1, 'aborting every automation also stops pending catch-up runs')

console.log('PASS automations: a run_each catch-up batch stops once cancelled, deleted or disabled')
