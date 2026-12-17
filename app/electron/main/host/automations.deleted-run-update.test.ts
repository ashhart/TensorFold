// Run: node electron/main/host/automations.deleted-run-update.test.ts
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

// The window and paired clients upsert every automation:update they receive, so a late one re-adds a deleted row.
async function runThenMaybeDelete(deleteWhileRunning: boolean) {
  const store: any = {
    settings: { providers: [], activeProviderId: null, activeModel: null, agentPresets: [], reasoningEffort: 'medium', uiPreferences: {} },
    automations: [], jobs: [], missions: [], rooms: [], connectorEvents: [],
  }
  const emitted: Array<{ id: string; lastStatus: string | null }> = []
  let persisted = 0
  let release!: () => void
  const completionHeld = new Promise<void>(resolve => { release = resolve })
  const modules: Record<string, unknown> = {
    './automation-definition': { mkAutomation: (p: unknown) => p, computeNextRun: () => Date.now() + 60_000 },
    './automation-completion': { evaluateRunCompletion: async () => { await completionHeld; return { verdict: 'done', reason: 'Synthetic.' } } },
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
    './persistence': { persistAutomations() { persisted++ } },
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
    claimJob: () => ({ id: 'job-1' }), patchJob: (job: unknown) => job, heartbeatJob: (job: unknown) => job, finishJob() {},
    emitAutomation: (a: { id: string; lastStatus: string | null }) => { emitted.push({ id: a.id, lastStatus: a.lastStatus }) },
    effectiveContextLimit: () => 8_192, fullToolContext: () => ({}), applyEventToThread() {}, timelineErrorSince: () => null,
    timelineError: () => new Error('timeline error'), isHighRiskTool: () => false, rememberConnectorEvents() {},
  })
  const automation = {
    id: 'auto-delete', name: 'Synthetic digest', prompt: 'summarize', scheduleKind: 'manual', everyMinutes: 60, atHour: 9, atMinute: 0,
    providerId: null, providerAccountId: null, model: null, mode: 'digest', cwd: null, deliverTo: 'inbox', enabled: true,
    lastRunAt: null, nextRunAt: null, lastStatus: null, runs: [], misfire: 'coalesce', createdAt: 1, updatedAt: 1,
  }
  store.automations = [automation]
  const running = runtime.runAutomation(automation, { trigger: 'manual' })
  for (let i = 0; i < 5; i++) await new Promise(resolve => setImmediate(resolve))
  const atStart = { emitted: emitted.length, persisted }
  if (deleteWhileRunning) {
    runtime.abort(automation.id)
    store.automations = store.automations.filter((item: { id: string }) => item.id !== automation.id)
  }
  release()
  await running
  return { atStart, emitted, persisted, runs: automation.runs as Array<{ status: string }>, stored: store.automations.length }
}

// Deleted while the run is in flight (automations:delete aborts it and drops the record): nothing follows.
const deleted = await runThenMaybeDelete(true)
assert.equal(deleted.atStart.emitted, 1, 'the run published its start')
assert.equal(deleted.runs[0].status, 'error')
assert.equal(deleted.emitted.length, 1, 'no update follows the delete')
assert.equal(deleted.persisted, deleted.atStart.persisted)
assert.equal(deleted.stored, 0)

// Control: a run that is not deleted still publishes and saves its result.
const kept = await runThenMaybeDelete(false)
assert.equal(kept.runs[0].status, 'ok')
assert.deepEqual(kept.emitted.at(-1), { id: 'auto-delete', lastStatus: 'ok' })
assert.equal(kept.emitted.length, 2)
assert.equal(kept.persisted, kept.atStart.persisted + 1)

console.log('PASS automations: a run that ends after its automation was deleted does not publish it again')
