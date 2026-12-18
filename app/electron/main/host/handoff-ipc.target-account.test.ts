import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { store } from '../state'
import * as providerRuntime from './provider-runtime'
import * as providerAccounts from '../../agent/provider-accounts'
import * as turnCheckpoints from '../../agent/turn-checkpoints'
import type { Provider, ProviderAccountProfile, Thread } from '../../agent/types'

const output = ts.transpileModule(readFileSync(new URL('./handoff-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
let handoff!: Function
const imports: Record<string, unknown> = {
  '../../../shared/thread-memory-policy': { captureThreadMemoryPolicy: () => ({}), assertThreadMemoryTransport() {} },
  '../../../shared/google-workspace-privacy': { assertGoogleContextTransport() {} },
  'node:crypto': await import('node:crypto'),
  '../../../shared/provider-trust': { classifyProvider: () => 'external' },
  '../../agent/planning-guard': { latestPlanText: () => '', runPlanPrompt: () => '' },
  '../../agent/provider-accounts': providerAccounts,
  '../../agent/security': { auditPreview: String },
  '../../agent/incognito': { spineEligible: () => false },
  '../../agent/turn-checkpoints': turnCheckpoints,
  '../state': { store },
  './audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  './ipc': { handle: (_channel: string, action: Function) => { handoff = action } },
  './checkpoint-runtime': { threadTurnNumber: () => 1 },
  './thread-runtime': { assertSshThreadTransportSupported() {} },
  './provider-runtime': providerRuntime,
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => { assert.ok(name in imports, `unexpected import ${name}`); return imports[name] }, loaded, loaded.exports)
loaded.exports.registerThreadHandoffIpc({ spine: () => null, sendToRenderer() {}, remoteServer: { publish() {} }, persistThreads() {}, startThreadRun: async () => ({ runId: 'unused' }) })

const account = (id: string): ProviderAccountProfile => ({
  id, name: id, kind: 'api-key', enabled: true, apiKey: `${id}-key`, models: ['example-model'], createdAt: 1_700_000_000_000, updatedAt: 1_700_000_000_000,
})
const alpha: Provider = { id: 'alpha', name: 'Alpha', kind: 'cloud', transport: 'chat-completions', baseUrl: 'https://alpha.example.invalid/v1', apiKey: '', models: ['example-model'], accounts: [account('alpha-main')] }
const bravo: Provider = { id: 'bravo', name: 'Bravo', kind: 'cloud', transport: 'chat-completions', baseUrl: 'https://bravo.example.invalid/v1', apiKey: '', models: ['example-model'], accounts: [account('bravo-personal'), account('bravo-work')], defaultAccountId: 'bravo-work' }
const source = { id: 'source', title: 'Source', kind: 'chat', providerId: 'alpha', providerAccountId: 'alpha-main', model: 'example-model', apiMessages: [], timeline: [], createdAt: 1, updatedAt: 1, status: 'idle' } as unknown as Thread
const saved = { settings: store.settings, threads: store.threads, projects: store.projects }
try {
  store.settings = { ...saved.settings, providers: [alpha, bravo], activeProviderId: 'alpha', activeProviderAccountId: 'alpha-main', activeModel: 'example-model' }
  store.threads = [source]
  store.projects = []
  const target: Thread = await handoff({}, { threadId: source.id, toProviderId: 'bravo', autoStart: false })
  assert.equal(target.providerId, 'bravo')
  assert.equal(target.providerAccountId, 'bravo-work', 'the active provider\'s account does not turn into "no account" on another provider')
  store.settings = { ...store.settings, activeProviderId: 'bravo', activeProviderAccountId: 'bravo-personal' }
  store.threads = [{ ...source, id: 'source-2', providerId: 'alpha' }]
  const active: Thread = await handoff({}, { threadId: 'source-2', toProviderId: 'bravo', autoStart: false })
  assert.equal(active.providerAccountId, 'bravo-personal', 'a target that is the active provider keeps the selected account')
} finally {
  store.settings = saved.settings
  store.threads = saved.threads
  store.projects = saved.projects
}
console.log('PASS thread:handoff gives a non-active target provider its own default account')
