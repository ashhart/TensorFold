import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { store } from '../../state'
import * as providerRuntime from '../provider-runtime'
import * as providerAccounts from '../../../agent/provider-accounts'
import type { Provider, ProviderAccountProfile, Thread } from '../../../agent/types'

const output = ts.transpileModule(readFileSync(new URL('./session-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const handlers = new Map<string, Function>()
const imports: Record<string, unknown> = {
  'node:crypto': await import('node:crypto'),
  'node:fs': await import('node:fs'),
  '../../../agent/provider-accounts': providerAccounts,
  '../../../agent/session-import': { scanImportableSessions: async () => [] },
  '../../../agent/security': { auditPreview: String },
  '../../state': { store },
  '../audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  '../workspace': { dirExists: async () => false },
  '../ipc': { handle: (channel: string, action: Function) => { handlers.set(channel, action) } },
  '../persistence': { persistThreads() {} },
  '../provider-runtime': providerRuntime,
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => { assert.ok(name in imports, `unexpected import ${name}`); return imports[name] }, loaded, loaded.exports)
loaded.exports.registerSessionIpc({ spine: () => null, remoteServer: { publish() {} } })
const importSession = handlers.get('sessions:import')!

const account = (id: string, extra: Partial<ProviderAccountProfile> = {}): ProviderAccountProfile => ({
  id, name: id, kind: 'subscription', enabled: true, models: ['example-model'], createdAt: 1_700_000_000_000, updatedAt: 1_700_000_000_000, ...extra,
})
const api: Provider = { id: 'api', name: 'API', kind: 'cloud', transport: 'chat-completions', baseUrl: 'https://api.example.invalid/v1', apiKey: '', models: ['example-model'], accounts: [account('api-main', { kind: 'api-key', apiKey: 'api-main-key' })] }
const cli: Provider = { id: 'claude', name: 'Claude CLI', kind: 'local', transport: 'claude-cli', auth: 'claude-oauth', baseUrl: '', apiKey: '', models: ['example-model'], accounts: [account('cli-personal', { cliHome: '/synthetic-root/personal' }), account('cli-work', { cliHome: '/synthetic-root/work' })], defaultAccountId: 'cli-work' }
const saved = { settings: store.settings, threads: store.threads }
try {
  store.settings = { ...saved.settings, providers: [api, cli], activeProviderId: 'api', activeProviderAccountId: 'api-main', activeModel: 'example-model' }
  store.threads = []
  const imported: Thread = await importSession({}, { sessionId: 'synthetic-session-1', source: 'claude' })
  assert.equal(imported.providerId, 'claude')
  assert.equal(imported.providerAccountId, 'cli-work', 'the active API account does not turn into "no account" on the CLI provider')
  store.settings = { ...store.settings, activeProviderId: 'claude', activeProviderAccountId: 'cli-personal' }
  const active: Thread = await importSession({}, { sessionId: 'synthetic-session-2', source: 'claude' })
  assert.equal(active.providerAccountId, 'cli-personal', 'an importing provider that is active keeps the selected account')
} finally {
  store.settings = saved.settings
  store.threads = saved.threads
}
console.log('PASS sessions:import gives a non-active CLI provider its own default account')
