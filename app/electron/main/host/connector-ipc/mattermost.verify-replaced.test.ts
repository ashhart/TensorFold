import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./mattermost.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const original = { id: 'mattermost_test', label: 'Synthetic', baseUrl: 'https://chat.example.invalid', token: 'old-fixture-token', allowPrivateNetwork: false }
const changes: Array<[string, (source: typeof original) => unknown[]]> = [
  ['token', (source) => [{ ...source, token: 'replacement-fixture-token' }]],
  ['server URL', (source) => [{ ...source, baseUrl: 'https://other.example.invalid' }]],
  ['private-network opt-in', (source) => [{ ...source, allowPrivateNetwork: true }]],
  ['removal', () => []],
  ['nothing', (source) => [{ ...source, label: 'Renamed', updatedAt: 2 }]],
]
for (const [change, replace] of changes) {
  const handlers = new Map<string, Function>(), store: any = { settings: { mattermost: { sources: [original] } } }
  let resolve!: (result: unknown) => void
  const pending = new Promise((done) => { resolve = done })
  const imports: Record<string, unknown> = { '../../../agent/mattermost-connector': { verifyMattermostConnection: () => pending }, '../../state': { store }, '../audit': { requireSecurityRole: () => {} } }
  const loaded = { exports: {} as any }
  new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? {}, loaded, loaded.exports)
  loaded.exports.registerMattermostIpc({ handle: (name: string, action: Function) => handlers.set(name, action), spine: {} })
  const checking = handlers.get('mattermost:verify')!({}, { id: original.id })
  store.settings.mattermost.sources = replace(original)
  resolve({ ok: true, user: 'old-bot', userId: 'u1' })
  if (change === 'nothing') assert.deepEqual(await checking, { ok: true, user: 'old-bot', userId: 'u1' }, 'an unchanged connection keeps its result')
  else await assert.rejects(() => checking, /credentials changed/, `a late result is refused after a ${change} change`)
}
console.log('PASS Mattermost host verification refuses late results after the token, server URL or network opt-in changes')
