import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./matrix.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const original = { id: 'matrix_test', label: 'Synthetic', baseUrl: 'https://matrix.example.invalid', token: 'old-fixture-token', allowPrivateNetwork: false }
const changes: Array<[string, (source: typeof original) => unknown[]]> = [
  ['token', (source) => [{ ...source, token: 'replacement-fixture-token' }]],
  ['homeserver', (source) => [{ ...source, baseUrl: 'https://other.example.invalid' }]],
  ['private-network opt-in', (source) => [{ ...source, allowPrivateNetwork: true }]],
  ['removal', () => []],
  ['nothing', (source) => [{ ...source, label: 'Renamed', updatedAt: 2 }]],
]
for (const [change, replace] of changes) {
  const handlers = new Map<string, Function>(), store: any = { settings: { matrix: { sources: [original] } } }
  let resolve!: (result: unknown) => void
  const pending = new Promise((done) => { resolve = done })
  const imports: Record<string, unknown> = { '../../../agent/matrix-connector': { verifyMatrixConnection: () => pending }, '../../state': { store }, '../audit': { requireSecurityRole: () => {} } }
  const loaded = { exports: {} as any }
  new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? {}, loaded, loaded.exports)
  loaded.exports.registerMatrixIpc({ handle: (name: string, action: Function) => handlers.set(name, action), spine: {} })
  const checking = handlers.get('matrix:verify')!({}, { id: original.id })
  store.settings.matrix.sources = replace(original)
  resolve({ ok: true, userId: '@old:example.invalid' })
  if (change === 'nothing') assert.deepEqual(await checking, { ok: true, userId: '@old:example.invalid' }, 'an unchanged connection keeps its result')
  else await assert.rejects(() => checking, /credentials changed/, `a late result is refused after a ${change} change`)
}
console.log('PASS Matrix host verification refuses late results after the token, homeserver or network opt-in changes')
