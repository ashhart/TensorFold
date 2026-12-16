import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./commands-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const handlers = new Map<string, Function>(), sent: unknown[] = []
const pending = { id: 'suggestion-a', kind: 'command', status: 'pending', name: 'synthetic', description: '', body: 'Synthetic prompt', createdAt: 1 }
const store: any = { suggestions: [pending], commands: [], skills: [], win: { webContents: { send: (_channel: string, value: unknown) => sent.push(value) } } }
let role = 'viewer', saves = 0
const imports: Record<string, unknown> = {
  '../state': { store },
  './audit': { requireSecurityRole: (required: string, action: string) => { if (role !== required) throw new Error(`Current TensorFold role "${role}" cannot ${action}; requires ${required}.`) } },
  './ipc': { handle: (name: string, action: Function) => handlers.set(name, action) },
  './persistence': { persistCommands() {}, persistSkills() {}, persistSuggestions() { saves++ } },
  '../../agent/suggestions': { acceptSuggestion() { throw new Error('not used') }, dismissSuggestion: (list: any[], id: string) => list.map(row => row.id === id ? { ...row, status: 'dismissed' } : row) },
  './public-config-policy': {},
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => { assert.ok(name in imports, `unexpected import ${name}`); return imports[name] }, loaded, loaded.exports)
loaded.exports.registerCommandsIpc()
const call = (channel: string, ...args: unknown[]) => Promise.resolve().then(() => handlers.get(channel)!({}, ...args))

assert.deepEqual(await call('suggestions:get'), [pending], 'a viewer may still read suggestions')
await assert.rejects(call('suggestions:accept', pending.id), /requires operator/)
await assert.rejects(call('suggestions:dismiss', pending.id), /requires operator/)
assert.equal(store.suggestions[0].status, 'pending', 'a viewer cannot decide a pending suggestion')
assert.equal(saves, 0); assert.equal(sent.length, 0)
role = 'operator'
await call('suggestions:dismiss', pending.id)
assert.equal(store.suggestions[0].status, 'dismissed'); assert.equal(saves, 1); assert.equal(sent.length, 1)
console.log('PASS suggestions:dismiss needs the operator role, like suggestions:accept')
