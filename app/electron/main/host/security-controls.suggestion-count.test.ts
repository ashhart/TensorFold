import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(new URL('./security-controls.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const collections = ['artifacts', 'threads', 'projects', 'rooms', 'tickets', 'automations', 'connectorEvents', 'missions', 'jobs', 'subAgents', 'botSessions', 'projectMemory', 'projectMemoryCandidates', 'incidents', 'cliSessions']
const store: any = Object.fromEntries(collections.map((name) => [name, []]))
store.contacts = { records: {} }
store.suggestions = [{ id: 'suggestion-1', title: 'Synthetic learned command' }, { id: 'suggestion-2', title: 'Synthetic learned skill' }]
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => (id === '../state' ? { store } : {}), loaded, loaded.exports)

// Purge wipes learned suggestions, so the confirmation total and the purge receipt must count them.
const counts = loaded.exports.localMemoryCounts()
assert.equal(counts.suggestions, 2, 'learned skill and command suggestions are counted')
assert.equal(Object.values(counts).reduce((sum: number, value) => sum + Number(value), 0), 2, 'the purge total includes them')
assert.equal(counts.threads, 0)
console.log('PASS localMemoryCounts counts the learned suggestions that a purge removes')
