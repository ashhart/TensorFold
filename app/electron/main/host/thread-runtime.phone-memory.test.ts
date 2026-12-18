import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import * as memoryHarvest from '../../agent/memory-harvest'
import * as projectMemory from '../../agent/project-memory'
import * as autoPolicy from './project-memory-auto-policy'
import * as memoryPolicy from '../../../shared/thread-memory-policy'

const code = ts.transpileModule(readFileSync(new URL('./thread-runtime.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const store: any = { threads: [], projectMemory: [], projectMemoryCandidates: [] }
let helpers: any, persisted = 0
const stub = new Proxy({}, { get: (_target, key) => key === '__esModule' ? false : () => () => {} })
const modules: Record<string, unknown> = {
  '../../agent/memory-harvest': memoryHarvest, '../../agent/project-memory': projectMemory, './project-memory-auto-policy': autoPolicy,
  '../../../shared/thread-memory-policy': memoryPolicy, '../state': { store }, './persistence': { persistProjectMemoryCandidates: () => { persisted++ }, persistSuggestions: () => {} },
  './thread-run-start': { createThreadRunStarter: (_deps: unknown, value: unknown) => { helpers = value; return async () => {} } },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? stub, loaded, loaded.exports)
loaded.exports.createThreadRuntime({ aborters: new Map(), pendingApprovalMeta: new Map(), emitToRenderer() {}, persistThreads() {}, workspaceMutationGuard: {} })

const policy = { useExisting: true, contribute: true }
const chat = (id: string, extra: Record<string, unknown>) => ({ id, title: 'Synthetic', kind: 'chat', projectId: 'synthetic-project', cwd: '', providerId: null, model: '', status: 'idle', createdAt: 1, updatedAt: 1,
  memoryPolicy: policy, apiMessages: [], timeline: [{ id: 'u', kind: 'user', memorySource: 'user', text: 'I always prefer lavenderwidget for synthetic demos.' }], ...extra })
const phone = chat('phone-chat', { phoneLocalOnly: true }), ordinary = chat('ordinary-chat', {})
store.threads = [phone, ordinary]
helpers.proposePostRunMemory(phone, policy, memoryPolicy.threadMemoryPolicyRevision(phone as any), new AbortController().signal)
assert.equal(store.projectMemoryCandidates.length, 0, 'a phone chat files no automatic project memory proposal')
assert.equal(persisted, 0)
helpers.proposePostRunMemory(ordinary, policy, memoryPolicy.threadMemoryPolicyRevision(ordinary as any), new AbortController().signal)
assert.equal(store.projectMemoryCandidates.length, 1, 'an ordinary project chat still gets its proposal')
assert.equal(store.projectMemoryCandidates[0].sourceThreadId, 'ordinary-chat')
console.log('PASS thread runtime: phone chats file no post-run memory proposals, as compaction already skips them')
