import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import * as memoryHarvest from '../../agent/memory-harvest'
import * as projectMemory from '../../agent/project-memory'
import * as autoPolicy from './project-memory-auto-policy'
import * as memoryPolicy from '../../../shared/thread-memory-policy'

const code = ts.transpileModule(readFileSync(new URL('./thread-run-execution.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const store: any = { settings: { providers: [], agentPresets: [] }, projects: [], tickets: [], threads: [], projectMemory: [], projectMemoryCandidates: [] }
let runDeps: any
const stub = new Proxy({}, { get: (_target, key) => key === '__esModule' ? false : () => undefined })
const modules: Record<string, unknown> = {
  '../../agent/memory-harvest': memoryHarvest, '../../agent/project-memory': projectMemory, './project-memory-auto-policy': autoPolicy,
  '../../../shared/thread-memory-policy': memoryPolicy, '../state': { store }, './persistence': { persistProjectMemoryCandidates: () => {} },
  '../../agent/bot-tool-scope': { scopeBotToolContext: (_bot: unknown, context: unknown) => context },
  '../../agent/loop': { runAgent: async (deps: unknown) => { runDeps = deps } },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? stub, loaded, loaded.exports)

const known = 'We always use pnpm for synthetic installs.', pending = 'I always prefer synthetic lavender examples.', fresh = 'Going forward we use tabs in synthetic files.'
const policy = { useExisting: true, contribute: true }
const thread: any = { id: 'synthetic-thread', title: 'Synthetic', kind: 'chat', projectId: 'synthetic-project', cwd: '', providerId: null, model: 'synthetic', status: 'idle', createdAt: 1, updatedAt: 1,
  memoryPolicy: policy, apiMessages: [], timeline: [known, pending, fresh].map((text, index) => ({ id: `u${index}`, kind: 'user', memorySource: 'user', text })) }
store.threads = [thread]
store.projectMemory = [{ id: 'kept', projectId: 'synthetic-project', text: known, sourceType: 'user', createdAt: 1, updatedAt: 1 }]
store.projectMemoryCandidates = [projectMemory.createProjectMemoryCandidate({ projectId: 'synthetic-project', text: pending, sourceType: 'agent', sourceThreadId: thread.id, sourceTurn: 2 })]
const runner = loaded.exports.createThreadRouteRunner({
  deps: { aborters: new Map(), threadJobHeartbeatMs: 1000, emitToRenderer() {}, persistThreads() {}, fullToolContext: () => ({}), approvalResolver: () => async () => 'deny', isHighRiskTool: () => false, heartbeatJob() {}, renderProjectMemoryBucket: () => '', effectiveContextLimit: () => 0 },
  support: { drainThreadCues: () => [], waitForThreadCue: async () => null, timelineErrorSince: () => null, timelineError: () => new Error('synthetic') },
  thread, controller: new AbortController(), botVm: false, restrictedBot: false, workspace: null, memoryPolicy: policy, memoryRevision: 0, runId: 'run-1', runApprovalMode: 'suggest',
  runContract: { guardPolicy: { maxSteps: 3 } }, runMaxWallMs: 1000, localHelpersOnly: false, payload: { userText: 'continue' }, jobHandle: { get: () => null, set() {} },
  review: { viewedSkillNames: new Set(), provider: null, model: '' }, assertBotResearchOff() {}, emit() {},
})
await runner({ provider: { id: 'synthetic', models: ['synthetic'] }, providerAccountId: null, model: 'synthetic' })
runDeps.onMemoryHarvest([known, pending, fresh])
assert.deepEqual(store.projectMemoryCandidates.map((candidate: any) => candidate.text), [fresh, pending], 'compaction files only the fact that is neither kept nor pending')
runDeps.onMemoryHarvest([fresh])
assert.equal(store.projectMemoryCandidates.length, 2, 'a later compaction does not file the same fact again')
console.log('PASS thread run: compaction memory proposals skip facts already kept or pending, as the post-run proposal does')
