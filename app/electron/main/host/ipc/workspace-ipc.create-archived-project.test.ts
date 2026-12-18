import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import * as crypto from 'node:crypto'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./workspace-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true } }).outputText
const handlers = new Map<string, Function>(), published: string[] = []
const stub: any = new Proxy(function () {}, { get: (_target, key) => key === '__esModule' ? false : stub, apply: () => stub, construct: () => stub })
const provider = { id: 'synthetic-local', kind: 'local', models: ['synthetic'] }
const project = (id: string) => ({ id, name: 'Synthetic project', cwd: '/synthetic-root/project', memory: '', team: '', createdAt: 1, updatedAt: 1 } as Record<string, unknown>)
const store: any = { threads: [], projects: [project('project-a'), project('project-b')], settings: { providers: [provider], activeProviderId: provider.id, activeModel: 'synthetic', defaultCwd: '' }, win: null }
let release = () => {}, folderGate: Promise<void> = Promise.resolve(), saves = 0
const imports: Record<string, unknown> = {
  'node:crypto': crypto,
  '../../state': { store },
  '../ipc': { handle: (name: string, action: Function) => handlers.set(name, action) },
  '../audit': { requireSecurityRole() {}, auditEvent: async () => {} },
  '../workspace': { dirExists: async () => { await folderGate; return true } },
  '../persistence': { persistThreads() { saves++ } },
  '../provider-runtime': { resolveProjectProvider: () => ({ baseProvider: provider, providerAccountId: null, model: 'synthetic' }), selectedProviderAccountId: () => null },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? stub, loaded, loaded.exports)
loaded.exports.registerWorkspaceIpc({ remoteServer: { publish: ({ data }: any) => published.push(data.id) }, spine: () => null, aborters: new Map(), roomAborters: new Map(), abortMissionsForArchive() {}, stopLoopsForArchive: async () => {}, killProjectTerminals() {}, workspaceMutationGuard: { reserveStart: () => ({ release() {} }) }, emitToRenderer() {} })
const create = (projectId: string) => Promise.resolve().then(() => handlers.get('threads:create')!({}, { cwd: '/synthetic-root/project', projectId }))
const parked = () => { folderGate = new Promise<void>(resolve => { release = resolve }) }

parked()
const archived = create('project-a')
await new Promise(resolve => setImmediate(resolve))
store.projects[0].archivedAt = 5
release()
await assert.rejects(archived, /active project/)
parked()
const removed = create('project-b')
await new Promise(resolve => setImmediate(resolve))
store.projects.splice(1, 1)
release()
await assert.rejects(removed, /active project/)
assert.deepEqual(store.threads, [], 'no thread joins a project archived or removed during the folder check')
assert.equal(saves, 0); assert.deepEqual(published, [])
store.projects.push(project('project-c'))
folderGate = Promise.resolve()
const thread = await create('project-c')
assert.equal(thread.projectId, 'project-c'); assert.equal(store.threads.length, 1); assert.equal(saves, 1); assert.deepEqual(published, [thread.id])
console.log('PASS threads:create re-checks its project after the folder check')
