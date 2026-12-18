import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { assertTicketRelations } from './ticket-helpers'

const output = ts.transpileModule(readFileSync(new URL('./workspace-runtime-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const stub: any = new Proxy(function () {}, { get: (_target, key) => key === 'then' ? undefined : stub, apply: () => stub })
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)(() => stub, loaded, loaded.exports)

const answer = '{"epic":{"title":"Epic","body":"","tags":[]},"subtickets":[{"title":"First","body":"","tags":[]}]}'
const run = async (during: (store: any) => void) => {
  const handlers = new Map<string, Function>()
  const store: any = { projects: [{ id: 'project', name: 'Synthetic', cwd: '/synthetic-root' }], rooms: [], threads: [], tickets: [], settings: { defaultCwd: null } }
  let persisted = 0, serial = 0
  const ctx: Record<string, unknown> = {
    store, handle: (name: string, action: Function) => handlers.set(name, action), requireSecurityRole() {}, assertTicketRelations,
    ticketWorkOptionsWithProjectRoute: (_project: unknown, opts: unknown) => opts, resolveProjectProvider: () => ({ provider: { baseUrl: '', apiKey: '' }, model: 'synthetic' }),
    ensureTensorFoldStudioStylePrompt: (text: string) => text, parseJsonLoose: (text: string) => JSON.parse(text), persistTickets: () => { persisted++ },
    mkTicket: (projectId: string, fields: object) => ({ id: `ticket-${++serial}`, projectId, ...fields }),
    async *streamChat() { yield { type: 'content', text: answer.slice(0, 20) }; during(store); yield { type: 'content', text: answer.slice(20) } },
  }
  loaded.exports.createWorkspaceRuntimeIpc(new Proxy(ctx, { get: (target, key: string) => key in target ? target[key] : stub }))
  const result = await Promise.resolve().then(() => handlers.get('tickets:generate')!({}, { projectId: 'project', idea: 'Plan it.' }))
  return { result, store, persisted }
}

// A project archived (or removed) while the model answers gets no new tickets.
for (const during of [(store: any) => { store.projects[0].archivedAt = 1 }, (store: any) => { store.projects = [] }]) {
  let state: any
  await assert.rejects(() => run((store) => { state = store; during(store) }), /active project/)
  assert.deepEqual(state.tickets, [])
}

const { result, store, persisted } = await run(() => {})
assert.deepEqual(result.map((ticket: any) => ticket.title), ['Epic', 'First'])
assert.equal(store.tickets.length, 2)
assert.equal(persisted, 1)
console.log('PASS tickets:generate files no tickets into a project archived while the model answered')
