import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./imessage.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const handlers = new Map<string, Function>()
const cursor = { rowId: 40, date: 400 }
const store: any = {
  settings: { imessage: { enabled: true, allowedChatIds: '', lastSyncAt: 100, lastError: null, cursor } },
  connectorEvents: [], contacts: {},
}
let sync: () => Promise<any> = async () => { throw new Error('unset') }
const saved: any[] = []
const remembered: any[] = []
const imports: Record<string, unknown> = {
  '../../../agent/imessage-connector': { imessageEventDedupKey: (event: any) => String(event.id), syncIMessageConnector: () => sync() },
  '../connector-enrich': { enrichContacts: (directory: any, events: any[]) => ({ directory, events }) },
  '../../../store': { saveSettings: async (settings: any) => { saved.push(settings.imessage) } },
  '../persistence': { persistContacts() {} },
  '../../../agent/security': {}, '../ipc': {},
  '../audit': { requireSecurityRole() {}, auditEvent: async () => {} },
  '../../state': { store },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => { assert.ok(name in imports, `unexpected import ${name}`); return imports[name] }, loaded, loaded.exports)
loaded.exports.registerIMessageIpc({
  handle: (name: string, action: Function) => handlers.set(name, action),
  spine: { rememberConnectorEvents: (events: any[]) => { remembered.push(...events) } },
  syncQueue: { run: (_key: string, task: () => Promise<any>) => task() },
})
const runSync = () => handlers.get('imessage:sync')!({})

sync = async () => { throw new Error('Synthetic chat.db is locked') }
await assert.rejects(runSync(), /Synthetic chat\.db is locked/, 'a failed sync rejects, so the Sync button and the Assistant report it')
assert.equal(store.settings.imessage.lastError, 'Synthetic chat.db is locked')
assert.equal(saved.at(-1).lastError, 'Synthetic chat.db is locked', 'the failure is still saved on the connector')
assert.equal(store.settings.imessage.lastSyncAt, 100, 'a failed sync does not move lastSyncAt')
assert.deepEqual(store.settings.imessage.cursor, cursor, 'a failed sync keeps the incremental cursor')
assert.equal(remembered.length, 0)

const event = { id: 'im-1', connectorId: 'imessage', direction: 'inbound', actor: 'Sam', payload: { handle: 'sam' } }
sync = async () => ({ events: [event], messages: 1, syncedAt: 200, cursor: { rowId: 41, date: 410 } })
const result = await runSync()
assert.equal(result.messages, 1)
assert.deepEqual(result.events, [event])
assert.equal(store.settings.imessage.lastError, null, 'a later good sync clears the saved error')
assert.equal(store.settings.imessage.lastSyncAt, 200)
assert.deepEqual(store.settings.imessage.cursor, { rowId: 41, date: 410 })
assert.deepEqual(remembered, [event])
console.log('PASS imessage:sync rejects a failed sync instead of reporting 0 messages synced')
