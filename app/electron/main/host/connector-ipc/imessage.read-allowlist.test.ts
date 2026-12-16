import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { isAllowedMessage } from '../../../agent/imessage-connector'

const output = ts.transpileModule(readFileSync(new URL('./imessage.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const handlers = new Map<string, Function>()
const rows: Record<string, any> = {
  '11': { id: '11', chatId: '+15551112222', handle: '+15551112222', text: 'allowed chat', isFromMe: false },
  '12': { id: '12', chatId: 'chat-other', handle: '+15553334444', text: 'other chat', isFromMe: false },
  '13': { id: '13', chatId: '', handle: '+15553334444', text: 'no chat row', isFromMe: false },
}
const store: any = { settings: { imessage: { enabled: true, allowedChatIds: '+15551112222' } }, connectorEvents: [], contacts: {} }
const imports: Record<string, unknown> = {
  '../../../agent/imessage-connector': { isAllowedMessage, readIMessageMessage: async (id: string) => rows[id] ?? null },
  '../connector-enrich': {}, '../../../store': {}, '../persistence': {}, '../../../agent/security': {}, '../ipc': {},
  '../audit': { requireSecurityRole() {}, auditEvent: async () => {} },
  '../../state': { store },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => { assert.ok(name in imports, `unexpected import ${name}`); return imports[name] }, loaded, loaded.exports)
loaded.exports.registerIMessageIpc({ handle: (name: string, action: Function) => handlers.set(name, action), spine: { rememberConnectorEvents() {} }, syncQueue: {} })
const read = (id: string) => handlers.get('imessage:read')!({}, id)

assert.equal((await read('11'))?.text, 'allowed chat')
assert.equal(await read('12'), null, 'a message from a chat outside allowedChatIds is not returned by id')
assert.equal(await read('13'), null, 'a message with no chat row is not returned unless its handle is allowed')
assert.equal(await read('99'), null)
store.settings.imessage.allowedChatIds = ''
assert.equal((await read('12'))?.text, 'other chat', 'an empty allowlist still reads any message')
console.log('PASS imessage:read applies the allowedChatIds allowlist like imessage:list and imessage:sync')
