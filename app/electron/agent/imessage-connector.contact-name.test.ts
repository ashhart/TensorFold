import assert from 'node:assert/strict'
import childProcess from 'node:child_process'
import { syncBuiltinESMExports } from 'node:module'
import { promisify } from 'node:util'

const rows = [
  { ROWID: 3, handle: '+15551234567', is_from_me: 0, text: 'See you at noon', date: 1, chat_identifier: '+15551234567', display_name: '' },
  { ROWID: 2, handle: '+15551234567', is_from_me: 1, text: 'Lunch?', date: 1, chat_identifier: '+15551234567', display_name: '' },
  { ROWID: 1, handle: 'sam@example.com', is_from_me: 0, text: 'Pushed the fix', date: 1, chat_identifier: 'chat493', display_name: 'Release crew' },
  { ROWID: 0, handle: 'lee@example.com', is_from_me: 0, text: 'Hi all', date: 1, chat_identifier: 'chat777', display_name: '' },
]
const contacts: Record<string, string> = { '+15551234567': 'Maya Chen', 'sam@example.com': 'Sam Ortiz', 'lee@example.com': 'Lee Park' }
const fakeExecFile = Object.assign(() => { throw new Error('callback form unused') }, {
  [promisify.custom]: async (cmd: string, args: string[]) => {
    if (cmd === 'sqlite3') return { stdout: JSON.stringify(rows), stderr: '' }
    const handles = [...args.join(' ').matchAll(/\\"([^\\"]+)\\"/g)].map((m) => m[1]).filter((h) => h in contacts)
    return { stdout: handles.map((h) => contacts[h]).join('\n'), stderr: '' }
  },
})
Object.assign(childProcess, { execFile: fakeExecFile })
syncBuiltinESMExports()
Object.defineProperty(process, 'platform', { value: 'darwin' })

const { scanIMessageMessages } = await import('./imessage-connector')
const items = await scanIMessageMessages({ maxMessages: 25 } as Parameters<typeof scanIMessageMessages>[0])
const byId = new Map(items.map((m) => [m.id, m]))
assert.equal(byId.get('3')?.chatName, 'Maya Chen', 'a 1:1 chat shows the contact name, not the phone number')
assert.equal(byId.get('2')?.chatName, 'Maya Chen', 'your own messages in that chat carry the same name')
assert.equal(byId.get('3')?.chatId, '+15551234567', 'the chat id used for replies and the allowlist is unchanged')
assert.equal(byId.get('1')?.chatName, 'Release crew', 'a named group keeps its name')
assert.equal(byId.get('0')?.chatName, 'chat777', 'an unnamed group is not renamed after one sender')
console.log('imessage-connector 1:1 contact names: ok')
