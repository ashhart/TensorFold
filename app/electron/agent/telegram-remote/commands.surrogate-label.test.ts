import assert from 'node:assert/strict'
import type { TelegramRemoteScope } from '../../../shared/telegram-remote'
import { listTelegramTargets } from './commands.ts'

const emoji = '\u{1F600}'
const scope = {
  threads: [{ id: 't1', title: `${'y'.repeat(98)}${emoji}tail` }],
  rooms: [{ id: 'r1', name: `${'x'.repeat(99)}${emoji}tail` }, { id: 'r2', name: 'Ops\nroom' }],
} as unknown as TelegramRemoteScope

// A label cut inside an emoji drops the lone high surrogate; one that fits whole keeps it.
assert.equal(listTelegramTargets('rooms', scope), `Allowed rooms:\n${'x'.repeat(99)} · r1\nOps room · r2`)
assert.equal(listTelegramTargets('chats', scope), `Allowed chats:\n${'y'.repeat(98)}${emoji} · t1`)
console.log('telegram-remote commands: target labels are never cut inside a surrogate pair')
