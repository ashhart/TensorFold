import assert from 'node:assert/strict'
import type { Room, Thread } from '../types'
import type { TelegramRemoteTurnRequest, TelegramRemoteTurnResult } from '../../../shared/telegram-remote'
import { createTelegramRemoteService } from './service'
import type { RemoteTelegramSettings } from './policy'

function thread(id: string): Thread {
  return { id, title: `Chat ${id}`, kind: 'chat', status: 'idle', apiMessages: [], timeline: [], createdAt: 1, updatedAt: 1, cwd: '/synthetic', model: 'local-test', providerId: 'local' }
}

async function replyFor(text: string): Promise<string> {
  const settings: RemoteTelegramSettings = { enabled: true, polling: false, botToken: 'synthetic-token', allowedChatIds: '7', allowedUserIds: '7', lastUpdateId: null, lastPollAt: null, lastError: null,
    remote: { enabled: true, scope: 'selected', threadIds: ['one'], roomIds: [], revision: 1, sessions: [] } }
  const threads = [thread('one')]
  const rooms: Room[] = []
  const service = createTelegramRemoteService({ settings: () => settings, threads: () => threads, rooms: () => rooms, persist: async () => {},
    dispatchTurn: async (_request: TelegramRemoteTurnRequest): Promise<TelegramRemoteTurnResult> => ({ status: 'completed', text }), now: () => 1_000, timeoutMs: 1_000 })
  const update = { update_id: 1, message: { chat: { id: 7, type: 'private' }, from: { id: 7, is_bot: false }, text: 'long output' } }
  return (await service.ingest(update)).reply
}

const emoji = await replyFor('x'.repeat(3799) + '\u{1F600}'.repeat(600))
assert.match(emoji, /Reply shortened/)
assert.equal(emoji.split('\n\n')[0], 'x'.repeat(3799), 'a shortened reply must not end in half of a surrogate pair')

const even = await replyFor('x'.repeat(3798) + '\u{1F600}'.repeat(600))
assert.equal(even.split('\n\n')[0], 'x'.repeat(3798) + '\u{1F600}', 'a whole pair at the cut is kept')
console.log('telegram reply surrogate cut: ok')
