import assert from 'node:assert/strict'
import { readSessionThread, searchSessionThreads } from './session-recall'
import type { Thread } from './types'

const thread = (n: number): Thread => ({
  id: `t${n}`, title: `Alpha notes ${n}`, kind: 'task', projectId: 'p1', cwd: '/srv/repo', providerId: 'provider', model: 'model',
  createdAt: 1, updatedAt: 10 + n, status: 'idle', timeline: [],
  apiMessages: [1, 2, 3, 4].map((m) => ({ role: m % 2 ? 'user' as const : 'assistant' as const, content: `alpha message ${m}` })),
})
const threads = [0, 1, 2, 3, 4].map(thread)
const found = (limit: unknown) => searchSessionThreads(threads, { query: 'alpha', limit: limit as number }).matches.length
const read = (maxMessages: unknown) => readSessionThread(threads, { threadId: 't0', maxMessages: maxMessages as number })

assert.equal(found(undefined), 5)
for (const limit of [null, 0, '', -3]) assert.equal(found(limit), 5, `limit ${JSON.stringify(limit)} uses the default`)
assert.equal(found(2), 2)
assert.equal(found(99), 5)
for (const maxMessages of [undefined, null, 0]) {
  const result = read(maxMessages)
  assert.equal(result.omittedBefore, 0, `maxMessages ${JSON.stringify(maxMessages)} uses the default`)
  assert.deepEqual(result.messages.map((message) => message.content), ['alpha message 1', 'alpha message 2', 'alpha message 3', 'alpha message 4'])
}
assert.equal(read(1).omittedBefore, 3)
assert.equal(read(1).messages.length, 2)
console.log('session recall: a null or zero limit uses the default')
