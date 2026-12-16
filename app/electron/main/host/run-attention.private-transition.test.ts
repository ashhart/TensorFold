// Run: jiti electron/main/host/run-attention.private-transition.test.ts
import assert from 'node:assert/strict'
import { createRunAttention, type AttentionNotice } from './run-attention'
import type { AgentEvent } from '../../agent/types'

const notices: AttentionNotice[] = []
const badges: string[] = []
const privateThreads = new Set<string>()
const titles: Record<string, string> = { t1: 'Fix login', t2: 'Rotate keys', t3: 'Draft notes' }
const attention = createRunAttention({
  isIncognito: (id) => privateThreads.has(id) || !(id in titles),
  enabled: () => true,
  completionSoundEnabled: () => false,
  focused: () => false,
  supported: () => true,
  threadTitle: (id) => titles[id],
  playCompletionSound: () => {},
  notify: (notice) => notices.push(notice),
  setBadge: (text) => badges.push(text),
})
const ev = (event: Record<string, unknown>) => attention.observe({ runId: 'r1', ...event } as AgentEvent)

attention.approvalPending({ threadId: 't2', tool: 'run_command' })
assert.deepEqual(badges, ['1'])
privateThreads.add('t2')
ev({ threadId: 't1', type: 'status', status: 'running' })
assert.equal(attention.needsYouCount(), 0, 'a waiting thread that became local-only no longer counts once its events stop')
assert.deepEqual(badges, ['1', ''])

ev({ threadId: 't3', runId: 'r3', type: 'item_update', itemId: 'q', patch: { question: { id: 'q3', state: 'pending' } } })
assert.equal(attention.needsYouCount(), 1)
delete titles.t3
attention.approvalPending({ threadId: 't1', tool: 'write_file' })
assert.equal(attention.needsYouCount(), 1, 'a deleted waiting thread is dropped before the next one is counted')
assert.deepEqual(badges, ['1', '', '1', '', '1'])

ev({ threadId: 't2', type: 'done' })
assert.equal(notices.filter((notice) => notice.threadId === 't2').length, 1, 'a private thread still gets no new notice')
ev({ threadId: 't1', type: 'done' })
assert.equal(attention.needsYouCount(), 0)
assert.equal(badges.at(-1), '')
console.log('PASS run attention: threads that turn private or are deleted while waiting leave the dock badge')
