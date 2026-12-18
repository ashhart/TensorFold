import assert from 'node:assert/strict'
import { combineItemsByThread } from './conversation'

const thread = 'imessage:+447700900502'
const items: Array<{ id: string; threadKey?: string; count?: number; priority: string; action: string }> = [
  { id: 'm2', threadKey: thread, priority: 'watch', action: 'Summarize' },
  { id: 'draft', threadKey: thread, priority: 'urgent', action: 'Review' },
  { id: 'm1', threadKey: thread, priority: 'watch', action: 'Summarize' },
  { id: 'e1', threadKey: 'email:42', priority: 'watch', action: 'Summarize' },
]
const rows = combineItemsByThread(items)
assert.deepEqual(rows.map((row) => row.id), [thread, 'draft', 'email:42'], 'A reply awaiting approval keeps its own row after a newer message')
assert.equal(rows[0].count, 2, 'the two ordinary messages still fold into one conversation row')
assert.deepEqual([rows[1].priority, rows[1].action, rows[1].threadKey], ['urgent', 'Review', thread], 'the approval row is unchanged')
assert.equal(rows.filter((row) => row.priority === 'urgent').length, 1, 'the urgent count includes the approval')
const approvals = combineItemsByThread([{ id: 'a2', threadKey: thread, action: 'Review' }, { id: 'a1', threadKey: thread, action: 'Review' }])
assert.deepEqual(approvals.map((row) => row.id), ['a2', 'a1'], 'two approvals in one conversation stay separate decisions')
console.log('PASS approvals keep their own Assistant rows; ordinary messages still combine per conversation')
