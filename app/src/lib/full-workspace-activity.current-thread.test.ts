import assert from 'node:assert/strict'
import { fullWorkspaceActivity } from './full-workspace-activity'

const thread = (id: string, status: string, updatedAt: number): any => ({ id, title: `${id} thread`, status, updatedAt, timeline: [] })
const state: any = { threads: [thread('impl', 'done', 2), thread('review', 'running', 3)], status: {}, approvals: {}, jobs: [], rooms: [], roomStatus: {}, automations: [] }

// A PR loop starts on its implementation thread and later points currentThreadId at the review thread.
state.jobs = [{ id: 'loop', kind: 'pr_loop', threadId: 'impl', currentThreadId: 'review', status: 'running', updatedAt: 4, pendingApprovals: [] }]
let rows = fullWorkspaceActivity(state)
assert.deepEqual(rows.map((row) => row.key), ['thread:review'], 'the finished implementation thread is not listed as working')
assert.deepEqual(rows[0].view, { name: 'thread', id: 'review' })

// A job waiting for approval sends the user to the thread it is running now, and counts once.
state.threads[1].status = 'idle'
state.jobs[0].status = 'waiting_approval'
rows = fullWorkspaceActivity(state)
assert.deepEqual(rows.map((row) => [row.key, row.state]), [['thread:review', 'Needs you']])
assert.equal(rows.filter((row) => row.needsYou).length, 1)

// Jobs that record only their original thread keep using it.
state.jobs = [{ id: 'plain', kind: 'thread', threadId: 'impl', status: 'running', updatedAt: 5, pendingApprovals: [] }]
assert.deepEqual(fullWorkspaceActivity(state).map((row) => row.key), ['thread:impl'])

console.log('full-workspace-activity: durable jobs follow their current thread')
