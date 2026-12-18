import assert from 'node:assert/strict'
import { executeTool } from './tools'
import type { SubAgent, Thread } from './types'

const thread: Thread = {
  id: 'parent', title: 'Parent', kind: 'task', cwd: '/repo', providerId: 'provider', model: 'model',
  createdAt: 1, updatedAt: 1, status: 'running', apiMessages: [], timeline: [],
}
const received: Array<{ task: string; agent: string | null }> = []
const result = await executeTool('launch_subagents', {
  agent: 'security',
  tasks: ['  audit the upload handler  ', '   ', { task: 'review auth', agent: 'reviewer' }, { task: 'map callers' }],
}, {
  cwd: '/repo',
  currentThread: thread,
  launchSubAgent: async (input) => {
    received.push({ task: input.task, agent: input.agent ?? null })
    return { agent: { id: `sub-${received.length}`, name: input.task, status: 'succeeded' } as SubAgent, output: 'done' }
  },
})
assert.equal(result.ok, true)
assert.deepEqual(received, [
  { task: 'audit the upload handler', agent: 'security' },
  { task: 'review auth', agent: 'reviewer' },
  { task: 'map callers', agent: 'security' },
], 'string tasks take the batch agent preset, and a blank string task is not launched')
console.log('launch_subagents string tasks: batch agent preset applied, blank tasks skipped')
