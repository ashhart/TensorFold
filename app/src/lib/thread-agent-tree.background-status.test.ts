import assert from 'node:assert/strict'
import { buildThreadAgentTree } from './thread-agent-tree'
import type { Thread } from './types'

type Item = Thread['timeline'][number]

function tree(items: Item[]) {
  return buildThreadAgentTree({ id: 'thread-1', title: 'Background work', status: 'idle', timeline: items })
}

const launchArgs = { task: 'Audit the cache', name: 'Cache scout', agentId: 'sa-1', subAgentId: 'sa-1', status: 'running' }

function launched(patch: Record<string, unknown>): Item {
  return {
    id: 'launch-1',
    kind: 'tool',
    tool: 'launch_subagent',
    title: 'Cache scout',
    createdAt: 2,
    args: launchArgs,
    subAgentId: 'sa-1',
    subAgent: { id: 'sa-1', status: 'running' },
    status: 'running',
    state: 'ok',
    output: 'Started in the background.',
    ...patch,
  } as unknown as Item
}

// While the background agent works, its launch snapshot and its own status agree: running.
{
  const root = tree([launched({})])
  assert.equal(root.children[0].status, 'running')
  assert.equal(root.status, 'running')
}

// The host patches status, subAgent and meta when the agent finishes; args keep the launch-time "running".
{
  const done = { status: 'succeeded', subAgent: { id: 'sa-1', status: 'succeeded' }, meta: 'background sub-agent succeeded' }
  const root = tree([launched(done)])
  assert.equal(root.children[0].status, 'succeeded')
  assert.equal(root.status, 'succeeded')
}

// A finished background agent that was cancelled or failed reports that outcome, not the launch snapshot.
{
  const cancelled = { status: 'cancelled', subAgent: { id: 'sa-1', status: 'cancelled' }, state: 'error', meta: 'background sub-agent cancelled' }
  assert.equal(tree([launched(cancelled)]).children[0].status, 'cancelled')
  const failed = { status: 'failed', subAgent: { id: 'sa-1', status: 'failed' }, state: 'error', meta: 'background sub-agent failed' }
  assert.equal(tree([launched(failed)]).children[0].status, 'failed')
}

// Rows without an item-level status still read the status recorded in their args.
{
  const legacy = launched({ status: undefined, subAgent: undefined, args: { ...launchArgs, status: 'queued' } })
  assert.equal(tree([legacy]).children[0].status, 'queued')
}

console.log('thread-agent-tree background status: ok')
