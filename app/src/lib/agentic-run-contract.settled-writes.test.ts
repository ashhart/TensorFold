import assert from 'node:assert/strict'
import { buildAgenticRunContract } from './agentic-run-contract'
import type { Thread } from './types'

const now = 1_700_000_000_000
type Item = Thread['timeline'][number]

function contractFor(items: Item[]) {
  const thread: Thread = {
    id: 'thread-1',
    title: 'Fix the parser',
    kind: 'task',
    projectId: 'project-1',
    cwd: '/repo',
    providerId: null,
    model: null,
    createdAt: now,
    updatedAt: now + 10,
    status: 'idle',
    apiMessages: [],
    timeline: [{ id: 'u1', kind: 'user', text: 'Fix the parser.', createdAt: now }, ...items],
  }
  return buildAgenticRunContract({ thread, git: { isRepo: true, branch: 'main', files: [] } as never, status: 'idle' })
}

const proposal = [{ type: 'add' as const, text: '+x' }]

// An edit that was denied, is still awaiting approval, or never started changed no file.
for (const state of ['denied', 'awaiting', 'pending', 'running'] as const) {
  const contract = contractFor([{ id: 'e1', kind: 'tool', tool: 'edit_file', path: 'src/a.ts', state, diff: proposal, createdAt: now + 1 }])
  assert.deepEqual(contract.changedFiles, [], state)
  assert.equal(contract.receipt.verdict, state === 'awaiting' ? 'blocked' : 'not_applicable', state)
  assert.equal(contract.receipt.diffCount, 0, state)
}

// A write that failed without a diff wrote nothing either.
{
  const contract = contractFor([{ id: 'e1', kind: 'tool', tool: 'write_file', path: 'src/new.ts', state: 'error', output: 'EACCES', createdAt: now + 1 }])
  assert.deepEqual(contract.changedFiles, [])
}

// A multi-file patch lists its files in changedPaths and has no single path.
{
  const patch = { id: 'p1', kind: 'tool', tool: 'apply_patch', state: 'ok', diff: proposal, changedPaths: ['src/a.ts', 'src/b.ts'], createdAt: now + 1 } as Item
  const contract = contractFor([patch])
  assert.deepEqual(contract.changedFiles, ['src/a.ts', 'src/b.ts'])
  assert.equal(contract.receipt.verdict, 'unverified')
  const tested = contractFor([patch, { id: 't1', kind: 'tool', tool: 'run_command', command: 'npm test', state: 'ok', createdAt: now + 2 }])
  assert.equal(tested.receipt.verdict, 'verified')
}

// Completed edits, a failed patch that left a diff, and state-less rows still count.
{
  const contract = contractFor([
    { id: 'e1', kind: 'tool', tool: 'edit_file', path: 'src/a.ts', state: 'ok', diff: proposal, createdAt: now + 1 },
    { id: 'e2', kind: 'tool', tool: 'apply_patch', path: 'src/b.ts', state: 'error', diff: proposal, createdAt: now + 2 },
    { id: 'e3', kind: 'tool', tool: 'write_file', path: 'src/c.ts', createdAt: now + 3 },
  ])
  assert.deepEqual(contract.changedFiles, ['src/a.ts', 'src/b.ts', 'src/c.ts'])
  assert.equal(contract.receipt.diffCount, 2)
}

console.log('agentic-run-contract settled writes: ok')
