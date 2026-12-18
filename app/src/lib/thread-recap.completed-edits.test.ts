import assert from 'node:assert/strict'
import { buildThreadRecap } from './thread-recap'
import type { TimelineItem } from './types'

let seq = 0
const item = (p: Partial<TimelineItem>): TimelineItem => ({ id: `i${++seq}`, kind: 'tool', createdAt: seq, ...p } as TimelineItem)

// An edit that is still pending, awaiting approval or running, or that failed, has not changed its file.
for (const state of ['pending', 'awaiting', 'running', 'error'] as const) {
  const recap = buildThreadRecap([item({ kind: 'user', text: 'Add the file.' }), item({ tool: 'write_file', path: 'src/new.ts', state })])
  assert.deepEqual(recap.filesChanged, [], state)
  assert.doesNotMatch(recap.text, /changed/, state)
}

// A multi-file patch carries its files in changedPaths instead of one path.
{
  const recap = buildThreadRecap([item({ tool: 'apply_patch', state: 'ok', changedPaths: ['src/b.ts', 'src/a.ts'] })])
  assert.deepEqual(recap.filesChanged, ['src/a.ts', 'src/b.ts'])
  assert.match(recap.text, /2 files changed/)
}

// A patch that failed lists nothing, while completed and state-less edits still count once each.
{
  const recap = buildThreadRecap([
    item({ tool: 'apply_patch', state: 'error', changedPaths: ['src/c.ts'] }),
    item({ tool: 'edit_file', path: 'src/a.ts', state: 'ok' }),
    item({ tool: 'apply_patch', state: 'ok', changedPaths: ['src/a.ts'] }),
    item({ tool: 'edit_file', path: 'src/legacy.ts' }),
  ])
  assert.deepEqual(recap.filesChanged, ['src/a.ts', 'src/legacy.ts'])
}

// Reads are unaffected by the edit state rule.
assert.deepEqual(buildThreadRecap([item({ tool: 'read_file', path: 'README.md', state: 'ok' })]).filesRead, ['README.md'])

console.log('thread-recap completed edits: ok')
