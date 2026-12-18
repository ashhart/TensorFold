import assert from 'node:assert/strict'
import { turnFileEdits } from './turn-blocks'
import type { TimelineItem } from './types'

const tool = (extra: Partial<TimelineItem>): TimelineItem => ({ id: `t-${extra.path}`, kind: 'tool', tool: 'apply_patch', title: 'Patch', state: 'ok', createdAt: 1, ...extra })

// A multi-file patch has no path of its own, so the agent loop records the label target "workspace".
{
  const edits = turnFileEdits([tool({
    path: 'workspace', changedPaths: ['src/a.ts', 'src/b.ts', 'src/old.ts', 'src/new.ts'],
    diff: [
      { type: 'hunk', text: '*** src/a.ts' }, { type: 'add', text: 'one' }, { type: 'hunk', text: '' },
      { type: 'hunk', text: '*** src/b.ts' }, { type: 'hunk', text: '@@ -1,1 +1,1 @@' }, { type: 'add', text: 'two' }, { type: 'del', text: 'three' }, { type: 'hunk', text: '' },
      { type: 'hunk', text: '*** src/old.ts -> src/new.ts' }, { type: 'del', text: 'four' },
    ],
  })])
  assert.deepEqual(edits, [
    { path: 'src/a.ts', additions: 1, deletions: 0, counted: true },
    { path: 'src/b.ts', additions: 1, deletions: 1, counted: true },
    { path: 'src/new.ts', additions: 0, deletions: 1, counted: true },
    { path: 'src/old.ts', additions: 0, deletions: 0, counted: false },
  ])
}

// Single-file patches and plain edits keep their counts under their own path.
{
  const edits = turnFileEdits([
    tool({ path: 'src/a.ts', changedPaths: ['src/a.ts'], diff: [{ type: 'hunk', text: '*** src/a.ts' }, { type: 'add', text: 'x' }] }),
    tool({ tool: 'edit_file', path: './src/c.ts', diff: [{ type: 'hunk', text: '@@ -1 +1 @@' }, { type: 'del', text: 'y' }] }),
  ])
  assert.deepEqual(edits, [
    { path: 'src/a.ts', additions: 1, deletions: 0, counted: true },
    { path: 'src/c.ts', additions: 0, deletions: 1, counted: true },
  ])
}

// Literal arrows remain part of an exact path, including either side of a move label.
for (const destination of ['notes/a -> b.md', 'notes/a -> b -> c.md']) {
  assert.deepEqual(turnFileEdits([tool({
    path: destination, changedPaths: [destination],
    diff: [{ type: 'hunk', text: `*** ${destination}` }, { type: 'add', text: 'x' }],
  })]), [{ path: destination, additions: 1, deletions: 0, counted: true }])
  const old = 'notes/old -> name.md'
  assert.deepEqual(turnFileEdits([tool({
    path: 'workspace', changedPaths: ['notes/old', old, destination],
    diff: [{ type: 'hunk', text: `*** ${old} -> ${destination}` }, { type: 'del', text: 'y' }],
  })]), [
    { path: destination, additions: 0, deletions: 1, counted: true },
    { path: 'notes/old', additions: 0, deletions: 0, counted: false },
    { path: old, additions: 0, deletions: 0, counted: false },
  ])
}
assert.deepEqual(turnFileEdits([tool({
  path: 'notes/a -> b.md',
  diff: [{ type: 'hunk', text: '*** notes/a -> b.md' }, { type: 'add', text: 'x' }],
})]), [{ path: 'notes/a -> b.md', additions: 1, deletions: 0, counted: true }])

console.log('turn-blocks: multi-file patches credit each file and list no "workspace" file')
