// Run: jiti src/lib/thread-row.multi-file-patch.test.ts
import assert from 'node:assert/strict'
import { threadDiffStats } from './thread-row'
import type { DiffLine, TimelineItem } from './types'

// Two multi-file apply_patch results: no result path, so both items carry the `workspace` label target.
const first: DiffLine[] = [
  { type: 'hunk', text: '*** src/a.ts' },
  { type: 'add', text: 'a' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** src/b.ts' },
  { type: 'del', text: 'b' },
]
const second: DiffLine[] = [
  { type: 'hunk', text: '*** src/c.ts' },
  { type: 'add', text: 'c' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** src/old.ts -> src/a.ts' },
  { type: 'add', text: 'moved' },
]
const timeline = [
  { id: 'p1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace', diff: first, changedPaths: ['src/a.ts', 'src/b.ts'] },
  { id: 'p2', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace', diff: second, changedPaths: ['src/c.ts', 'src/old.ts', 'src/a.ts'] },
  { id: 'e1', kind: 'tool', tool: 'edit_file', state: 'ok', path: 'src/d.ts', diff: [{ type: 'add', text: 'd' }], changedPaths: ['src/d.ts'] },
] as TimelineItem[]
assert.deepEqual(threadDiffStats({ timeline }), { files: 4, additions: 4, deletions: 1 }, 'each patched file counts once')

// Filenames may contain ` -> `: two one-file, non-rename patches of distinct real paths stay two files.
const literal = [
  { id: 'l1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'src/a -> shared.ts', diff: [{ type: 'hunk', text: '*** src/a -> shared.ts' }, { type: 'add', text: 'a' }], changedPaths: ['src/a -> shared.ts'] },
  { id: 'l2', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'src/b -> shared.ts', diff: [{ type: 'hunk', text: '*** src/b -> shared.ts' }, { type: 'add', text: 'b' }], changedPaths: ['src/b -> shared.ts'] },
] as TimelineItem[]
assert.deepEqual(threadDiffStats({ timeline: literal }), { files: 2, additions: 2, deletions: 0 }, 'distinct real paths are not merged')

// A move whose destination contains ` -> ` counts that destination once, next to a file named by a suffix of it.
const arrowMove: DiffLine[] = [
  { type: 'hunk', text: '*** src/old.ts -> src/x -> y.ts' },
  { type: 'add', text: 'x' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** y.ts' },
  { type: 'add', text: 'y' },
]
const moved = [{ id: 'm1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace', diff: arrowMove, changedPaths: ['src/old.ts', 'src/x -> y.ts', 'y.ts'] }] as TimelineItem[]
assert.deepEqual(threadDiffStats({ timeline: moved }), { files: 2, additions: 2, deletions: 0 })

// A move header matching another move's source must not inflate the count after editing its destination.
const sourceCollision: DiffLine[] = [
  { type: 'hunk', text: '*** a.txt -> b.txt' },
  { type: 'del', text: 'old a' },
  { type: 'add', text: 'new a' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** a.txt -> b.txt -> c.txt' },
  { type: 'del', text: 'old literal' },
  { type: 'add', text: 'new literal' },
]
const twoMoves = {
  id: 'moves', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace',
  diff: sourceCollision, changedPaths: ['a.txt', 'b.txt', 'a.txt -> b.txt', 'c.txt'],
} as TimelineItem
const followUp = {
  id: 'edit-b', kind: 'tool', tool: 'edit_file', state: 'ok', path: 'b.txt',
  diff: [{ type: 'del', text: 'new a' }, { type: 'add', text: 'newer a' }], changedPaths: ['b.txt'],
} as TimelineItem
assert.deepEqual(threadDiffStats({ timeline: [twoMoves, followUp] }), { files: 2, additions: 3, deletions: 3 },
  'ambiguous patch falls back to workspace, followed by b.txt; it must not count a third identity')
assert.deepEqual(threadDiffStats({ timeline: [twoMoves] }), { files: 1, additions: 2, deletions: 2 })

// Two valid move splits also require fallback rather than choosing the first matching destination.
const splitMove = {
  ...twoMoves, diff: sourceCollision.slice(4), changedPaths: ['a.txt', 'b.txt -> c.txt', 'a.txt -> b.txt', 'c.txt'],
} as TimelineItem
assert.deepEqual(threadDiffStats({ timeline: [splitMove, followUp] }), { files: 2, additions: 2, deletions: 2 })

console.log('thread-row: diff stats count each file of a multi-file patch')
