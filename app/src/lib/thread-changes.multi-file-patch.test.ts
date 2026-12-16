// Run: jiti src/lib/thread-changes.multi-file-patch.test.ts
import assert from 'node:assert/strict'
import { changeTotals, threadChangeTurns } from './thread-changes'
import type { DiffLine, GitStatus, TimelineItem } from './types'

// apply_patch over two files and a move: no result path, so the item path is the `workspace` label target.
const diff: DiffLine[] = [
  { type: 'hunk', text: '*** src/a.ts' },
  { type: 'del', text: 'a1' },
  { type: 'add', text: 'a2' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** src/b.ts' },
  { type: 'add', text: 'b1' },
  { type: 'add', text: 'b2' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** src/old.ts -> src/new.ts' },
  { type: 'add', text: 'n1' },
]
const timeline = [
  { id: 'u1', kind: 'user', text: 'Rename the helpers' },
  { id: 'p1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace', diff, changedPaths: ['src/a.ts', 'src/b.ts', 'src/old.ts', 'src/new.ts'] },
] as TimelineItem[]

const turns = threadChangeTurns({ timeline }, null, '/repo')
const files = turns.flatMap((turn) => turn.files)
assert.deepEqual(files.map((file) => file.path), ['src/a.ts', 'src/b.ts', 'src/new.ts', 'src/old.ts'], 'no "workspace" file is listed')
const byPath = new Map(files.map((file) => [file.path, file] as const))
assert.deepEqual([byPath.get('src/a.ts')?.additions, byPath.get('src/a.ts')?.deletions], [1, 1])
assert.deepEqual(byPath.get('src/b.ts')?.editDiff, [diff[4], diff[5], diff[6]])
assert.deepEqual(byPath.get('src/new.ts')?.editDiff, [diff[8], diff[9]])
assert.equal(byPath.get('src/old.ts')?.editDiff, null)
assert.deepEqual(changeTotals(turns), { files: 4, additions: 4, deletions: 1 })

// Git still wins for counts, and a file git reports is not repeated under "other".
const git: GitStatus = { branch: 'main', files: [{ path: 'src/a.ts', status: 'M', additions: 7, deletions: 2 }], additions: 7, deletions: 2 }
const joined = threadChangeTurns({ timeline }, git, '/repo')
assert.equal(joined.length, 1)
assert.deepEqual(joined[0].files.find((file) => file.path === 'src/a.ts')?.additions, 7)

// An unapplied rewrite preview reports no changedPaths, so its sections do not mark files as changed.
const preview = [{ id: 'r1', kind: 'tool', tool: 'ast_grep_rewrite_preview', state: 'ok', path: 'foo($A)', diff }] as TimelineItem[]
const previewed = threadChangeTurns({ timeline: preview }, null, '').flatMap((turn) => turn.files.map((file) => file.path))
assert.equal(previewed.includes('src/a.ts'), false)

// A literal filename may contain ` -> `: a one-file, non-rename patch keeps its real path and its diff.
const literal: DiffLine[] = [{ type: 'hunk', text: '*** src/a -> shared.ts' }, { type: 'add', text: 'x' }]
const single = [{ id: 's1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'src/a -> shared.ts', diff: literal, changedPaths: ['src/a -> shared.ts'] }] as TimelineItem[]
const singleFiles = threadChangeTurns({ timeline: single }, null, '').flatMap((turn) => turn.files)
assert.deepEqual(singleFiles.map((file) => [file.path, file.editDiff]), [['src/a -> shared.ts', literal]], 'no phantom "shared.ts"')

// Arrows in a literal name, a move source and a move destination all resolve against the changed paths.
const arrows: DiffLine[] = [
  { type: 'hunk', text: '*** src/p -> q.ts' },
  { type: 'add', text: 'p' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** src/old.ts -> src/x -> y.ts' },
  { type: 'add', text: 'x' },
  { type: 'hunk', text: '' },
  { type: 'hunk', text: '*** src/m -> n.ts -> src/n.ts' },
  { type: 'del', text: 'n' },
]
const moved = [{ id: 'm1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace', diff: arrows, changedPaths: ['src/p -> q.ts', 'src/old.ts', 'src/x -> y.ts', 'src/m -> n.ts', 'src/n.ts'] }] as TimelineItem[]
const movedFiles = new Map(threadChangeTurns({ timeline: moved }, null, '').flatMap((turn) => turn.files).map((file) => [file.path, file.editDiff] as const))
assert.deepEqual([...movedFiles.keys()].sort(), ['src/m -> n.ts', 'src/n.ts', 'src/old.ts', 'src/p -> q.ts', 'src/x -> y.ts'])
assert.deepEqual(movedFiles.get('src/p -> q.ts'), [arrows[0], arrows[1]])
assert.deepEqual(movedFiles.get('src/x -> y.ts'), [arrows[3], arrows[4]])
assert.deepEqual(movedFiles.get('src/n.ts'), [arrows[6], arrows[7]])
assert.equal(movedFiles.get('src/old.ts'), null)

// A header equal to another move's source is ambiguous; retain the whole-item fallback.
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
const collisionFiles = new Map(threadChangeTurns({ timeline: [twoMoves] }, null, '')
  .flatMap((turn) => turn.files).map((file) => [file.path, file.editDiff] as const))
assert.equal(collisionFiles.get('a.txt -> b.txt'), null, 'a removed source must not steal the first move diff')
assert.deepEqual([...collisionFiles.keys()].sort(), ['a.txt', 'a.txt -> b.txt', 'b.txt', 'c.txt', 'workspace'])
assert.deepEqual(collisionFiles.get('workspace'), sourceCollision)
for (const path of twoMoves.changedPaths ?? []) assert.equal(collisionFiles.get(path), null)

// Two valid move splits also require fallback rather than choosing the first matching destination.
const splitMove = {
  ...twoMoves, diff: sourceCollision.slice(4), changedPaths: ['a.txt', 'b.txt -> c.txt', 'a.txt -> b.txt', 'c.txt'],
} as TimelineItem
const splitFiles = threadChangeTurns({ timeline: [splitMove] }, null, '').flatMap((turn) => turn.files)
assert.deepEqual(splitFiles.find((file) => file.path === 'workspace')?.editDiff, sourceCollision.slice(4))
assert.equal(splitFiles.find((file) => file.path === 'b.txt -> c.txt')?.editDiff, null)

console.log('thread-changes: a multi-file patch lists each file with its own section and no "workspace" file')
