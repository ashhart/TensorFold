import assert from 'node:assert/strict'
import path from 'node:path'
import { safeSegment } from './paths'

// Names that reduce to dots stay one child folder instead of the folder itself or its parent.
const root = path.join(path.sep, 'profile', 'worktrees')
for (const name of ['.', '..', '...', 'ä..', 'é.é', '日.本', ' .. ', '-.-', '.. ']) {
  const segment = safeSegment(name)
  assert.equal(segment, 'item', name)
  assert.equal(path.dirname(path.join(root, segment)), root, name)
}

// Ordinary names keep their existing spelling, including names with dots in them.
assert.equal(safeSegment('My Repo'), 'my-repo')
assert.equal(safeSegment('.github'), '.github')
assert.equal(safeSegment('v1.2.3'), 'v1.2.3')
assert.equal(safeSegment('..env'), '..env')
assert.equal(safeSegment('feature/login'), 'feature-login')
assert.equal(safeSegment(''), 'item')
assert.equal(safeSegment('a'.repeat(90)), 'a'.repeat(80))

console.log('PASS safeSegment: dot-only results never join as the current or parent folder')
