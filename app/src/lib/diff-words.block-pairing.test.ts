import assert from 'node:assert/strict'
import { pairWordDiffs } from './diff-words'
import type { DiffLine } from './types'

const changed = (spans: { text: string; changed: boolean }[] | undefined) => (spans ?? []).filter((span) => span.changed).map((span) => span.text).join('')

// Two replaced lines: each old line is diffed against the new line that replaced it.
{
  const diff: DiffLine[] = [
    { type: 'hunk', text: '@@ -1,2 +1,2 @@' },
    { type: 'del', text: 'const a = 1', oldNo: 1 },
    { type: 'del', text: 'const b = 2', oldNo: 2 },
    { type: 'add', text: 'const a = 10', newNo: 1 },
    { type: 'add', text: 'const b = 20', newNo: 2 },
  ]
  const pairs = pairWordDiffs(diff)
  assert.deepEqual([...pairs.keys()].sort(), [1, 2, 3, 4])
  assert.equal(pairs.get(1), pairs.get(3))
  assert.equal(pairs.get(2), pairs.get(4))
  assert.equal(changed(pairs.get(1)?.removed), '1')
  assert.equal(changed(pairs.get(3)?.added), '10')
  assert.equal(changed(pairs.get(2)?.removed), '2')
  assert.equal(changed(pairs.get(4)?.added), '20')
}

// Uneven blocks pair from the top; the leftover removed or added lines stay plain.
{
  const diff: DiffLine[] = [
    { type: 'del', text: 'alpha one', oldNo: 1 },
    { type: 'del', text: 'beta two', oldNo: 2 },
    { type: 'del', text: 'gamma three', oldNo: 3 },
    { type: 'add', text: 'alpha uno', newNo: 1 },
    { type: 'ctx', text: 'unchanged', oldNo: 4, newNo: 2 },
    { type: 'del', text: 'delta four', oldNo: 5 },
    { type: 'add', text: 'delta cuatro', newNo: 3 },
    { type: 'add', text: 'epsilon five', newNo: 4 },
  ]
  const pairs = pairWordDiffs(diff)
  assert.deepEqual([...pairs.keys()].sort(), [0, 3, 5, 6])
  assert.equal(changed(pairs.get(0)?.removed), 'one')
  assert.equal(changed(pairs.get(3)?.added), 'uno')
  assert.equal(changed(pairs.get(5)?.removed), 'four')
  assert.equal(changed(pairs.get(6)?.added), 'cuatro')
}

console.log('diff-words block pairing: ok')
