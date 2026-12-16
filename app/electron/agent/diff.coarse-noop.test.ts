import assert from 'node:assert/strict'
import { computeDiff, diffStat } from './diff'

const ABOVE = 200_001
const BELOW = 200_000
const lines = (count: number) => 'fixture line\n'.repeat(count)

// large_identical_input_has_no_hunk_and_never_throws: identical text above the collapse threshold has no rows.
for (const context of [3, 0]) {
  const text = lines(ABOVE)
  let diff: ReturnType<typeof computeDiff> | undefined
  assert.doesNotThrow(() => { diff = computeDiff(text, text, context) }, `context ${context} must not throw`)
  assert.deepEqual(diff, [], `context ${context}: an unchanged large file has no hunk`)
  assert.deepEqual(diffStat(diff!), { added: 0, removed: 0 })
}

// Controls: the below-threshold size, a missing final newline and newline-equivalent texts are also empty.
for (const context of [3, 0]) {
  assert.deepEqual(computeDiff(lines(BELOW), lines(BELOW), context), [])
  const unterminated = lines(ABOVE).slice(0, -1)
  assert.deepEqual(computeDiff(unterminated, unterminated, context), [])
  assert.deepEqual(computeDiff(unterminated, lines(ABOVE), context), [])
  assert.deepEqual(computeDiff(lines(ABOVE), unterminated, context), [])
  assert.deepEqual(computeDiff('', '', context), [])
}

// Controls: one changed middle line in the large text keeps exactly its edit and 1-based line numbers.
const original = Array.from({ length: ABOVE }, (_, i) => `fixture line ${i}`)
const middle = Math.floor(ABOVE / 2)
const edited = original.slice()
edited[middle] = 'fixture line changed'
for (const context of [3, 0]) {
  const diff = computeDiff(original.join('\n'), edited.join('\n'), context)
  assert.deepEqual(diffStat(diff), { added: 1, removed: 1 })
  assert.deepEqual(diff.filter((line) => line.type === 'del'), [{ type: 'del', text: `fixture line ${middle}`, oldNo: middle + 1 }])
  assert.deepEqual(diff.filter((line) => line.type === 'add'), [{ type: 'add', text: 'fixture line changed', newNo: middle + 1 }])
  assert.equal(diff.filter((line) => line.type === 'hunk').length, 1)
  assert.equal(diff.filter((line) => line.type === 'ctx').length, context * 2)
}

console.log('diff coarse no-op: unchanged large inputs are empty; a real change keeps its edit')
