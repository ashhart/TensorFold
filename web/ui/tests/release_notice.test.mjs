import assert from 'node:assert/strict'
import { test } from 'node:test'
import { showRelease, readDismissed, keepDismissed } from '../src/releaseNotice.ts'

const r = { running: 'v1.4.2', latest: 'v1.4.3', url: 'https://github.com/ashhart/TensorFold/releases/tag/v1.4.3', checked_at: 1 }

test('the bar shows a newer release until that tag is hidden', () => {
  assert.equal(showRelease(r, null), true)
  assert.equal(showRelease(r, 'v1.4.3'), false)
  assert.equal(showRelease({ ...r, latest: 'v1.4.4' }, 'v1.4.3'), true)
  assert.equal(showRelease(null, null), false)
  assert.equal(showRelease(undefined, null), false)
})

test('Hide survives a browser without storage', () => {
  const saved = globalThis.localStorage
  globalThis.localStorage = { getItem() { throw new Error('blocked') }, setItem() { throw new Error('blocked') } }
  try {
    assert.equal(readDismissed(), null)
    keepDismissed('v1.4.3')
  } finally { globalThis.localStorage = saved }
  const kept = new Map()
  globalThis.localStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v) }
  try {
    keepDismissed('v1.4.3')
    assert.equal(readDismissed(), 'v1.4.3')
  } finally { globalThis.localStorage = saved }
})
