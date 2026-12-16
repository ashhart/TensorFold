import assert from 'node:assert/strict'
import { test } from 'node:test'
import { decodeHubFailure, hubError, hubFailureCause } from '../shared/hub-failure'
import type { HubFailureCategory } from '../shared/hub-failure'

const categories: HubFailureCategory[] = ['policy', 'transport', 'offline', 'http', 'check']

test('String(Error) preserves a Hub code after Electron message serialization', () => {
  for (const category of categories) {
    const error = hubError(category, 'Fixture detail.')
    const ipc = new Error(`Error invoking remote method 'engine:preflight': Error: ${error.message}`)
    const expected = { category, message: 'Fixture detail.', coded: true }
    assert.deepEqual(decodeHubFailure(String(ipc)), expected)
    assert.deepEqual(decodeHubFailure(JSON.parse(JSON.stringify({ message: String(ipc) }))), expected)
    assert.deepEqual(hubFailureCause(new Error('outer request', { cause: String(ipc) })), expected)
  }
})

test('nested Error and Electron prefixes preserve the original failure category', () => {
  const error = hubError('offline', 'Offline fixture.')
  const inner = new Error(`Error invoking remote method 'engine:pull': Error: ${error.message}`)
  const outer = new Error(`Error invoking remote method 'engine:preflight': ${String(inner)}`)
  assert.deepEqual(decodeHubFailure(outer), { category: 'offline', message: 'Offline fixture.', coded: true })
  assert.deepEqual(decodeHubFailure(String(outer)), { category: 'offline', message: 'Offline fixture.', coded: true })
})

test('ordinary messages and embedded codes retain the generic category', () => {
  assert.deepEqual(decodeHubFailure(new Error('Fixture failed.')), {
    category: 'check', message: 'Fixture failed.', coded: false,
  })
  assert.equal(decodeHubFailure('Details mention [TF_HUB_POLICY] as data.').coded, false)
  assert.equal(decodeHubFailure('[TF_HUB_OTHER] Fixture detail.').coded, false)
  assert.equal(decodeHubFailure('Error: Error: [TF_HUB_HTTP] Fixture detail.').category, 'http')
})
