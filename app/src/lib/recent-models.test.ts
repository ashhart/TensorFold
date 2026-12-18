import assert from 'node:assert/strict'
import { loadRecentModels, MAX_RECENT_MODELS, pushRecentModel, RECENT_MODELS_KEY } from './recent-models'

const valid = { providerId: 'p', accountId: null, model: 'm' }
const newer = { providerId: 'p', accountId: null, model: 'm2' }
const savedDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
let raw: string | null = null
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: {
    getItem: (key: string) => key === RECENT_MODELS_KEY ? raw : null,
    setItem: (_key: string, value: string) => { raw = value },
  },
})
try {
  raw = JSON.stringify([null, 17, 'p', [], {}, { providerId: 'p' }, { providerId: ' ', accountId: null, model: 'm' },
    { providerId: 'p', accountId: 4, model: 'm' }, { providerId: 'p', accountId: null, model: 9 }, valid])
  assert.deepEqual(loadRecentModels(), [valid], 'only well-formed entries reach the picker')
  assert.deepEqual(pushRecentModel(newer), [newer, valid], 'a new choice is recorded ahead of the surviving entry')
  assert.deepEqual(JSON.parse(raw!), [newer, valid])

  raw = JSON.stringify([{ providerId: 'p', model: 'legacy' }, { providerId: 'q', accountId: 'acct', model: 'm' }])
  const legacy = [{ providerId: 'p', accountId: null, model: 'legacy' },
    { providerId: 'q', accountId: 'acct', model: 'm' }]
  assert.deepEqual(loadRecentModels(), legacy, 'a legacy entry without an account keeps its place with a null account')

  const many = Array.from({ length: MAX_RECENT_MODELS + 3 }, (_, i) => ({ providerId: 'p', accountId: null, model: `m${i}` }))
  raw = JSON.stringify([null, ...many])
  assert.deepEqual(loadRecentModels(), many.slice(0, MAX_RECENT_MODELS), 'order and cap apply to valid entries')

  for (const stored of ['not json', '{"providerId":"p"}', null]) {
    raw = stored
    assert.deepEqual(loadRecentModels(), [])
  }
} finally {
  if (savedDescriptor) Object.defineProperty(globalThis, 'localStorage', savedDescriptor)
  else Reflect.deleteProperty(globalThis, 'localStorage')
}
console.log('Recent models skip malformed persisted entries before the picker or a new choice reads them.')
