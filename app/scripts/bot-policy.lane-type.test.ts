import assert from 'node:assert/strict'
import test from 'node:test'
import { normalizeAgentPresets } from '../shared/bot-policy'

const preset = { id: 'helper', name: 'Helper', role: 'Review', providerId: 'local', model: 'model', lane: 'review' }

test('strict bot normalization rejects array-valued lanes from serialized settings', () => {
  for (const lane of [['review'], ['planning'], [['operations']]]) {
    assert.throws(() => normalizeAgentPresets([{ ...preset, lane }], true), /Invalid bot configuration/)
  }
})

test('lenient bot normalization drops malformed lanes and preserves valid siblings', () => {
  const values = [{ ...preset, id: 'malformed', lane: ['review'] }, preset]
  assert.deepEqual(normalizeAgentPresets(values).map(bot => bot.id), ['helper'])
})

test('all supported string lanes still round-trip through strict normalization', () => {
  for (const lane of ['planning', 'development', 'review', 'research', 'operations']) {
    assert.equal(normalizeAgentPresets([{ ...preset, lane }], true)[0].lane, lane)
  }
})
