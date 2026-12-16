import assert from 'node:assert/strict'
import { formatUsageTokens, modelUsageLabel } from './provider-usage'
import type { TokenUsageSnapshot } from './types'

// usage_tokens_roll_over_to_the_next_unit: rounding up to a unit boundary uses that unit's own format.
{
  assert.equal(formatUsageTokens(999.6), '1.0K')
  assert.equal(formatUsageTokens(99_960), '100K')
  assert.equal(formatUsageTokens(999_499), '999K')
  assert.equal(formatUsageTokens(999_500), '1.0M')
  assert.equal(formatUsageTokens(999_999), '1.0M')
  assert.equal(formatUsageTokens(9_960_000), '10M')
}

// No value is ever written with four digits of a unit or a decimal past that unit's whole-number threshold.
for (let value = 1; value < 20_000_000; value = Math.ceil(value * 1.0007) + 1) {
  const text = formatUsageTokens(value)
  assert.match(text, /^(\d{1,3}|\d\.\dK|\d{2}\.\dK|\d{3}K|\d\.\dM|\d+M)$/, `${value} -> ${text}`)
}

// The model usage label shares the formatter.
{
  const snapshot = { windows: { today: { models: [{ model: 'fixture-model', total: 999_700 }], accounts: [] } } } as unknown as TokenUsageSnapshot
  assert.equal(modelUsageLabel('fixture-model', snapshot), '1.0M today')
}

// Controls: values away from a boundary keep their existing text.
{
  for (const [value, text] of [[0, '0'], [-5, '0'], [950, '950'], [999.4, '999'], [1_000, '1.0K'], [1_250, '1.3K'], [99_940, '99.9K'],
    [150_000, '150K'], [1_500_000, '1.5M'], [9_940_000, '9.9M'], [12_000_000, '12M'], [Number.NaN, '0']] as const) {
    assert.equal(formatUsageTokens(value), text, String(value))
  }
}

console.log('provider usage: token counts roll over to the next unit when rounding reaches it')
