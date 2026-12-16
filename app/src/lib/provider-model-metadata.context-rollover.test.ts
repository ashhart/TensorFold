import assert from 'node:assert/strict'
import { formatContextTokens } from './provider-model-metadata'

// Counts just below a unit boundary round up, so the label moves to the next unit instead of 1000k or 100.0k.
assert.equal(formatContextTokens(999_500), '1M')
assert.equal(formatContextTokens(999_999), '1M')
assert.equal(formatContextTokens(99_950), '100k')
assert.equal(formatContextTokens(99_999), '100k')

// Neighbouring values keep their existing labels.
assert.equal(formatContextTokens(999_499), '999k')
assert.equal(formatContextTokens(99_949), '99.9k')
assert.equal(formatContextTokens(100_000), '100k')
assert.equal(formatContextTokens(150_500), '151k')
assert.equal(formatContextTokens(1_000_000), '1M')
assert.equal(formatContextTokens(1_048_576), '1.0M')
assert.equal(formatContextTokens(205_000), '205k')
assert.equal(formatContextTokens(2_100), '2.1k')
assert.equal(formatContextTokens(1_000), '1k')
assert.equal(formatContextTokens(999), '999')
assert.equal(formatContextTokens(0), '0')

// No count from 1k up to 1M renders a four-digit k value or a 100.0k label.
for (let tokens = 1_000; tokens < 1_000_000; tokens += 1) {
  const label = formatContextTokens(tokens)
  assert.ok(/^(?:\d{1,2}(?:\.\d)?k|\d{3}k|1M)$/.test(label), `${tokens} -> ${label}`)
}

console.log('formatContextTokens unit rollover tests passed')
