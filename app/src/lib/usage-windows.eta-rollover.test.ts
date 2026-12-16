import assert from 'node:assert/strict'
import { formatUsageEta, usageWindowView } from './usage-windows'

const now = Date.UTC(2026, 11, 16, 12)
const MINUTE = 60_000
const HOUR = 60 * MINUTE
const eta = (ms: number) => formatUsageEta(now + ms, now)

// usage_eta_rolls_over_to_the_next_unit: a reset that rounds up to a whole hour or day reads in that unit.
{
  assert.equal(eta(59 * MINUTE + 40_000), 'resets in 1h')
  assert.equal(eta(HOUR - 1), 'resets in 1h')
  assert.equal(eta(23 * HOUR + 40 * MINUTE), 'resets in 1d')
  assert.equal(eta(24 * HOUR - 1), 'resets in 1d')
}

// No reset is ever written as 60 minutes or 24 hours, at any second up to two days out.
for (let ms = 0; ms <= 48 * HOUR; ms += 1_000) {
  const text = eta(ms)
  assert.doesNotMatch(text ?? '', /\b(60m|24h)$/, `${ms} ms -> ${text}`)
}

// The window view's limit message uses the same reset text.
{
  const view = usageWindowView({ id: 'session', label: 'Session', kind: 'session', used: 100, limit: 100, resetsAt: now + 59 * MINUTE + 50_000 }, now)
  assert.equal(view.paceDetail, 'Limit reached — resets in 1h.')
}

// Controls: values away from a boundary keep their existing text.
{
  assert.equal(eta(30_000), 'resets in <1m')
  assert.equal(eta(MINUTE), 'resets in 1m')
  assert.equal(eta(59 * MINUTE + 29_000), 'resets in 59m')
  assert.equal(eta(HOUR), 'resets in 1h')
  assert.equal(eta(23 * HOUR + 29 * MINUTE), 'resets in 23h')
  assert.equal(eta(36 * HOUR), 'resets in 2d')
  assert.equal(eta(0), 'resetting')
  assert.equal(formatUsageEta(null, now), null)
}

console.log('usage windows: reset times roll over to the next unit when rounding reaches it')
