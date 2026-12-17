// Run: jiti src/lib/provider-usage.relative-rollover.test.ts
import assert from 'node:assert/strict'
import { providerUsageSummary, relativeUsageTime } from './provider-usage'
import type { ModelRouterSnapshot, Provider } from './types'

const now = 1_800_000_000_000
const minute = 60_000
const hour = 60 * minute

// Rounding up to a unit boundary is written in the next unit, never as "60m" or "24h".
assert.equal(relativeUsageTime(now + 59.6 * minute, now), '1h from now', 'a reset 59.6 minutes away reads 1h')
assert.equal(relativeUsageTime(now - 59.7 * minute, now), '1h ago')
assert.equal(relativeUsageTime(now + 23.6 * hour, now), '1d from now', 'a reset 23.6 hours away reads 1d')
assert.equal(relativeUsageTime(now - 23.5 * hour, now), '1d ago')

// Controls: values away from a boundary keep their existing text.
for (const [delta, text] of [[30_000, 'soon'], [-30_000, 'just now'], [minute, '1m from now'], [59.4 * minute, '59m from now'],
  [hour, '1h from now'], [-90 * minute, '2h ago'], [23.4 * hour, '23h from now'], [36 * hour, '2d from now']] as const) {
  assert.equal(relativeUsageTime(now + delta, now), text, String(delta))
}

// A fresh one-hour quota cooldown, as the host router records by default, shows its reset as about an hour away.
const provider = { id: 'fixture', name: 'Fixture', kind: 'api' } as unknown as Provider
const snapshot = {
  activeCooldowns: [{ providerId: 'fixture', accountId: 'acct', accountName: 'Main', model: 'fixture-model', kind: 'quota_exhausted', resetAt: Date.now() + 59.8 * minute }],
} as unknown as ModelRouterSnapshot
const summary = providerUsageSummary(provider, 'acct', 'fixture-model', null, snapshot)
assert.equal(summary.route, 'Quota')
assert.equal(summary.routeDetail, 'Main · resets 1h from now')

console.log('provider usage: relative reset times roll over to the next unit when rounding reaches it')
