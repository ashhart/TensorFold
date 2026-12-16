import assert from 'node:assert/strict'
import { providerStatusView } from './provider-status'

const NOW = 1_000_000_000_000
const HOUR = 60 * 60_000
// Codex sends a snapshot only during a Codex turn, so one taken at the limit stays saved after the window resets.
const snapshot = (primaryResetsAt: number, updatedAt = NOW - 2 * HOUR, primaryUsed = 100) => ({
  providerId: 'codex', accountId: null, updatedAt,
  raw: {
    primary: { usedPercent: primaryUsed, resetsAt: primaryResetsAt, windowDurationMins: 300 },
    secondary: { usedPercent: 40, resetsAt: NOW + 3 * 24 * HOUR, windowDurationMins: 10_080 },
  },
}) as any

// The session window reset half an hour ago: it no longer reads as exhausted, and only the weekly window is left.
const after = providerStatusView(snapshot(NOW - HOUR / 2), NOW)!
assert.deepEqual(after.windows.map((w) => w.label), ['Weekly'])
assert.notEqual(after.tone, 'critical')
assert.ok(after.windows.every((w) => w.pace !== 'exhausted' && !/Limit reached/.test(w.paceDetail)))

// With every window reset there is nothing current to show.
const allReset = { ...snapshot(NOW - HOUR / 2), raw: { primary: { usedPercent: 100, resetsAt: NOW - 1000, windowDurationMins: 300 } } }
assert.equal(providerStatusView(allReset, NOW), null)

// Controls: a window that has not reset yet is still exhausted, with its ETA.
const before = providerStatusView(snapshot(NOW + HOUR / 2), NOW)!
assert.deepEqual(before.windows.map((w) => w.label), ['Session', 'Weekly'])
assert.equal(before.windows[0].pace, 'exhausted')
assert.equal(before.windows[0].paceDetail, 'Limit reached — resets in 30m.')
assert.equal(before.tone, 'critical')

// A reset time no later than the snapshot itself is not one that passed since; it is kept as before.
const odd = providerStatusView(snapshot(NOW - 3 * HOUR, NOW - 2 * HOUR, 70), NOW)!
assert.deepEqual(odd.windows.map((w) => w.label), ['Session', 'Weekly'])

console.log('provider status: a window that reset after its snapshot is not shown as current')
