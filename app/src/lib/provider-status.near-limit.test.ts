import assert from 'node:assert/strict'
import { codexWindowToUsageWindow, providerStatusView } from './provider-status'

const NOW = 1_000_000_000_000
const snapshot = (usedPercent: number) => ({
  providerId: 'codex', accountId: null, updatedAt: NOW,
  raw: { primary: { usedPercent, resetsAt: NOW + 60 * 60_000, windowDurationMins: 300 } },
}) as any
const session = (usedPercent: number) => providerStatusView(snapshot(usedPercent), NOW)!.windows[0]

// Codex reports fractional percents; a window just under its limit must not read as exhausted.
for (const percent of [99.5, 99.6, 99.99]) {
  const view = session(percent)
  assert.equal(view.used, 99, `${percent}% is shown as 99%`)
  assert.notEqual(view.pace, 'exhausted', `${percent}% is not exhausted`)
  assert.doesNotMatch(view.paceDetail, /Limit reached/, `${percent}% does not claim the limit was reached`)
}

// Controls: the limit itself and values above it are exhausted; ordinary values round as before.
for (const percent of [100, 100.4, 140]) assert.equal(session(percent).pace, 'exhausted', `${percent}% is exhausted`)
assert.equal(codexWindowToUsageWindow({ usedPercent: 100 }, 's', 'S', 'session')!.used, 100)
assert.equal(codexWindowToUsageWindow({ usedPercent: 99.4 }, 's', 'S', 'session')!.used, 99)
assert.equal(codexWindowToUsageWindow({ usedPercent: 62.5 }, 's', 'S', 'session')!.used, 63)
assert.equal(codexWindowToUsageWindow({ usedPercent: -3 }, 's', 'S', 'session')!.used, 0)

console.log('provider status: a window just under its limit is not reported as exhausted')
