import assert from 'node:assert/strict'
import { buildNodeDashboard } from './node-dashboard'
import { codexWindowToUsageWindow, providerStatusView } from './provider-status'
import type { CliToolStatus, PersistedProviderStatus, Provider } from './types'

const NOW = 1_797_641_000_000
const HOUR = 60 * 60_000
const sec = (ms: number) => Math.floor(ms / 1000)
// Codex sends resetsAt in Unix seconds, as its app-server and session logs record it.
const snapshot = (primary: { usedPercent: number; resetsAt: number }, updatedAt = NOW) => ({
  providerId: 'codex', accountId: null, updatedAt,
  raw: { primary: { ...primary, windowDurationMins: 300 }, secondary: null, planType: 'pro', limitName: null },
}) as any

// A session window three hours from its reset shows that ETA and pace, not "resetting" with a pinned pace.
const window = codexWindowToUsageWindow({ usedPercent: 85, resetsAt: sec(NOW + 3 * HOUR), windowDurationMins: 300 }, 'codex:session', 'Session', 'session')!
assert.equal(window.resetsAt, NOW + 3 * HOUR)
assert.equal(window.startedAt, NOW - 2 * HOUR)
const view = providerStatusView(snapshot({ usedPercent: 85, resetsAt: sec(NOW + 3 * HOUR) }), NOW)!
assert.equal(view.windows[0].etaText, 'resets in 3h')
assert.equal(view.windows[0].pace, 'behind')
assert.equal(view.tone, 'warn')

// A limit hit two hours ago that reset an hour ago is no longer shown as reached.
assert.equal(providerStatusView(snapshot({ usedPercent: 100, resetsAt: sec(NOW - HOUR) }, NOW - 2 * HOUR), NOW), null)

// The node cards agree: a reset window no longer degrades them, one still before its reset does.
const cli: CliToolStatus = {
  id: 'codex', name: 'Codex', short: 'codex', command: 'codex', color: '#000000', icon: 'terminal',
  builtin: true, installed: true, effectiveCommand: 'codex', version: '0.142.5', providerIds: ['codex'],
}
const providers = [{ id: 'codex', name: 'Codex', kind: 'cloud', apiKey: 'key', models: [], transport: 'codex-cli' }] as unknown as Provider[]
const local = { activeJobs: 0, pendingApprovals: 0, terminals: { total: 0, running: 0, attention: 0 } }
const health = (resetsAt: number) => {
  const providerStatus: PersistedProviderStatus = { version: 1, statuses: { 'codex:default': snapshot({ usedPercent: 100, resetsAt }, NOW - 2 * HOUR) } }
  return buildNodeDashboard({ now: NOW, local, providers, providerStatus, cliTools: [cli] }).nodes.find((node) => node.id === 'node:cli:codex')!.health
}
assert.equal(health(sec(NOW - HOUR)), 'online')
assert.equal(health(sec(NOW + HOUR)), 'degraded')

// Controls: millisecond values, as saved by older tests and mocks, read the same as before.
assert.equal(codexWindowToUsageWindow({ usedPercent: 10, resetsAt: NOW + HOUR, windowDurationMins: 300 }, 's', 'Session', 'session')!.resetsAt, NOW + HOUR)
assert.equal(health(NOW - HOUR), 'online')
assert.equal(health(NOW + HOUR), 'degraded')

console.log('provider-status: Codex reset times in seconds read as real times')
