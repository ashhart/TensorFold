import assert from 'node:assert/strict'
import { buildNodeDashboard } from './node-dashboard'
import type { CliToolStatus, PersistedProviderStatus, Provider } from './types'

const NOW = 1_800_000_000_000
const HOUR = 60 * 60_000
const local = { activeJobs: 0, pendingApprovals: 0, terminals: { total: 0, running: 0, attention: 0 } }
type Window = { usedPercent: number; resetsAt: number }
// Codex sends a snapshot only during a turn, so one saved at the limit stays until the next Codex run.
const status = (updatedAt: number, primary: Window, secondary?: Window): PersistedProviderStatus => ({
  version: 1,
  statuses: { 'codex:default': { providerId: 'codex', accountId: null, updatedAt, raw: { primary: { ...primary, windowDurationMins: 300 }, secondary: secondary ? { ...secondary, windowDurationMins: 10_080 } : null, planType: 'pro', limitName: null } } },
})
const cli: CliToolStatus = {
  id: 'codex', name: 'Codex', short: 'codex', command: 'codex', color: '#000000', icon: 'terminal',
  builtin: true, installed: true, effectiveCommand: 'codex', version: '0.142.5', providerIds: ['codex'],
}
const cards = (providerStatus: PersistedProviderStatus) => {
  const providers = [{ id: 'codex', name: 'Codex', kind: 'cloud', apiKey: 'key', models: [], transport: 'codex-cli' }] as unknown as Provider[]
  const cliView = buildNodeDashboard({ now: NOW, local, providers, providerStatus, cliTools: [cli] })
  const cloudView = buildNodeDashboard({ now: NOW, local, providers: [{ ...providers[0], transport: 'chat-completions' }] as Provider[], providerStatus })
  return {
    cli: cliView.nodes.find((node) => node.id === 'node:cli:codex')!, cliFailures: cliView.failures,
    cloud: cloudView.nodes.find((node) => node.id === 'node:provider:codex')!, cloudFailures: cloudView.failures,
  }
}

// A session limit hit three days ago reset hours later; the cards are healthy, not "exhausted" until the next run.
for (const updatedAt of [NOW - 3 * 24 * HOUR, NOW - 2 * HOUR]) {
  const view = cards(status(updatedAt, { usedPercent: 100, resetsAt: NOW - HOUR }, { usedPercent: 40, resetsAt: NOW + 24 * HOUR }))
  assert.equal(view.cli.health, 'online')
  assert.match(view.cli.detail, /0\.142\.5/)
  assert.deepEqual(view.cliFailures, [])
  assert.equal(view.cloud.health, 'online')
  assert.deepEqual(view.cloudFailures, [])
}

// Controls: a window still before its reset, or an exhausted weekly window beside a reset session, stays degraded.
for (const providerStatus of [
  status(NOW - HOUR, { usedPercent: 100, resetsAt: NOW + HOUR }),
  status(NOW - 2 * HOUR, { usedPercent: 100, resetsAt: NOW - HOUR }, { usedPercent: 100, resetsAt: NOW + 24 * HOUR }),
  status(NOW - 2 * HOUR, { usedPercent: 100, resetsAt: NOW - 3 * HOUR }),
]) {
  const view = cards(providerStatus)
  assert.equal(view.cli.health, 'degraded')
  assert.match(view.cliFailures[0], /^Codex: A rate-limit window is exhausted/)
  assert.equal(view.cloud.health, 'degraded')
}

console.log('node-dashboard: a rate-limit window that has since reset no longer degrades the card')
