import assert from 'node:assert/strict'
import { buildNodeDashboard } from './node-dashboard'
import type { CliToolStatus, PersistedProviderStatus, Provider } from './types'

const NOW = 1_800_000_000_000
const local = { activeJobs: 0, pendingApprovals: 0, terminals: { total: 0, running: 0, attention: 0 } }
const provider = (id: string) => ({ id, name: id, kind: 'cloud', apiKey: 'key', models: [] }) as unknown as Provider
const status = (entries: Record<string, { primary?: number; secondary?: number }>): PersistedProviderStatus => ({
  version: 1,
  statuses: Object.fromEntries(Object.entries(entries).map(([id, windows]) => [`${id}:default`, {
    providerId: id, accountId: null, updatedAt: NOW - 1000,
    raw: {
      primary: windows.primary === undefined ? null : { usedPercent: windows.primary, resetsAt: NOW + 3_600_000, windowDurationMins: 300 },
      secondary: windows.secondary === undefined ? null : { usedPercent: windows.secondary, resetsAt: NOW + 86_400_000, windowDurationMins: 10_080 },
      planType: 'pro', limitName: null,
    },
  }])),
})

const dashboard = buildNodeDashboard({
  now: NOW,
  local,
  providers: ['session', 'weekly', 'busy', 'quiet'].map(provider),
  providerStatus: status({ session: { primary: 100, secondary: 40 }, weekly: { primary: 10, secondary: 100 }, busy: { primary: 99, secondary: 99 }, quiet: {} }),
})
const health = (id: string) => dashboard.nodes.find((node) => node.id === `node:provider:${id}`)?.health

// The host persists codex windows as usedPercent, so an exhausted session or weekly window degrades the provider.
assert.equal(health('session'), 'degraded')
assert.equal(health('weekly'), 'degraded')
assert.ok(dashboard.failures.some((line) => line.startsWith('session: A rate-limit window is exhausted')))
assert.ok(dashboard.failures.some((line) => line.startsWith('weekly: A rate-limit window is exhausted')))

// Windows below the limit, or a snapshot without windows, keep the provider online.
assert.equal(health('busy'), 'online')
assert.equal(health('quiet'), 'online')
assert.equal(dashboard.failures.length, 2)

const codexProvider = (id: string): Provider => ({ ...provider(id), transport: 'codex-cli' })
const cli = (providerIds: string[], installed = true): CliToolStatus => ({
  id: 'codex', name: 'Codex', short: 'codex', command: 'codex', color: '#000000', icon: 'terminal',
  builtin: true, installed, effectiveCommand: installed ? 'codex' : null, version: '0.142.5', providerIds,
})
const cliDashboard = (windows: Record<string, { primary?: number; secondary?: number }>, installed = true) => buildNodeDashboard({
  now: NOW, local, providers: ['work', 'personal'].map(codexProvider),
  providerStatus: status(windows), cliTools: [cli(['work', 'personal'], installed)],
})

// The live Codex transport skips cloud cards; exhaustion must appear on its installed CLI card.
for (const windows of [{ primary: 100, secondary: 40 }, { primary: 10, secondary: 100 }, { primary: 101 }]) {
  const view = cliDashboard({ work: { primary: 10 }, personal: windows })
  assert.equal(view.nodes.some((node) => node.kind === 'cloud-provider'), false)
  assert.equal(view.nodes.find((node) => node.id === 'node:cli:codex')?.health, 'degraded')
  assert.equal(view.failures.length, 1)
  assert.match(view.failures[0], /^Codex: A rate-limit window is exhausted/)
}

// An unrelated exhausted provider cannot degrade this CLI; absent and below-limit windows remain healthy.
const healthyWindows: Record<string, { primary?: number; secondary?: number }>[] = [
  {}, { work: {} }, { work: { primary: 99, secondary: 99 }, other: { primary: 100 } },
]
for (const windows of healthyWindows) {
  const view = cliDashboard(windows)
  const card = view.nodes.find((node) => node.id === 'node:cli:codex')!
  assert.equal(card.health, 'online')
  assert.match(card.detail, /0\.142\.5/)
  assert.equal(view.failures.length, 0)
}
const missing = cliDashboard({ personal: { secondary: 100 } }, false)
assert.equal(missing.nodes.find((node) => node.id === 'node:cli:codex')?.health, 'offline')
assert.match(missing.failures[0], /Codex is not installed/)
console.log('node-dashboard usedPercent: ok')
