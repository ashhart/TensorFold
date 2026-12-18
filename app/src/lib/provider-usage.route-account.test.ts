// Run: jiti src/lib/provider-usage.route-account.test.ts
import assert from 'node:assert/strict'
import { providerUsageSummary } from './provider-usage'
import type { ModelRouterSnapshot, Provider } from './types'

const provider = { id: 'codex-cli', name: 'Codex', kind: 'cloud', accounts: [{ id: 'work', name: 'Work', kind: 'subscription' }] } as unknown as Provider
const cooldown = (accountId: string | null, accountName: string, kind = 'quota_exhausted') => ({ providerId: 'codex-cli', providerName: 'Codex',
  providerKind: 'cloud', providerTransport: 'codex-cli', accountId, accountName, accountKind: accountId ? 'subscription' : 'provider-default',
  model: 'gpt-5.5', kind, observedAt: Date.now(), resetAt: Date.now() + 3_600_000, source: 'fixture' })
const snapshot = (...rows: unknown[]) => ({ generatedAt: Date.now(), activeCooldowns: rows, recentlyReset: [], history: [] }) as unknown as ModelRouterSnapshot

// The composer passes null for the provider's own login; the router pauses it only for a null-account cooldown.
const workOnly = snapshot(cooldown('work', 'Work'))
const defaultRoute = providerUsageSummary(provider, null, 'gpt-5.5', null, workOnly)
assert.equal(defaultRoute.route, 'Ready', "another account's quota does not mark the default route exhausted")
assert.equal(defaultRoute.routeTone, 'good')
assert.equal(providerUsageSummary(provider, undefined, 'gpt-5.5', null, workOnly).route, 'Ready')

// Controls: the named account sees its own cooldown, and the default route sees a null-account one.
const work = providerUsageSummary(provider, 'work', 'gpt-5.5', null, workOnly)
assert.equal(work.route, 'Quota')
assert.match(work.routeDetail, /^Work · resets /)
const both = snapshot(cooldown('work', 'Work'), cooldown(null, 'default', 'rate_limit'))
assert.equal(providerUsageSummary(provider, null, 'gpt-5.5', null, both).route, 'Cooling', 'the default route reads its own cooldown')
assert.match(providerUsageSummary(provider, null, 'gpt-5.5', null, both).routeDetail, /^default · /)
assert.equal(providerUsageSummary(provider, 'work', 'gpt-5.5', null, both).route, 'Quota')
assert.equal(providerUsageSummary(provider, 'other', 'gpt-5.5', null, both).route, 'Ready')

console.log('provider usage: the route pill reads only the selected account’s failover cooldown')
