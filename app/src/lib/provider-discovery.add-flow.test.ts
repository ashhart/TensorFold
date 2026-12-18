import assert from 'node:assert/strict'
import { buildDiscoveredProvider, mergeDiscoveredProvider } from './provider-discovery'
import type { Provider, ProviderDiscovery } from './types'

const baseUrl = 'http://127.0.0.1:8000/v1'
const discovered: ProviderDiscovery = { kind: 'omlx', found: true, name: 'oMLX', source: 'omlx', baseUrl, apiKey: 'fresh-key', models: ['m2', 'm3'], defaultModel: 'm2', configPath: null, message: 'ok' }
const existing: Provider = {
  id: 'p1', name: 'Studio node', transport: 'chat-completions', auth: 'api-key', kind: 'local', source: 'omlx', baseUrl, apiKey: 'old-key',
  models: ['m1'], remoteCompute: true, discoveredModels: ['m1'], defaultAccountId: 'acc-1', spendBudget: { enabled: true, limitUsd: 5 },
  accounts: [{ id: 'acc-1', name: 'Team', kind: 'api-key', enabled: true, createdAt: 1, updatedAt: 2 }], secretRotations: { apiKey: 1_700_000_000_000 },
}

// The add flow (no provider id, no seed) re-discovers an endpoint that is already configured.
const built = buildDiscoveredProvider(discovered, 'new-id', null)
const result = mergeDiscoveredProvider([existing], built)
assert.equal(result.created, false)
assert.equal(result.providers.length, 1)
const merged = result.providers[0]
assert.equal(merged, result.target)
assert.equal(merged.id, 'p1')
assert.equal(merged.name, 'Studio node')
assert.deepEqual(merged.models, ['m2', 'm3'])
assert.equal(merged.apiKey, 'fresh-key')
assert.equal(merged.remoteCompute, true)
assert.equal(merged.defaultAccountId, 'acc-1')
assert.deepEqual(merged.accounts, existing.accounts)
assert.deepEqual(merged.spendBudget, existing.spendBudget)
assert.deepEqual(merged.secretRotations, existing.secretRotations)
assert.deepEqual(merged.discoveredModels, ['m1'])

// The seeded path (Discover on an existing row) already carried these fields and is unchanged.
const seeded = mergeDiscoveredProvider([existing], buildDiscoveredProvider(discovered, 'p1', existing), 'p1').providers[0]
assert.deepEqual(seeded, merged)

console.log('provider-discovery add-flow merge keeps the existing provider settings')
