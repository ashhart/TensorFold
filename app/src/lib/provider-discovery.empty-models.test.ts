// Run: jiti src/lib/provider-discovery.empty-models.test.ts
import assert from 'node:assert/strict'
import { buildDiscoveredProvider, mergeDiscoveredProvider } from './provider-discovery'
import type { Provider, ProviderDiscovery } from './types'

const baseUrl = 'http://127.0.0.1:11434/v1'
// The host reports found with no models for an Ollama with nothing pulled or an LM Studio with nothing loaded.
const empty: ProviderDiscovery = { kind: 'ollama', found: true, name: 'Ollama', source: 'ollama', baseUrl, apiKey: 'ollama', models: [], defaultModel: null, configPath: null,
  message: 'Discovered Ollama, but no models are installed.' }
const existing: Provider = {
  id: 'p1', name: 'Ollama', transport: 'chat-completions', auth: 'api-key', kind: 'local', source: 'ollama', baseUrl, apiKey: 'ollama', models: ['qwen3:8b', 'gemma3:4b'],
}

// The add flow (no provider id, no seed) re-discovers the configured endpoint and keeps its saved models.
const added = mergeDiscoveredProvider([existing], buildDiscoveredProvider(empty, 'new-id', null))
assert.equal(added.created, false)
assert.deepEqual(added.target.models, ['qwen3:8b', 'gemma3:4b'], 'the saved models are not replaced by the local-model placeholder')

// It matches Discover on the provider's own row, which already kept them.
const seeded = mergeDiscoveredProvider([existing], buildDiscoveredProvider(empty, 'p1', existing), 'p1')
assert.deepEqual(seeded.target.models, ['qwen3:8b', 'gemma3:4b'])
assert.deepEqual(added.providers, seeded.providers)

// Controls: a new endpoint or a provider without saved models gets the placeholder; found models always win.
const fresh = mergeDiscoveredProvider([existing], buildDiscoveredProvider({ ...empty, baseUrl: 'http://127.0.0.1:1234/v1', source: 'lmstudio' }, 'new-id', null))
assert.equal(fresh.created, true)
assert.deepEqual(fresh.target.models, ['local-model'])
assert.deepEqual(fresh.providers[1], fresh.target)
const bare = { ...existing, models: [] }
assert.deepEqual(mergeDiscoveredProvider([bare], buildDiscoveredProvider(empty, 'new-id', null)).target.models, ['local-model'])
assert.deepEqual(mergeDiscoveredProvider([bare], buildDiscoveredProvider(empty, 'p1', bare), 'p1').target.models, ['local-model'])
const found = buildDiscoveredProvider({ ...empty, models: ['llama3.2:3b'] }, 'new-id', null)
assert.equal(mergeDiscoveredProvider([], found).target, found)
assert.deepEqual(mergeDiscoveredProvider([existing], found).target.models, ['llama3.2:3b'])

console.log('provider-discovery: an endpoint that lists no models keeps the saved models in the add flow')
