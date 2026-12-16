import assert from 'node:assert/strict'
import type { Provider } from '../../lib/types'
import { providerHealthSignal } from './provider'

const provider = (transport: string, apiKey = '') => ({ id: transport, name: transport, kind: 'cloud', transport, baseUrl: '', apiKey, models: ['model-a'] }) as unknown as Provider
for (const transport of ['pi-cli', 'cursor-cli', 'gemini-cli', 'codex-cli']) {
  const health = providerHealthSignal(provider(transport), 'model-a', null)
  assert.equal(health.value, 'Configured', `A ${transport} provider that signs in through its CLI is not flagged as needing a key`)
  assert.equal(health.tone, 'normal')
  assert.equal(health.detail, 'CLI not probed here')
}
const keyless = providerHealthSignal(provider('openai'), 'model-a', null)
assert.deepEqual([keyless.value, keyless.tone], ['Needs key', 'critical'], 'an API provider without a key still needs one')
assert.equal(providerHealthSignal(provider('openai', 'secret'), 'model-a', null).detail, 'Key present, no live probe')
console.log('PASS CLI-login providers report configured health without an API key; API providers still need one')
