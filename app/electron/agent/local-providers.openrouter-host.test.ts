import assert from 'node:assert/strict'
import { isOpenRouterProvider } from './local-providers.ts'
import type { Provider } from './types'

const custom = (baseUrl: string): Provider => ({ id: 'p1', name: 'Gateway', baseUrl, apiKey: '', models: [], kind: 'cloud' })

// Only openrouter.ai and its subdomains are OpenRouter; a host that merely ends in the same letters is not.
assert.equal(isOpenRouterProvider(custom('https://openrouter.ai/api/v1')), true)
assert.equal(isOpenRouterProvider(custom('https://eu.openrouter.ai/api/v1')), true)
assert.equal(isOpenRouterProvider(custom('https://openrouter.ai./api/v1')), true)
assert.equal(isOpenRouterProvider(custom('https://notopenrouter.ai/v1')), false)
assert.equal(isOpenRouterProvider(custom('https://my-openrouter.ai/v1')), false)
assert.equal(isOpenRouterProvider(custom('https://openrouter.ai.example.net/v1')), false)
assert.equal(isOpenRouterProvider({ ...custom('https://gateway.example.net/v1'), source: 'openrouter' }), true)
console.log('local-providers: OpenRouter is matched by host, not by suffix')
