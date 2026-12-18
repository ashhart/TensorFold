import assert from 'node:assert/strict'
import { isAiGatewayProvider } from './model-gateway.ts'

const custom = (name: string, baseUrl: string) => ({ name, baseUrl, source: undefined })

// Other products called "AI Gateway" serve their own model list, not Vercel's.
assert.equal(isAiGatewayProvider(custom('Cloudflare AI Gateway', 'https://gateway.ai.cloudflare.com/v1/acct/gw/openai')), false)
assert.equal(isAiGatewayProvider(custom('Kong AI Gateway', 'https://kong.example.net/openai/v1')), false)
assert.equal(isAiGatewayProvider(custom('AI Gateway', 'http://localhost:4000/v1')), false)

// Vercel's gateway is still found by host, by name or by source.
assert.equal(isAiGatewayProvider(custom('Gateway', 'https://ai-gateway.vercel.sh/v1')), true)
assert.equal(isAiGatewayProvider(custom('Vercel AI Gateway', 'https://proxy.example.net/v1')), true)
assert.equal(isAiGatewayProvider(custom('vercel gateway', 'https://proxy.example.net/v1')), true)
assert.equal(isAiGatewayProvider({ ...custom('Team models', 'https://proxy.example.net/v1'), source: 'ai-gateway' }), true)
console.log('model-gateway: only Vercel AI Gateway is detected')
