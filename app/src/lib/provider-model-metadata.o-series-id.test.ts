import assert from 'node:assert/strict'
import { modelContextWindowTokens, providerEffortOptions, providerFamily, providerIconName, providerModelCapabilities } from './provider-model-metadata.ts'

// Providers added in settings get random ids such as "p_k7o3ab"; about one in a hundred holds "o1", "o3" or "o4".
const anthropic: any = { id: 'p_k7o3ab', name: 'Anthropic', baseUrl: 'https://api.anthropic.com/v1', kind: 'cloud', models: ['claude-opus-4'] }
const deepseek: any = { id: 'p_xo1abc', name: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1', kind: 'cloud', models: ['deepseek-chat'] }

// Such an id does not turn a Claude provider into an OpenAI one, nor give an unknown model the o-series window.
{
  assert.equal(providerFamily(anthropic, 'claude-opus-4'), 'claude')
  assert.equal(providerIconName(anthropic, 'claude-opus-4'), 'spark')
  assert.deepEqual(providerModelCapabilities(anthropic, 'claude-opus-4').contextWindowOptions.map((option) => option.value), ['200k', '1m'])
  assert.equal(providerFamily({ ...anthropic, id: 'p_4o4zz1' }, 'claude-sonnet-4'), 'claude')
  assert.equal(providerFamily(deepseek, 'deepseek-chat'), 'generic')
  assert.equal(modelContextWindowTokens(deepseek, 'deepseek-chat'), null)
  assert.equal(providerFamily({ ...deepseek, name: 'Studio3' }, 'deepseek-chat'), 'generic')
}

// Controls: o-series model ids still read as OpenAI, bare or routed, and keep their 128k window.
{
  const router: any = { id: 'p_abcdef', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', kind: 'cloud', source: 'openrouter' }
  for (const model of ['o1', 'o3', 'o4-mini', 'o1-preview', 'o3-pro', 'openai/o4-mini', 'openai/o3']) {
    assert.equal(providerFamily(router, model), 'openai', `${model} is an OpenAI model`)
    assert.equal(modelContextWindowTokens(router, model), 128_000, `${model} has the o-series window`)
  }
  assert.deepEqual(providerEffortOptions(router, 'o3').map((option) => option.value), providerEffortOptions(router, 'gpt-4o').map((option) => option.value))
  assert.equal(providerFamily(router, 'gpt-4o'), 'openai')
  assert.equal(modelContextWindowTokens(router, 'gpt-4.1'), 128_000)
  assert.equal(providerFamily(router, 'qwen/qwen3-coder:free'), 'generic')
}

console.log('provider metadata: a random provider id holding o1/o3/o4 is not read as the OpenAI o-series')
