import assert from 'node:assert/strict'
import { getModelContextWindow, recommendedCompactionThreshold } from './model-context-windows'

const cases: Array<[string, number]> = [
  ['phi-3-mini-4k-instruct', 4_096],
  ['microsoft/Phi-3-mini-4k-instruct', 4_096],
  ['phi3:3.8b-mini-4k-instruct-q4_K_M', 4_096],
  ['phi-3-small-8k-instruct', 8_192],
  ['phi-3-medium-4k-instruct', 4_096],
  ['phi-3-mini-128k-instruct', 128_000],
  ['gpt-4-32k', 32_768],
  ['gpt-3.5-turbo-16k', 16_384],
  ['llama-2-7b-32k-instruct', 4_096],
  ['gpt-4o-2024-08-06', 128_000],
  ['my-custom-7b-4k', 4_000],
]
for (const [model, window] of cases) assert.equal(getModelContextWindow(model), window, model)
assert.equal(recommendedCompactionThreshold(getModelContextWindow('phi-3-mini-4k-instruct')!), 4_000)
