// Run: ./node_modules/.bin/jiti electron/main/host/context-limit.local-threshold.test.ts
import assert from 'node:assert/strict'
import type { Provider } from '../../agent/types'
import { computeContextLimit } from './context-limit'

const local: Provider = { id: 'p-local', name: 'Local', baseUrl: 'http://localhost:11434', apiKey: '', models: [], kind: 'local' }
const raised = { cloudLimit: 128_000, localLimit: 64_000, localContextLimitExplicit: true }

// Settings → Local model threshold goes up to 256k; a raised value applies up to the model's own window.
assert.equal(computeContextLimit(local, 'llama3.1:8b', raised), 64_000, 'a 128k-window local model honours a 64k threshold')
assert.equal(computeContextLimit(local, 'qwen2.5-coder:32b', raised), 27_852, 'a 32k-window model is capped by its window')
assert.equal(computeContextLimit(local, 'my-local-model', raised), 64_000, 'an unknown local model uses the threshold the user set')
assert.equal(computeContextLimit(local, 'my-local-model', { ...raised, override: 128_000 }), 64_000, 'as the run override already did')

// Controls: the default local threshold, a size in the name, and a small known window still cap the trigger.
const defaults = { cloudLimit: 128_000, localLimit: 24_000 }
assert.equal(computeContextLimit(local, 'llama3.1:8b', defaults), 24_000)
assert.equal(computeContextLimit(local, 'my-local-model', defaults), 24_000)
assert.equal(computeContextLimit(local, 'my-local-model-8k', raised), 6_000)
assert.equal(computeContextLimit(local, 'llama-2-7b', raised), 4_000)
assert.equal(computeContextLimit(local, 'llama3.1:8b', { ...raised, localLimit: 12_000 }), 12_000)

console.log('context limit: a raised local model threshold is not capped at 24k')
