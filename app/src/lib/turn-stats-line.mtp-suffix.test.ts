import assert from 'node:assert/strict'
import { repoDisplayName, statsModelLabel } from './turn-stats-line'
import type { Provider } from './types'

const engine = { id: 'tensorfold', source: 'tensorfold', transport: 'chat-completions' } as Provider

// The catalog's Flash Next checkpoint ends in -MTP (multi-token drafting), a format tag, not part of the name.
assert.equal(repoDisplayName('TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP'), 'Qwen3.8 Flash Next')
assert.equal(repoDisplayName('TensorFold/Qwen3.8-Flash-Next-mlx-6bit-mtp'), 'Qwen3.8 Flash Next')
assert.equal(statsModelLabel('TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP', engine), 'Qwen3.8 Flash Next')

// Only a trailing tag is dropped: a name that merely contains the letters keeps them.
assert.equal(repoDisplayName('acme/MTP-Coder-7B'), 'MTP Coder 7B')
assert.equal(repoDisplayName('acme/Smtp-Agent'), 'Smtp Agent')
assert.equal(repoDisplayName('TensorFold/Qwen3.8-27B-MLX-4bit'), 'Qwen3.8 27B')
assert.equal(repoDisplayName('mlx-community/Qwen3.5-2B-MLX-4bit'), 'Qwen3.5 2B')

console.log('turn-stats-line: -MTP is dropped from a repo display name')
