import assert from 'node:assert/strict'
import { modelChoicesForProvider, providerModelGroups, resolveProviderModel } from './provider-accounts'
import type { Provider } from './types'

const ollama = (models: string[]) => ({
  id: 'ollama',
  name: 'Ollama',
  kind: 'local',
  source: 'ollama',
  transport: 'chat-completions',
  baseUrl: 'http://127.0.0.1:11434/v1',
  models,
}) as unknown as Provider

const tagged = ['qwen3-embedding:0.6b', 'snowflake-arctic-embed:latest', 'granite-embedding:278m', 'whisper:latest', 'bge-reranker:v2']

// Ollama lists models as name:tag, so an embedding, rerank or whisper model ends its keyword at the colon.
{
  const provider = ollama([...tagged, 'llama3.2:latest', 'nomic-embed-text'])
  assert.deepEqual(providerModelGroups(provider).map((group) => group.models), [['llama3.2:latest']])
  assert.deepEqual(modelChoicesForProvider(provider), ['llama3.2:latest'])
}

// The first chat model, not a tagged embedding model listed before it, is the default.
assert.equal(resolveProviderModel(ollama(['qwen3-embedding:0.6b', 'llama3.2:latest'])), 'llama3.2:latest')

// Version and revision suffixes end the keyword too.
assert.deepEqual(providerModelGroups(ollama(['jina-embeddings.v3', 'text-embedding@001', 'qwen3:8b']))[0].models, ['qwen3:8b'])

// Chat models whose names merely contain a keyword-like word stay selectable.
{
  const chat = ['qwen3:8b', 'gemma3:4b', 'embeddable-chat:7b', 'whisperwind:latest', 'llama3.2:latest']
  assert.deepEqual(providerModelGroups(ollama(chat))[0].models, chat)
}

console.log('provider-accounts non-chat tags: ok')
