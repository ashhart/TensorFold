import assert from 'node:assert/strict'
import { modelChoicesForProvider, providerModelGroups, resolveProviderModel } from './provider-accounts'
import type { Provider } from './types'

const ollama = (models: string[]) => ({
  id: 'ollama', name: 'Ollama', kind: 'local', source: 'ollama', transport: 'chat-completions', baseUrl: 'http://127.0.0.1:11434/v1', models,
}) as unknown as Provider

// The host sorts local model ids, so "embeddinggemma" came before "gemma3" and became the default chat model.
{
  const provider = ollama(['embeddinggemma:latest', 'gemma3:4b', 'llama3.2:latest', 'snowflake-arctic-embed2:568m'])
  assert.deepEqual(modelChoicesForProvider(provider), ['gemma3:4b', 'llama3.2:latest'])
  assert.deepEqual(providerModelGroups(provider).map((group) => group.models), [['gemma3:4b', 'llama3.2:latest']])
  assert.equal(resolveProviderModel(provider), 'gemma3:4b', 'a new chat does not default to an embedding model')
  assert.equal(resolveProviderModel(ollama(['embeddinggemma:300m', 'qwen3:8b']), null, 'embeddinggemma:300m'), 'qwen3:8b')
  assert.deepEqual(modelChoicesForProvider(ollama(['embeddinggemma', 'snowflake-arctic-embed2', 'qwen3:8b'])), ['qwen3:8b'])
}

// Controls: other embedding names stay hidden, and chat models with keyword-like names stay selectable.
{
  const hidden = ['qwen3-embedding:0.6b', 'snowflake-arctic-embed:latest', 'nomic-embed-text', 'mxbai-embed-large:latest', 'bge-reranker:v2', 'whisper:latest']
  assert.deepEqual(modelChoicesForProvider(ollama([...hidden, 'qwen3:8b'])), ['qwen3:8b'])
  const chat = ['qwen3:8b', 'gemma3:4b', 'embeddable-chat:7b', 'whisperwind:latest', 'llama3.2:latest', 'gemma2:2b']
  assert.deepEqual(modelChoicesForProvider(ollama(chat)), chat)
}

console.log('provider-accounts: embeddinggemma and numbered embed models are not offered as chat models')
