// Run: jiti src/lib/run-recovery.context-size.test.ts
import assert from 'node:assert/strict'
import { runRecovery } from './run-recovery'

// Context overflows as llama.cpp and Gemini word them; the host classifier already treats these as context errors.
const overflows = [
  'HTTP 400 Bad Request: {"error":{"code":400,"message":"request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error"}}',
  'Provider error: the request exceeds the available context size, try increasing it',
  'HTTP 400 Bad Request: {"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}',
]
for (const text of overflows) {
  const recovery = runRecovery(text)
  assert.equal(recovery.title, 'This conversation is too large', text)
  assert.equal(recovery.destination, 'models')
}

// Unrelated failures keep their own cards.
assert.equal(runRecovery('Provider error: failed to load model, try increasing the context size setting').title, 'The run could not finish')
assert.equal(runRecovery('HTTP 429: rate limit exceeded').title, 'Provider limit reached')

console.log('run-recovery: llama.cpp and Gemini context overflows offer the conversation-too-large recovery')
