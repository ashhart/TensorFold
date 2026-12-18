import assert from 'node:assert/strict'
import { classifyApiError } from './api-error-classifier'

const llamaBody = '{"error":{"code":400,"message":"request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error"}}'
const overflows = [
  Object.assign(new Error(`HTTP 400 Bad Request: ${llamaBody}`), { status: 400 }),
  new Error('Provider error: request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it'),
  new Error('Provider error: the request exceeds the available context size, try increasing it'),
  Object.assign(new Error('HTTP 400 Bad Request: {"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}'), { status: 400 }),
]
for (const error of overflows) {
  const c = classifyApiError(error)
  assert.equal(c.category, 'context-overflow', error.message)
  assert.equal(c.shouldCompress, true)
  assert.equal(c.retryable, false)
}
assert.equal(classifyApiError(new Error('Provider error: failed to load model, try increasing the context size setting')).category, 'unknown')
assert.equal(classifyApiError(Object.assign(new Error('HTTP 503 Service Unavailable: loading model'), { status: 503 })).category, 'transient')
