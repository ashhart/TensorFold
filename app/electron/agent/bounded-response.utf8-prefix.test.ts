import assert from 'node:assert/strict'
import { readResponseTextPrefix } from './bounded-response.ts'

const streamed = (...parts: string[]) => {
  const chunks = parts.map((part) => Buffer.from(part, 'latin1'))
  return new Response(new ReadableStream({ pull(c) { const next = chunks.shift(); if (next) c.enqueue(next); else c.close() } }))
}

// A cap that falls inside a character ends the preview before it, without a U+FFFD.
assert.equal(await readResponseTextPrefix(new Response('abcé'), 4), 'abc')
assert.equal(await readResponseTextPrefix(new Response('日本語'), 7), '日本')
assert.equal(await readResponseTextPrefix(new Response('日本語'), 9), '日本語')

// A body read to its end still keeps its own invalid trailing bytes as U+FFFD.
assert.equal(await readResponseTextPrefix(streamed('ok', '\xe6'), 100), 'ok�')
console.log('bounded-response: a byte-capped prefix ends on a whole character')
