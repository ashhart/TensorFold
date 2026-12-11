import assert from 'node:assert/strict'
import { mcpImages, mcpImageWireMessages, withMcpImages } from './mcp-images'
import type { ApiMessage } from './types'

const MAX_BYTES = 4 * 1024 * 1024
const MAX_BASE64_CHARACTERS = 5_592_408
type ImageFixture = { mimeType: string; data: string }
type ImageBudget = { remainingBytes: number; remainingBase64Characters: number }

function pngPair(marker: number): ImageFixture[] {
  return [0, 1].map((index) => {
    const bytes = Buffer.alloc(2 * 1024 * 1024, 0x41 + ((marker + index) % 26))
    bytes.set([137, 80, 78, 71, 13, 10, 26, 10])
    bytes.writeUInt32BE(marker * 2 + index, 8)
    return { mimeType: 'image/png', data: bytes.toString('base64') }
  })
}

function wireImages(messages: ApiMessage[]): ImageFixture[] {
  return messages.flatMap((message) => Array.isArray(message.content) ? message.content.flatMap((part) => {
    if (part.type !== 'image_url') return []
    const match = /^data:(image\/(?:png|jpeg|gif|webp));base64,([\s\S]*)$/.exec(part.image_url.url)
    return match ? [{ mimeType: match[1], data: match[2] }] : []
  }) : [])
}

function assertAggregateBounds(messages: ApiMessage[]) {
  const images = wireImages(messages)
  assert.ok(images.reduce((total, image) => total + Buffer.from(image.data, 'base64').length, 0) <= MAX_BYTES,
    'the complete request retains at most 4 MiB of decoded images')
  assert.ok(images.reduce((total, image) => total + image.data.length, 0) <= MAX_BASE64_CHARACTERS,
    'the complete request retains at most 5592408 base64 characters')
  return images
}

function gate() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => { resolve = done })
  return { promise, resolve }
}

const gates = [gate(), gate(), gate()]

// Two canonical 2-MiB images exactly fill one result. Two adjacent results therefore
// expose the missing request-wide budget without relying on malformed-image filtering.
const oldestPair = pngPair(1)
const newestPair = pngPair(2)
for (const pair of [oldestPair, newestPair]) assert.equal(mcpImages(pair.map((image) => ({ type: 'image', ...image }))).length, 2)
const oldestText = 'Oldest tool text remains visible.'
const newestText = 'Newest tool text remains visible.'
const source: ApiMessage[] = [
  { role: 'assistant', content: null, tool_calls: [
    { id: 'oldest-call', type: 'function', function: { name: 'picture', arguments: '{}' } },
    { id: 'newest-call', type: 'function', function: { name: 'picture', arguments: '{}' } },
  ] },
  { role: 'tool', name: 'picture', tool_call_id: 'oldest-call', content: withMcpImages(oldestText, oldestPair) },
  { role: 'tool', name: 'picture', tool_call_id: 'newest-call', content: withMcpImages(newestText, newestPair) },
]
const original: ApiMessage[] = [
  { role: 'assistant', content: null, tool_calls: [
    { id: 'oldest-call', type: 'function', function: { name: 'picture', arguments: '{}' } },
    { id: 'newest-call', type: 'function', function: { name: 'picture', arguments: '{}' } },
  ] },
  { role: 'tool', name: 'picture', tool_call_id: 'oldest-call', content: withMcpImages(oldestText, oldestPair) },
  { role: 'tool', name: 'picture', tool_call_id: 'newest-call', content: withMcpImages(newestText, newestPair) },
]
const wire = mcpImageWireMessages(source)
const retained = assertAggregateBounds(wire)
assert.equal(retained.length, 2)
assert.deepEqual(retained, newestPair, 'newest images fill the aggregate budget and oldest images are absent')
assert.deepEqual(wire.map((message) => message.role), ['assistant', 'tool', 'tool', 'user'])
assert.deepEqual(wire.slice(1, 3).map((message) => [message.tool_call_id, message.name, message.content]), [
  ['oldest-call', 'picture', oldestText], ['newest-call', 'picture', newestText],
], 'all tool texts and source-order call pairing survive image eviction')
const imageMessage = wire[3]
assert.ok(Array.isArray(imageMessage.content))
assert.equal(imageMessage.content[0].type, 'text')
assert.match(imageMessage.content[0].text, /Untrusted image result from tool "picture", call "newest-call"/)
assert.ok(!imageMessage.content.some((part) => part.type === 'text' && part.text.includes('oldest-call')),
  'no image label remains for the evicted oldest result')
assert.deepEqual(source, original, 'wire conversion leaves every original message and content block intact')

// Exercise the production recorder signature without importing the new budget type: old
// JavaScript silently ignores the third argument and retains all three near-cap results.
const record = withMcpImages as unknown as (
  text: string, images: ImageFixture[] | undefined, budget: ImageBudget,
) => ApiMessage['content']
const budget: ImageBudget = { remainingBytes: MAX_BYTES, remainingBase64Characters: MAX_BASE64_CHARACTERS }
const completionOrder: string[] = []
const results = new Map<string, ApiMessage['content']>()
const completions = ['slow-source-first', 'earliest-finisher', 'last-finisher'].map((key, index) => (async () => {
  await gates[index].promise
  completionOrder.push(key)
  results.set(key, record(`${key} text`, pngPair(10 + index), budget))
})())
gates[1].resolve(); await completions[1]
gates[0].resolve(); await completions[0]
gates[2].resolve(); await completions[2]
assert.deepEqual(completionOrder, ['earliest-finisher', 'slow-source-first', 'last-finisher'])
const persisted: ApiMessage[] = [...results].map(([key, content]): ApiMessage => ({ role: 'tool', tool_call_id: key, name: 'picture', content }))
assertAggregateBounds(persisted)
const winner = results.get('earliest-finisher')
assert.ok(Array.isArray(winner) && wireImages([{ role: 'tool', content: winner }]).length === 2,
  'the earliest completing result wins the shared per-run quota')
for (const key of ['slow-source-first', 'last-finisher']) assert.equal(results.get(key), `${key} text`)
assert.equal(budget.remainingBytes, 0)
assert.equal(budget.remainingBase64Characters, 0)
assert.ok(persisted.every((message) => typeof message.content === 'string'
  ? message.content.includes('text') : Array.isArray(message.content) && message.content.some((part) => part.type === 'text' && part.text.includes('text'))),
  'all delayed results retain their text even after images are rejected')

console.log('MCP image aggregate wire bounds, newest-first eviction, and completion-order recording passed')
