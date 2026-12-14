import assert from 'node:assert/strict'
import { mcpOpenAiChatBody, withMcpImages } from './mcp-images'
import type { ApiMessage } from './types'

function image(marker: number) {
  return { mimeType: 'image/png', data: Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, marker]).toString('base64') }
}

function block(marker: number) {
  const value = image(marker)
  return { type: 'image_url' as const, image_url: { url: `data:${value.mimeType};base64,${value.data}` } }
}

function tool(callId: string, markers: number[]): ApiMessage {
  return { role: 'tool', name: 'picture', tool_call_id: callId, content: withMcpImages(`${callId} text`, markers.map(image)) }
}

function request(messages: ApiMessage[]) {
  return mcpOpenAiChatBody({ model: 'fixture', messages, wantUsage: false }).messages
}

function markers(messages: ApiMessage[]) {
  return messages.flatMap((message) => Array.isArray(message.content) ? message.content.flatMap((part) => {
    if (part.type !== 'image_url') return []
    return [Buffer.from(part.image_url.url.split(',')[1], 'base64')[8]]
  }) : [])
}

const adjacent = request([
  { role: 'assistant', content: null, tool_calls: [
    { id: 'older', type: 'function', function: { name: 'picture', arguments: '{}' } },
    { id: 'newer', type: 'function', function: { name: 'picture', arguments: '{}' } },
  ] },
  tool('older', [1, 2, 3]),
  tool('newer', [4, 5, 6]),
])
assert.deepEqual(markers(adjacent), [3, 4, 5, 6], 'adjacent 3+3 results retain only four newest-first images')
assert.deepEqual(adjacent.filter((message) => message.role === 'tool').map((message) => message.content), ['older text', 'newer text'])

function assertNoMcpIdentity(source: ApiMessage[], expected: number[], label: string) {
  const original = structuredClone(source)
  const actual = request(source)
  assert.deepEqual(actual, original, label)
  assert.deepEqual(source, original, `${label}; source messages are not mutated`)
  assert.deepEqual(markers(actual), expected, `${label}; every image is unchanged`)
}

assertNoMcpIdentity([], [], 'an empty default request remains unchanged')
assertNoMcpIdentity([
  { role: 'system', content: 'Answer briefly.' },
  { role: 'user', content: 'No images here.' },
  { role: 'assistant', content: 'Understood.' },
], [], 'a default request without images remains unchanged')
assertNoMcpIdentity([
  { role: 'user', content: [{ type: 'text', text: 'No image blocks.' }] },
], [], 'a default request with zero image blocks remains unchanged')
assertNoMcpIdentity([
  { role: 'user', content: [{ type: 'text', text: 'One composer image.' }, block(1)] },
], [1], 'a default request with one image remains unchanged')

const composerSource: ApiMessage[] = [
  tool('four-image-result', [1, 2, 3, 4]),
  { role: 'user', content: [{ type: 'text', text: 'Inspect my image too.' }, block(9)] },
]
const composerOriginal = structuredClone(composerSource)
const composer = request(composerSource)
assert.deepEqual(markers(composer), [1, 2, 3, 4, 9], 'composer images neither consume the MCP allowance nor lose MCP images')
assert.equal(composer.at(-1), composerSource.at(-1), 'the composer message is preserved by identity')
assert.deepEqual(composerSource, composerOriginal, 'request selection never mutates stored messages')

assert.deepEqual(markers(request([tool('exactly-four', [1, 2, 3, 4])])), [1, 2, 3, 4], 'exactly four MCP images remain at the boundary')
assert.deepEqual(markers(request([
  { role: 'user', content: [{ type: 'text', text: 'Four composer images.' }, block(5), block(6), block(7), block(8)] },
  tool('one-new-image', [1]),
])), [5, 6, 7, 8, 1], 'four composer images do not consume the MCP allowance')
assertNoMcpIdentity([
  { role: 'user', content: [{ type: 'text', text: 'Five composer images.' }, block(1), block(2), block(3), block(4), block(5)] },
], [1, 2, 3, 4, 5], 'a default request with five images reaches the model unchanged')
assertNoMcpIdentity([
  { role: 'user', content: [block(1), block(2), block(3)] },
  { role: 'user', content: [block(4), block(5)] },
], [1, 2, 3, 4, 5], 'five images across composer messages reach the model unchanged')

console.log('MCP image count bounds and unchanged no-MCP requests passed')
