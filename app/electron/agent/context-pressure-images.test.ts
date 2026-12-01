import assert from 'node:assert/strict'
import { toolPressureTokens } from './context-pressure'
import type { ApiMessage } from './types'

const text = 'x'.repeat(4000)
const plain: ApiMessage = { role: 'tool', tool_call_id: 'a', content: text }
const imaged: ApiMessage = { role: 'tool', tool_call_id: 'a', content: [{ type: 'text', text },
  { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } }] }
assert.equal(toolPressureTokens([plain]), 1000)
assert.equal(toolPressureTokens([imaged]), 1000 + 1024, 'an image-bearing result counts its text and about 1,000 tokens an image')
console.log('Context pressure counts tool text characters and images, not message parts')
