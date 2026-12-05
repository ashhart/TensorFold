import assert from 'node:assert/strict'
import { McpSseLines } from './mcp-http-reply'

const split = new McpSseLines()
const got = [...split.push('data: a\r'), ...split.push('\ndata: b\n\r\n'), ...split.push('x\ry'), ...split.push('\n')]
assert.deepEqual(got, ['data: a', 'data: b', '', 'x', 'y'], 'CR, LF and CRLF end lines, also when a CRLF is split across chunks')

// A server that sends one long line in small chunks cannot make the reader rescan what it has already read.
const long = new McpSseLines(), chunk = 'a'.repeat(64)
let total = 0
for (let i = 0; i < 8192; i++) {
  assert.deepEqual(long.push(chunk), [])
  total += chunk.length
}
assert.deepEqual(long.push('\n'), ['a'.repeat(total)])
assert.equal(long.scanned, total + 1, 'each character is scanned once')
console.log('MCP event-stream lines: line ends across chunks, one scan per character')
