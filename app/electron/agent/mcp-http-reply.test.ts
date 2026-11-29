import assert from 'node:assert/strict'
import { readMcpHttpReply } from './mcp-http-reply'

function response(chunks: Uint8Array[], media = 'text/event-stream'): Response {
  return new Response(new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk)
      controller.close()
    },
  }), { headers: { 'Content-Type': media } })
}

function heldResponse(chunks: Uint8Array[]): Response {
  return new Response(new ReadableStream({
    start(controller) { for (const chunk of chunks) controller.enqueue(chunk) },
  }), { headers: { 'Content-Type': 'text/event-stream' } })
}

async function main() {
  const longLength = 8192
  const wire = ':' + 'x'.repeat(longLength) + '\r\n\r\n'
    + 'data: {"jsonrpc":"2.0",\r\n'
    + 'data: "id":7,"result":{"text":"hello ✓"}}\r\n'
    + '\r\n'
  const chunks = Array.from(Buffer.from(wire), (byte) => Uint8Array.of(byte))
  const scanStats = { visitedCodeUnits: 0 }
  const received: unknown[] = []
  const result = await readMcpHttpReply(response(chunks), 7, async (message) => { received.push(message) },
    new AbortController().signal, scanStats)
  assert.deepEqual(result, { text: 'hello ✓' })
  assert.deepEqual(received, [])
  assert.ok(scanStats.visitedCodeUnits > longLength, 'scan instrumentation must observe real work')
  assert.ok(scanStats.visitedCodeUnits <= 2 * wire.length,
    `unfinished-line scanning must be linear, visited ${scanStats.visitedCodeUnits} code units`)

  const json = '{"jsonrpc":"2.0","id":7,"result":{"text":"counted ✓"}}'
  let observedBytes = 0
  const counted = await readMcpHttpReply(response(Array.from(Buffer.from(json), (byte) => Uint8Array.of(byte)), 'application/json'),
    7, async () => {}, new AbortController().signal, undefined, (count) => { observedBytes += count })
  assert.deepEqual(counted, { text: 'counted ✓' })
  assert.equal(observedBytes, Buffer.byteLength(json), 'aggregate discovery budgets observe actual raw response bytes')

  const loneCrAbort = new AbortController()
  const loneCr = readMcpHttpReply(heldResponse([
    Buffer.from('data: {"jsonrpc":"2.0","id":7,"result":{"text":"lone CR"}}\r\r'),
  ]), 7, async () => {}, loneCrAbort.signal)
  let loneCrSettled = false
  void loneCr.then(() => { loneCrSettled = true }, () => { loneCrSettled = true })
  try {
    await new Promise((resolve) => setImmediate(resolve))
    assert.equal(loneCrSettled, true, 'a trailing lone-CR blank line dispatches on a held-open stream')
    assert.deepEqual(await loneCr, { text: 'lone CR' })
  } finally {
    loneCrAbort.abort()
    await loneCr.catch(() => {})
  }

  const splitCrLf = await readMcpHttpReply(heldResponse([
    Buffer.from('data: {"jsonrpc":"2.0","id":7,"result":{"text":"split CRLF"}}\r'),
    Buffer.from('\n\r'), Buffer.from('\n'),
  ]), 7, async () => {}, new AbortController().signal)
  assert.deepEqual(splitCrLf, { text: 'split CRLF' })

  await assert.rejects(readMcpHttpReply(response([
    Buffer.from('data: "'), Uint8Array.of(0xe2), Uint8Array.of(0x28, 0xa1),
  ]), 7, async () => {}, new AbortController().signal), /encoded data|invalid|UTF-8/i,
  'fatal UTF-8 handling rejects malformed split sequences')

  await assert.rejects(readMcpHttpReply(response([
    Buffer.from('data: "'), Uint8Array.of(0xe2), Uint8Array.of(0x82),
  ]), 7, async () => {}, new AbortController().signal), /encoded data|invalid|UTF-8/i,
  'fatal UTF-8 handling rejects a truncated sequence at EOF')

  const unfinished = 'data: {"jsonrpc":"2.0","id":7,"result":{"text":"must not be accepted"}}'
  await assert.rejects(readMcpHttpReply(response(Array.from(Buffer.from(unfinished), (byte) => Uint8Array.of(byte))),
    7, async () => {}, new AbortController().signal), /ended before its response/,
  'EOF refuses valid JSON in an unfinished SSE event')
  console.log('MCP SSE linear scanning, split CRLF/UTF-8, fatal decoding and EOF refusal passed')
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
