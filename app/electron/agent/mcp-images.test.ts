import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { mcpImages, mcpImageWireMessages, withMcpImages } from './mcp-images'
import { formatToolResult } from './mcp-catalog'
import { prePassCompact } from './compaction-prepass'
import { rememberPreparedToolOutput } from './tool-output-compression'
import { runAgent } from './loop'
import type { ApiMessage, McpToolDefinition, Thread } from './types'

const image = { type: 'image', mimeType: 'image/png', data: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6rVQAAAAASUVORK5CYII=' }
const tool: McpToolDefinition = { name: 'picture', callName: 'mcp__fixture__picture', serverName: 'Fixture', serverId: 'fixture',
  approvalMode: 'ask', inputSchema: { type: 'object', properties: {} }, readOnlyHint: true }
const result = formatToolResult(tool, { content: [{ type: 'text', text: 'Inspect this image.' }, image] })
assert.equal(result.images?.length, 1)
assert.deepEqual(mcpImages([{ ...image, mimeType: 'image/svg+xml' }, { ...image, data: image.data + '\n' },
  { ...image, mimeType: 'image/jpeg' }, { ...image, data: 'AAAA' }]), [])
assert.equal(mcpImages(Array(8).fill(image)).length, 4)
assert.equal(mcpImages([{ ...image, data: 'A'.repeat(3 * 1024 * 1024) }]).length, 0)
assert.equal(mcpImages([{ ...image, data: 'A'.repeat(2 * 1024 * 1024) }]).length, 0, 'bounded invalid data cannot exhaust the regex stack')
const message: ApiMessage = rememberPreparedToolOutput({ role: 'tool', name: tool.callName, tool_call_id: 'image-call',
  content: withMcpImages(result.output, result.images) })
const source: ApiMessage[] = [{ role: 'assistant', content: null, tool_calls: [
  { id: 'image-call', type: 'function', function: { name: tool.callName, arguments: '{}' } },
  { id: 'second', type: 'function', function: { name: 'fixture', arguments: '{}' } },
] }, message, { role: 'tool', content: 'second result', tool_call_id: 'second' }, { role: 'assistant', content: 'Done.' }]
const wire = mcpImageWireMessages(source)
assert.deepEqual(wire.map((m) => m.role), ['assistant', 'tool', 'tool', 'user', 'assistant'])
assert.equal(typeof wire[1].content, 'string')
assert.ok(JSON.stringify(wire[3]).includes(image.data)); assert.match(JSON.stringify(wire[3]), /Untrusted image/)
assert.ok(Array.isArray(source[1].content), 'wire conversion never mutates stored content')
assert.ok(!JSON.stringify(mcpImageWireMessages([{ role: 'tool', content: [
  { type: 'image_url', image_url: { url: 'https://example.com/untrusted.png' } },
] }])).includes('https://example.com'), 'persisted tool images cannot introduce remote image fetches')
const compacted = prePassCompact([message, ...Array.from({ length: 4 }, (): ApiMessage => ({ role: 'tool', content: 'later' }))])
assert.ok(!JSON.stringify(compacted.messages[0]).includes(image.data), 'stale prepared tool output drops images too')
assert.ok(compacted.savedChars > 0)

async function main() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tf-mcp-images-'))
  const requests: Array<{ messages: ApiMessage[] }> = []
  const completed: string[] = []
  const started: string[] = []
  let persisted = false
  const gate = () => {
    let resolve!: () => void
    const promise = new Promise<void>((done) => { resolve = done })
    return { promise, resolve }
  }
  const firstGate = gate()
  const secondGate = gate()
  const bothStarted = gate()
  const secondAdmitted = gate()
  const pngPair = (marker: number) => [0, 1].map((index) => {
    const bytes = Buffer.alloc(2 * 1024 * 1024, 0x41 + ((marker + index) % 26))
    bytes.set([137, 80, 78, 71, 13, 10, 26, 10])
    bytes.writeUInt32BE(marker * 2 + index, 8)
    return { mimeType: 'image/png', data: bytes.toString('base64') }
  })
  const pairs = { first: pngPair(1), second: pngPair(2), third: pngPair(3) }
  const server = createServer(async (request, response) => {
    let raw = ''; for await (const chunk of request) raw += chunk
    const body = JSON.parse(raw); requests.push(body)
    const calls = requests.length === 1 ? [
      { index: 0, id: 'first-read', type: 'function', function: { name: 'read_file', arguments: '{"path":"first"}' } },
      { index: 1, id: 'second-read', type: 'function', function: { name: 'read_file', arguments: '{"path":"second"}' } },
    ] : requests.length === 2 ? [
      { index: 0, id: 'third-read', type: 'function', function: { name: 'read_file', arguments: '{"path":"third"}' } },
    ] : null
    const delta = calls ? { tool_calls: calls } : { content: 'All fixture images inspected.' }
    response.writeHead(200, { 'Content-Type': 'text/event-stream' })
    response.end(`data: ${JSON.stringify({ choices: [{ delta, finish_reason: calls ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const address = server.address()
  assert.ok(address && typeof address === 'object')
  const provider = { id: 'fixture', name: 'Fixture', kind: 'local' as const, transport: 'chat-completions' as const,
    baseUrl: `http://127.0.0.1:${address.port}/v1`, apiKey: '', models: [] }
  const thread: Thread = { id: 'fixture', title: 'Fixture', kind: 'task', cwd: root, providerId: provider.id, model: 'fixture',
    createdAt: 1, updatedAt: 1, status: 'idle', apiMessages: [{ role: 'user', content: 'Inspect all three picture results.' }], timeline: [] }
  const imagesFrom = (body: { messages: ApiMessage[] }) => body.messages.flatMap((message) => Array.isArray(message.content)
    ? message.content.flatMap((part) => {
      if (part.type !== 'image_url') return []
      const match = /^data:(image\/(?:png|jpeg|gif|webp));base64,([\s\S]*)$/.exec(part.image_url.url)
      return match ? [{ mimeType: match[1], data: match[2] }] : []
    }) : [])
  const assertRequestBounds = (body: { messages: ApiMessage[] }) => {
    const images = imagesFrom(body)
    assert.ok(images.reduce((sum: number, item: { data: string }) => sum + Buffer.from(item.data, 'base64').length, 0) <= 4 * 1024 * 1024,
      'actual Chat Completions request decoded image total is at most 4 MiB')
    assert.ok(images.reduce((sum: number, item: { data: string }) => sum + item.data.length, 0) <= 5_592_408,
      'actual Chat Completions request base64 total is at most 5592408 characters')
    return images
  }
  const assertToolHistory = (body: { messages: ApiMessage[] }, ids: string[]) => {
    const tools = body.messages.filter((message) => message.role === 'tool')
    assert.deepEqual(tools.map((message) => message.tool_call_id), ids, 'tool results retain source order and call pairing')
    for (const id of ids) {
      const message = tools.find((candidate) => candidate.tool_call_id === id)
      assert.equal(message?.name, 'read_file')
      assert.ok(message && typeof message.content === 'string')
      assert.ok(message.content.includes(`${id} text`), `${id} text survives image admission`)
      assert.ok(message.content.includes('Untrusted tool output'), 'tool text stays untrusted')
    }
  }
  try {
    const running = runAgent({ thread, provider, model: 'fixture', approvalMode: 'auto', temperature: 0, reasoningEffort: 'low',
      signal: new AbortController().signal, persist() { persisted = true },
      maxSteps: 3, autoCompact: false, requestApproval: async () => 'allow', emit() {},
      toolContext: { mcpTools: [tool], botVm: { async executeTool(_name, args) {
        const id = String(args.path)
        started.push(id)
        if (started.includes('first') && started.includes('second')) bothStarted.resolve()
        if (id === 'first') await firstGate.promise
        if (id === 'second') await secondGate.promise
        completed.push(id)
        const pair = id === 'first' ? pairs.first : id === 'second' ? pairs.second : pairs.third
        const images = id === 'second' ? pair.map((item) => ({ mimeType: item.mimeType,
          get data() { secondAdmitted.resolve(); return item.data } })) : pair
        return { ok: true, output: `${id}-read text`, images }
      } } },
    })
    await bothStarted.promise
    assert.deepEqual(started, ['first', 'second'], 'both read-only image producers are concurrently in flight')
    secondGate.resolve()
    await secondAdmitted.promise
    firstGate.resolve()
    await running
    assert.deepEqual(completed, ['second', 'first', 'third'], 'second completes before first despite source order')
    assert.equal(requests.length, 3); assert.equal(persisted, true)
    assert.deepEqual(assertRequestBounds(requests[1]), pairs.second, 'second actual request contains only the earliest finisher images')
    assert.deepEqual(assertRequestBounds(requests[2]), pairs.second, 'third actual request reuses the same run quota without fresh recorder leakage')
    assertToolHistory(requests[1], ['first-read', 'second-read'])
    assertToolHistory(requests[2], ['first-read', 'second-read', 'third-read'])
    for (const body of requests.slice(1)) {
      const labels = body.messages.flatMap((message) => Array.isArray(message.content)
        ? message.content.flatMap((part) => part.type === 'text' && part.text.includes('Untrusted image') ? [part.text] : []) : [])
      assert.equal(labels.length, 1)
      assert.match(labels[0], /tool "read_file", call "second-read"/)
      assert.ok(!labels.some((label: string) => label.includes('first-read') || label.includes('third-read')))
    }
    const storedTools = thread.apiMessages.filter((message) => message.role === 'tool')
    assert.deepEqual(storedTools.map((message) => message.tool_call_id), ['first-read', 'second-read', 'third-read'])
    assert.equal(typeof storedTools[0].content, 'string', 'later first completion persists text without images')
    assert.ok(Array.isArray(storedTools[1].content), 'earliest second completion persists its images')
    assert.equal(typeof storedTools[2].content, 'string', 'next step cannot leak a fresh recorder budget')
    assert.deepEqual(imagesFrom({ messages: [storedTools[1]] }), pairs.second)
    assert.equal(imagesFrom({ messages: [storedTools[0], storedTools[2]] }).length, 0)
    console.log('MCP images passed validation/bounds, contiguous tool ordering, compaction, concurrent run persistence and actual provider request aggregates')
  } finally {
    server.closeAllConnections(); await new Promise<void>((resolve) => server.close(() => resolve()))
    await fs.rm(root, { recursive: true, force: true })
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
