import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { IMAGE_BUDGET_NOTE, mcpImages, mcpImageWireMessages, withMcpImages } from './mcp-images'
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

// Per request: at most 8 images and 8 MiB, newest kept; older ones leave a note in their place.
const png = (bytes: number) => ({ type: 'image', mimeType: 'image/png',
  data: Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), Buffer.alloc(bytes - 8)]).toString('base64') })
const imaged = (id: string, images: any[]): ApiMessage => ({ role: 'tool', name: tool.callName, tool_call_id: id,
  content: withMcpImages(id, mcpImages(images)) })
const parts = (wire: ApiMessage[]) => wire.flatMap((m) => Array.isArray(m.content) && m.role === 'user' ? m.content : [])
const many = parts(mcpImageWireMessages(['a', 'b', 'c'].map((id) => imaged(id, Array(4).fill(png(1024))))))
assert.equal(many.filter((p) => p.type === 'image_url').length, 8, 'a request carries at most 8 images')
assert.equal(many.filter((p) => p.type === 'text' && p.text === IMAGE_BUDGET_NOTE).length, 4)
assert.equal(many.findIndex((p) => p.type === 'image_url'), 6, 'the oldest result loses its images first')
const heavy = parts(mcpImageWireMessages(['a', 'b', 'c'].map((id) => imaged(id, Array(2).fill(png(2 * 1024 * 1024))))))
assert.equal(heavy.filter((p) => p.type === 'image_url').length, 4, 'a request carries at most 8 MiB of images')

async function main() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tf-mcp-images-'))
  const requests: any[] = []
  let calls = 0, persisted = false
  const server = createServer(async (request, response) => {
    let raw = ''; for await (const chunk of request) raw += chunk
    const body = JSON.parse(raw); requests.push(body)
    const delta = requests.length === 1 ? { tool_calls: [{ index: 0, id: 'image-call', type: 'function',
      function: { name: tool.callName, arguments: '{}' } }] } : { content: 'Fixture inspected.' }
    response.writeHead(200, { 'Content-Type': 'text/event-stream' })
    response.end(`data: ${JSON.stringify({ choices: [{ delta, finish_reason: delta.tool_calls ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const provider = { id: 'fixture', name: 'Fixture', kind: 'local' as const, transport: 'chat-completions' as const,
    baseUrl: `http://127.0.0.1:${(server.address() as any).port}/v1`, apiKey: '', models: [] }
  const thread: Thread = { id: 'fixture', title: 'Fixture', kind: 'task', cwd: root, providerId: provider.id, model: 'fixture',
    createdAt: 1, updatedAt: 1, status: 'idle', apiMessages: [{ role: 'user', content: 'Use the picture tool and inspect it.' }], timeline: [] }
  try {
    await runAgent({ thread, provider, model: 'fixture', approvalMode: 'auto', temperature: 0, reasoningEffort: 'low',
      signal: new AbortController().signal, persist() { if (JSON.stringify(thread.apiMessages).includes(image.data)) persisted = true },
      maxSteps: 3, autoCompact: false, requestApproval: async () => 'allow', emit() {},
      toolContext: { mcpTools: [tool], callMcpTool: async () => { calls++; return result } },
    })
    assert.equal(calls, 1); assert.equal(requests.length, 2); assert.equal(persisted, true)
    assert.ok(JSON.stringify(requests[1].messages).includes(image.data), 'actual Chat Completions request includes image bytes')
    assert.ok(Array.isArray(thread.apiMessages.find((m) => m.role === 'tool')?.content), 'image survives persisted API message')
    assert.ok(requests[1].messages.some((m: ApiMessage) => m.role === 'user' && JSON.stringify(m.content).includes('Untrusted image')))
    console.log('MCP images passed validation/bounds, contiguous tool ordering, compaction, actual agent persistence and provider wire')
  } finally {
    server.closeAllConnections(); await new Promise<void>((resolve) => server.close(() => resolve()))
    await fs.rm(root, { recursive: true, force: true })
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
