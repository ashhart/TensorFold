import assert from 'node:assert/strict'
import http from 'node:http'
import { McpHost, createMcpServer } from './mcp-client'
import { McpHttpTransport } from './mcp-http'
import { mcpHttpHeaders, mcpHttpUrl } from './mcp-http-config'
import { mergeMcpServerSecrets } from './settings-secrets'
import { mcpSpawnFingerprint } from './mcp-launch-identity'

async function main() {
  for (const url of ['http://example.com/mcp', 'https://u:p@example.com/mcp', 'https://example.com/mcp?k=s',
    'https://example.com/mcp#secret', 'http://127.0.0.1/mcp', 'https://169.254.169.254/mcp']) assert.throws(() => mcpHttpUrl(url))
  assert.equal(mcpHttpUrl('http://127.0.0.1/mcp', true), 'http://127.0.0.1/mcp')
  assert.throws(() => mcpHttpUrl('http://169.254.169.254/mcp', true))
  for (const headers of [{ Host: 'wrong' }, { 'MCP-Session-ID': 'evil' }, { Authorization: 'a', authorization: 'b' },
    { key: 'bad\r\nvalue' }, { key: 'x'.repeat(17000) }, { Cookie: 'secret' }, { 'proxy-secret': 'secret' }]) assert.throws(() => mcpHttpHeaders(headers))
  assert.deepEqual(mcpHttpHeaders({ Authorization: 'Bearer synthetic' }), { authorization: 'Bearer synthetic' })
  const calls: { method: string; rpc?: any; headers: http.IncomingHttpHeaders }[] = []
  let mode = 'normal'
  const server = http.createServer(async (req, res) => {
    let data = ''; for await (const chunk of req) data += chunk
    const rpc = data ? JSON.parse(data) : undefined
    calls.push({ method: req.method!, rpc, headers: req.headers })
    if (req.method === 'DELETE' || rpc?.id === undefined) { res.writeHead(req.method === 'DELETE' ? 204 : 202); res.end(); return }
    if (rpc.method === 'initialize') {
      res.setHeader('Mcp-Session-Id', mode === 'bad-session' ? 'bad session' : 'synthetic-session')
      res.setHeader('Content-Type', 'application/json')
      res.end(JSON.stringify({ jsonrpc: '2.0', id: rpc.id, result: { protocolVersion: mode === 'bad-version' ? '1999-01-01' : '2025-03-26',
        serverInfo: { name: 'fixture' }, capabilities: { tools: {}, resources: {}, prompts: {} } } })); return
    }
    if (rpc.method === 'tools/call') {
      if (mode === 'expired') { res.writeHead(404); res.end(); return }
      if (mode === 'unauthorized') { res.writeHead(401); res.end('synthetic-sensitive-body'); return }
      if (mode === 'redirect') { res.writeHead(307, { Location: '/redirected' }); res.end(); return }
      if (mode === 'disconnect') { req.socket.destroy(); return }
      if (mode === 'hang') { res.writeHead(200, { 'Content-Type': 'text/event-stream' }); res.write(': waiting\n\n'); return }
      if (mode === 'wrong-type') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end('no'); return }
      if (mode === 'oversized') { res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': 9000000 }); res.end(); return }
      if (mode === 'mismatch') { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ jsonrpc: '2.0', id: rpc.id + 1, result: {} })); return }
      if (mode === 'invalid-utf8') { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(Buffer.from([0xff])); return }
      if (mode === 'truncated') { res.writeHead(200, { 'Content-Type': 'text/event-stream' }); res.end('data: {"jsonrpc":"2.0"}\n'); return }
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      const frames = ': keepalive\r\n\r\n' + 'event: message\r\ndata: ' + JSON.stringify({ jsonrpc: '2.0',
        method: 'notifications/progress', params: { progressToken: 'fixture', progress: 1 } }) + '\r\n\r\n' +
        'data: ' + JSON.stringify({ jsonrpc: '2.0', id: rpc.id, result: { content: [{ type: 'text', text: 'hello ✓' }] } }) + '\r\n\r\n'
      for (const byte of Buffer.from(frames)) res.write(Buffer.from([byte])); res.end(); return
    }
    const result = rpc.method === 'tools/list' ? { tools: [{ name: rpc.params?.cursor ? 'second' : 'first', inputSchema: { type: 'object' } }],
      ...(rpc.params?.cursor ? {} : { nextCursor: 'next' }) } : rpc.method === 'resources/list'
      ? { resources: [{ uri: 'fixture://one', name: 'one' }] } : { prompts: [{ name: 'prompt' }] }
    if (mode === 'list-changes' && rpc.method === 'tools/list') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      res.end(`data: ${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/tools/list_changed' })}\n\n` +
        `data: ${JSON.stringify({ jsonrpc: '2.0', id: rpc.id, result })}\n\n`); return
    }
    res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ jsonrpc: '2.0', id: rpc.id, result }))
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const url = `http://127.0.0.1:${(server.address() as import('node:net').AddressInfo).port}/mcp`
  const config = createMcpServer({ name: 'HTTP fixture', transport: 'streamable_http', url, allowPrivateNetwork: true,
    headers: { Authorization: 'Bearer synthetic-secret' } })
  const host = new McpHost(), transports: McpHttpTransport[] = []
  const direct = () => { const t = new McpHttpTransport(config, () => {}, () => {}); transports.push(t); return t }
  try {
    host.setConfigs([config]); await host.connect(config.id)
    const snapshot = host.snapshot()
    assert.equal(snapshot.servers[0].transport, 'streamable_http')
    assert.equal(snapshot.servers[0].headers?.authorization, '[set]')
    assert.ok(!JSON.stringify(snapshot).includes('synthetic-secret'))
    assert.equal(snapshot.tools.length, 2); assert.equal(snapshot.resources.length, 1); assert.equal(snapshot.prompts.length, 1)
    assert.equal(calls[0].rpc.method, 'initialize'); assert.equal(calls[1].rpc.method, 'notifications/initialized')
    for (const call of calls.slice(1)) {
      assert.equal(call.headers['mcp-protocol-version'], '2025-03-26'); assert.equal(call.headers['mcp-session-id'], 'synthetic-session')
      assert.equal(call.headers.authorization, 'Bearer synthetic-secret')
    }
    assert.equal((await host.callTool(snapshot.tools[0].callName, { x: 1 })).output, 'hello ✓')
    mode = 'expired'; const before = calls.filter((c) => c.rpc?.method === 'tools/call').length
    await assert.rejects(host.callTool(snapshot.tools[0].callName, {}), /expired|not replayed/)
    assert.equal(calls.filter((c) => c.rpc?.method === 'tools/call').length, before + 1)
    assert.equal(host.snapshot().servers[0].runtime.status, 'error')
    mode = 'normal'; await host.connect(config.id); await host.disconnect(config.id)
    assert.ok(calls.some((c) => c.method === 'DELETE'))
    mode = 'list-changes'
    const beforeChanges = calls.filter((c) => c.rpc?.method === 'tools/list').length
    await host.connect(config.id)
    assert.equal(calls.filter((c) => c.rpc?.method === 'tools/list').length, beforeChanges + 2,
      'list_changed during each paginated list reply is coalesced, never recursive discovery')
    await host.disconnect(config.id)
    for (const failure of ['unauthorized', 'redirect', 'disconnect', 'wrong-type', 'oversized', 'mismatch', 'invalid-utf8', 'truncated']) {
      mode = 'normal'; const t = direct(); await t.initialize(); mode = failure
      const start = calls.filter((c) => c.rpc?.method === 'tools/call').length
      await assert.rejects(t.request('tools/call', { name: 'mutate', arguments: {} }, 2000))
      assert.equal(calls.filter((c) => c.rpc?.method === 'tools/call').length, start + 1, failure); await t.close()
    }
    mode = 'normal'; const t = direct(); await t.initialize(); mode = 'hang'
    await assert.rejects(t.request('tools/call', {}, 30), /(?:cancelled|timed out)/); await t.close()
    mode = 'normal'; const t2 = direct(); await t2.initialize(); mode = 'hang'
    const controller = new AbortController(), pending = t2.request('tools/call', {}, 2000, controller.signal)
    setTimeout(() => controller.abort(), 30); await assert.rejects(pending, /cancelled/); await t2.close()
    for (const failure of ['bad-session', 'bad-version']) {
      mode = failure; const t = direct(); await assert.rejects(t.initialize(), /invalid session|unsupported initialization/); await t.close()
    }
    const masked = { ...config, headers: { authorization: '[set]' } }
    assert.equal(mergeMcpServerSecrets(masked, config).headers?.authorization, 'Bearer synthetic-secret')
    assert.throws(() => mergeMcpServerSecrets({ ...masked, url: url + '/other' }, config), /Re-enter/)
    assert.throws(() => mergeMcpServerSecrets({ ...masked, allowPrivateNetwork: false }, config), /Re-enter/)
    assert.notEqual(mcpSpawnFingerprint(config), mcpSpawnFingerprint({ ...config, headers: { authorization: 'changed' } }))
  } finally {
    await host.shutdown(); await Promise.all(transports.map((t) => t.close())); server.closeAllConnections()
    await new Promise<void>((resolve) => server.close(() => resolve()))
  }
  let resolveDns!: (value: { address: string; family: number }[]) => void, sent = 0
  const delayed = new McpHttpTransport({ ...config, url: 'https://mcp.example.com/mcp' }, () => {}, () => {}, {
    lookup: () => new Promise((resolve) => { resolveDns = resolve }),
    fetchImpl: (async () => { sent++; return new Response('') }) as typeof fetch,
  })
  await assert.rejects(delayed.request('initialize', {}, 20), /(?:cancelled|timed out)/)
  resolveDns([{ address: '127.0.0.1', family: 4 }]); await new Promise((resolve) => setImmediate(resolve))
  assert.equal(sent, 0, 'late DNS cannot send past deadline'); await delayed.close()
  console.log('MCP HTTP endpoint guards, full host discovery/SSE, expiry, cleanup, cancellation and deadline passed')
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
