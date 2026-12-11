import assert from 'node:assert/strict'
import http from 'node:http'
import { McpHost, createMcpServer } from './mcp-client'
import { McpHttpTransport } from './mcp-http'
import { mcpHttpHeaders, mcpHttpUrl } from './mcp-http-config'
import { mergeMcpServerSecrets } from './settings-secrets'
import { mcpSpawnFingerprint } from './mcp-launch-identity'

// These integration cases exercise the transport and refresh scope's real clock, not simulated time.
const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))


async function main() {
  for (const url of ['http://example.com/mcp', 'https://u:p@example.com/mcp', 'https://example.com/mcp?k=s',
    'https://example.com/mcp#secret', 'http://127.0.0.1/mcp', 'https://169.254.169.254/mcp']) assert.throws(() => mcpHttpUrl(url))
  assert.equal(mcpHttpUrl('http://127.0.0.1/mcp', true), 'http://127.0.0.1/mcp')
  assert.throws(() => mcpHttpUrl('http://169.254.169.254/mcp', true))
  for (const headers of [{ Host: 'wrong' }, { 'MCP-Session-ID': 'evil' }, { Authorization: 'a', authorization: 'b' },
    { key: 'bad\r\nvalue' }, { key: 'x'.repeat(17000) }, { Cookie: 'secret' }, { 'proxy-secret': 'secret' }]) assert.throws(() => mcpHttpHeaders(headers))
  assert.deepEqual(mcpHttpHeaders({ Authorization: 'Bearer synthetic' }), { authorization: 'Bearer synthetic' })
  const calls: { method: string; rpc?: any; headers: http.IncomingHttpHeaders }[] = []
  // Node 22 provides this ES2024 API while tsconfig intentionally retains the ES2022 library.
  const promiseWithResolvers = Promise as unknown as {
    withResolvers<T>(): { promise: Promise<T>; resolve: (value: T | PromiseLike<T>) => void; reject: (reason?: unknown) => void }
  }
  const { promise: heldRequestSeen, resolve: heldRequestReceived } = promiseWithResolvers.withResolvers<void>()
  const { promise: cancellationSeen, resolve: cancellationReceived } = promiseWithResolvers.withResolvers<void>()
  let mode = 'normal'
  const server = http.createServer(async (req, res) => {
    let data = ''; for await (const chunk of req) data += chunk
    const rpc = data ? JSON.parse(data) : undefined
    calls.push({ method: req.method!, rpc, headers: req.headers })
    if (rpc?.method === 'notifications/cancelled') cancellationReceived()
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
      if (mode === 'hold-headers' && rpc.id) { heldRequestReceived(); return }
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
    if (['aggregate-bytes', 'aggregate-items', 'aggregate-schema', 'slow-discovery'].includes(mode) &&
      ['tools/list', 'resources/list', 'prompts/list'].includes(rpc.method)) {
      if (mode === 'slow-discovery') await delay(20)
      const page = Number(rpc.params?.cursor ?? 0)
      const next = page < 5 ? { nextCursor: String(page + 1) } : {}
      const description = ['aggregate-bytes', 'aggregate-schema'].includes(mode) ? 'x'.repeat(500) : 'fixture page'
      let result: Record<string, unknown>
      if (rpc.method === 'tools/list') {
        const tools = Array.from({ length: mode === 'aggregate-items' ? 2 : 1 }, (_, item) => ({
          name: `${mode}-${page}-${item}`, description, inputSchema: { type: 'object', description },
        }))
        result = { tools, ...next }
      } else if (rpc.method === 'resources/list') {
        result = { resources: [{ uri: `fixture://${mode}/${page}`, name: `${mode}-${page}`, description }], ...next }
      } else result = { prompts: [{ name: `${mode}-${page}`, description }], ...next }
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ jsonrpc: '2.0', id: rpc.id, result })); return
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
    await assert.rejects(t.request('tools/call', {}, 30), /cancelled|timed out/); await t.close()
    mode = 'normal'; const t2 = direct(); await t2.initialize(); mode = 'hang'
    const controller = new AbortController(), pending = t2.request('tools/call', {}, 2000, controller.signal)
    setTimeout(() => controller.abort(), 30); await assert.rejects(pending, /cancelled/); await t2.close()
    mode = 'normal'; const held = direct(); await held.initialize()
    const heldStart = calls.length, heldController = new AbortController()
    mode = 'hold-headers'
    const heldPending = held.request('tools/call', {}, 2000, heldController.signal)
    await Promise.race([heldRequestSeen, delay(2000).then(() => { throw new Error('Timed out waiting for the held-header tools/call POST') })])
    heldController.abort()
    await assert.rejects(heldPending, /cancelled|timed out/)
    await Promise.race([cancellationSeen, delay(2000).then(() => { throw new Error('Timed out waiting for the held-header cancellation POST') })])
    const heldCalls = calls.slice(heldStart)
    assert.deepEqual(heldCalls.map((call) => call.rpc?.method), ['tools/call', 'notifications/cancelled'])
    assert.equal(heldCalls[1].rpc.params?.requestId, heldCalls[0].rpc.id)
    await held.close()
    for (const failure of ['bad-session', 'bad-version']) {
      mode = failure; const t = direct(); await assert.rejects(t.initialize(), /invalid session|unsupported initialization/); await t.close()
    }
    for (const test of [
      { mode: 'aggregate-bytes', limits: { maxBytes: 2600 }, error: 'MCP discovery exceeded 2600 aggregate response bytes.' },
      { mode: 'aggregate-items', limits: { maxEntries: 4 }, error: 'MCP discovery exceeded 4 catalogue entries.' },
      { mode: 'aggregate-schema', limits: { maxCharacters: 2600 }, error: 'MCP discovery exceeded its aggregate schema/description size.' },
      { mode: 'slow-discovery', limits: { timeoutMs: 55 }, error: 'MCP discovery exceeded its refresh deadline.' },
    ]) {
      mode = test.mode
      const toolPagesBefore = calls.filter((call) => call.rpc?.method === 'tools/list').length
      const limited = new McpHost({ discovery: test.limits })
      const deletesBefore = calls.filter((call) => call.method === 'DELETE').length
      try {
        limited.setConfigs([config])
        await assert.rejects(limited.connect(config.id))
        const runtime = limited.snapshot().servers[0].runtime
        assert.equal(runtime.status, 'error')
        assert.equal(runtime.lastError, test.error)
        assert.deepEqual(runtime.tools, [], `${test.mode} exposes no partial tools`)
        assert.deepEqual(runtime.resources, [], `${test.mode} exposes no partial resources`)
        assert.deepEqual(runtime.prompts, [], `${test.mode} exposes no partial prompts`)
        const toolPages = calls.filter((call) => call.rpc?.method === 'tools/list').length - toolPagesBefore
        if (test.mode === 'slow-discovery') assert.ok(toolPages > 0 && toolPages < 6, 'deadline stops the six-page fixture early')
        else assert.ok(toolPages >= 2 && toolPages < 6, `${test.mode} stops several valid pages without reaching the six-page fixture cap`)
        const settled = calls.filter((call) => typeof call.rpc?.method === 'string' && call.rpc.method.endsWith('/list')).length
        await delay(40)
        assert.equal(calls.filter((call) => typeof call.rpc?.method === 'string' && call.rpc.method.endsWith('/list')).length,
          settled, `${test.mode} issues no further list request after settling`)
        assert.equal(calls.filter((call) => call.method === 'DELETE').length, deletesBefore + 1,
          `${test.mode} detaches and cleans up the HTTP session`)
      } finally { await limited.shutdown() }
    }
    mode = 'normal'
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
  await assert.rejects(delayed.request('initialize', {}, 20), /cancelled|timed out/)
  resolveDns([{ address: '127.0.0.1', family: 4 }]); await new Promise((resolve) => setImmediate(resolve))
  assert.equal(sent, 0, 'late DNS cannot send past deadline'); await delayed.close()
  let dnsAttempts = 0, dnsFailurePosts = 0
  const dnsFailure = new McpHttpTransport({ ...config, url: 'https://mcp.example.com/mcp' }, () => {}, () => {}, {
    lookup: async () => {
      dnsAttempts++
      if (dnsAttempts === 1) throw new Error('Synthetic DNS-only failure')
      return [{ address: '127.0.0.1', family: 4 }]
    },
    fetchImpl: (async () => { dnsFailurePosts++; return new Response(null, { status: 202 }) }) as typeof fetch,
  })
  await assert.rejects(dnsFailure.request('tools/call', {}), /transport failed/)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(dnsAttempts, 1, 'a DNS-only failure makes no cancellation lookup')
  assert.equal(dnsFailurePosts, 0, 'a DNS-only failure sends neither its POST nor cancellation')
  await dnsFailure.close()
  const closeHeldInitialization = async (session: string | null) => {
    const { promise: response, resolve: resolveResponse } = promiseWithResolvers.withResolvers<Response>()
    const { promise: fetchSeen, resolve: fetchStarted } = promiseWithResolvers.withResolvers<void>()
    const deletes: (string | null)[] = []
    const transport = new McpHttpTransport({ ...config, url: 'https://mcp.example.com/mcp' }, () => {}, () => {}, {
      lookup: async () => [{ address: '127.0.0.1', family: 4 }],
      fetchImpl: (async (_input, init) => {
        if (init?.method === 'DELETE') {
          const headers = new Headers(init.headers)
          deletes.push(headers.get('mcp-session-id'))
          return new Response(null, { status: 204 })
        }
        fetchStarted()
        return response
      }) as typeof fetch,
    })
    const initializing = transport.initialize()
    const rejected = assert.rejects(initializing, /cancelled|timed out/)
    await fetchSeen
    const closing = transport.close()
    assert.equal(transport.close(), closing, 'close caches its cleanup operation')
    resolveResponse(new Response(JSON.stringify({ jsonrpc: '2.0', id: 1, result: {
      protocolVersion: '2025-03-26', serverInfo: { name: 'fixture' }, capabilities: {},
    } }), { headers: { 'Content-Type': 'application/json', ...(session === null ? {} : { 'Mcp-Session-Id': session }) } }))
    await rejected
    await closing
    await transport.close()
    assert.deepEqual(deletes, session === null ? [] : [session], 'a late initialization response is cleaned up exactly once')
  }
  await closeHeldInitialization('held-session')
  await closeHeldInitialization(null)
  type SyntheticPost = { id?: number; method: string; params?: Record<string, unknown> }
  const posted: SyntheticPost[] = []
  const synthetic = new McpHttpTransport({ ...config, url: 'https://mcp.example.com/mcp' }, () => {}, () => {}, {
    lookup: async () => [{ address: '127.0.0.1', family: 4 }],
    fetchImpl: (async (_input, init) => {
      const rpc: SyntheticPost = JSON.parse(String(init?.body))
      posted.push(rpc)
      if (rpc.method === 'notifications/cancelled') return new Response(null, { status: 202 })
      if (rpc.params?.case === 'terminal') return new Response(JSON.stringify({
        jsonrpc: '2.0', id: rpc.id, error: { code: -32602, message: 'Synthetic terminal error' },
      }), { headers: { 'Content-Type': 'application/json' } })
      return new Response('Synthetic invalid reply', { headers: { 'Content-Type': 'text/plain' } })
    }) as typeof fetch,
  })
  const preAborted = new AbortController()
  preAborted.abort()
  await assert.rejects(synthetic.request('tools/call', {}, 2000, preAborted.signal))
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(posted.length, 0, 'a pre-aborted request sends neither its POST nor cancellation')
  await assert.rejects(synthetic.request('tools/call', { payload: 'x'.repeat(8 * 1024 * 1024) }), /8 MiB/)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(posted.length, 0, 'an oversized request sends neither its POST nor cancellation')
  await assert.rejects(synthetic.request('tools/call', { case: 'terminal' }), /code -32602/)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(posted.length, 1, 'a server-answered terminal error sends no cancellation')
  await assert.rejects(synthetic.request('tools/call', { case: 'pending' }), /JSON or an event stream/)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(posted.length, 3, 'a transmitted request left pending is cancelled')
  assert.equal(posted[1].method, 'tools/call')
  assert.equal(posted[2].method, 'notifications/cancelled')
  assert.equal(posted[2].params?.requestId, posted[1].id)
  await synthetic.close()
  console.log('MCP HTTP endpoint guards, full host discovery/SSE, expiry, cleanup, cancellation and deadline passed')
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
