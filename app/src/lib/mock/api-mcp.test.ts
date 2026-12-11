import assert from 'node:assert/strict'
import { createMockApi } from './api'
import { mockState } from './state'

async function main() {
  const servers = mockState.mockMcpServers
  const stopped = mockState.mockMcpStopped
  mockState.mockMcpServers = []
  mockState.mockMcpStopped = new Set()
  try {
    const api = createMockApi()
    const headers = { Authorization: 'Bearer SYNTHETIC-DEMO-TOKEN', 'X-Tenant': 'demo-tenant' }
    const saved = (await api.saveMcpServer({
      id: 'demo-http',
      name: 'HTTP demo',
      transport: 'streamable_http',
      url: 'https://mcp.example.com/mcp',
      headers,
      allowPrivateNetwork: true,
      command: '',
      args: [],
      enabled: true,
      autoConnect: false,
      approvalMode: 'ask',
    })).servers.find((server) => server.id === 'demo-http')
    assert.ok(saved)
    assert.equal(saved.transport, 'streamable_http')
    assert.equal(saved.url, 'https://mcp.example.com/mcp')
    assert.deepEqual(saved.headers, { Authorization: '[set]', 'X-Tenant': '[set]' })
    assert.equal(saved.allowPrivateNetwork, true)
    assert.ok(!JSON.stringify(saved).includes(headers.Authorization))

    const read = (await api.getMcpSnapshot()).servers.find((server) => server.id === 'demo-http')
    assert.ok(read)
    assert.deepEqual(read.headers, saved.headers)
    assert.ok(!JSON.stringify(read).includes(headers.Authorization))

    const renamed = (await api.saveMcpServer({ id: 'demo-http', name: 'Renamed HTTP demo' })).servers[0]
    assert.equal(renamed.name, 'Renamed HTTP demo')
    assert.deepEqual(renamed.headers, saved.headers)
    const resolved = (await api.saveMcpServer({ id: 'demo-http', headers: renamed.headers })).servers[0]
    assert.deepEqual(resolved.headers, saved.headers)
    assert.ok(!JSON.stringify({ renamed, resolved }).includes(headers.Authorization))
    assert.deepEqual(mockState.mockMcpServers[0]?.headers, headers, 'same-endpoint edits retain stored credentials')

    for (const patch of [
      { url: 'https://other.example.com/mcp' },
      { allowPrivateNetwork: false },
      { transport: 'stdio' as const },
    ]) {
      await assert.rejects(api.saveMcpServer({ id: 'demo-http', ...patch }), /Re-enter MCP headers after changing the endpoint or network access/)
    }
    assert.equal(mockState.mockMcpServers[0]?.url, saved.url)
    assert.deepEqual(mockState.mockMcpServers[0]?.headers, headers, 'rejected destination edits leave credentials untouched')
    const stdio = (await api.saveMcpServer({
      id: 'demo-stdio',
      name: 'Stdio demo',
      transport: 'stdio',
      command: 'node',
      args: ['server.js'],
      enabled: true,
    })).servers.find((server) => server.id === 'demo-stdio')
    assert.ok(stdio)
    assert.equal(stdio.transport, 'stdio')
    assert.equal(stdio.command, 'node')
    assert.deepEqual(stdio.args, ['server.js'])
  } finally {
    mockState.mockMcpServers = servers
    mockState.mockMcpStopped = stopped
  }
  console.log('Browser demo MCP save/read transport and HTTP configuration round trips passed.')
}

main().catch((error) => { console.error(error); process.exitCode = 1 })
