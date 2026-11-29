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
    assert.deepEqual(saved.headers, headers)
    assert.equal(saved.allowPrivateNetwork, true)

    const read = (await api.getMcpSnapshot()).servers.find((server) => server.id === 'demo-http')
    assert.ok(read)
    assert.deepEqual(
      { transport: read.transport, url: read.url, headers: read.headers, allowPrivateNetwork: read.allowPrivateNetwork },
      { transport: saved.transport, url: saved.url, headers: saved.headers, allowPrivateNetwork: saved.allowPrivateNetwork },
    )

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
