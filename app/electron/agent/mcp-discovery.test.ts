import assert from 'node:assert/strict'
import { refreshMcpDiscovery, type McpDiscoveryLimits, type McpDiscoveryScope, type McpDiscoveryState } from './mcp-discovery'
import type { McpServerRuntime } from './types'

// The production scope owns its clock, so these deadline regressions deliberately use real timers.
const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))

function fixture() {
  let closes = 0
  const runtime: McpServerRuntime = {
    id: 'discovery-fixture', status: 'connecting', pid: null, provenance: null,
    serverInfo: null, capabilities: { tools: {}, resources: {}, prompts: {} },
    tools: [], resources: [], prompts: [], lastConnectedAt: null, lastError: null, logs: [],
  }
  const state: McpDiscoveryState = {
    generation: 1, runtime,
    http: { async close() { closes++; await Promise.resolve() } },
  }
  return { state, closes: () => closes }
}

async function assertBudgetFailure(
  limits: McpDiscoveryLimits,
  pages: (scope: McpDiscoveryScope) => Promise<void>,
  expected: RegExp,
) {
  const { state, closes } = fixture()
  state.runtime.tools = [{ callName: 'old', name: 'old', serverId: state.runtime.id, serverName: 'fixture', approvalMode: 'ask', description: '', inputSchema: {} }]
  state.runtime.resources = [{ serverId: state.runtime.id, serverName: 'fixture', uri: 'fixture://old', name: 'old' }]
  state.runtime.prompts = [{ serverId: state.runtime.id, serverName: 'fixture', name: 'old', arguments: [] }]
  await assert.rejects(refreshMcpDiscovery(state, limits, async (scope) => {
    assert.ok(scope)
    await pages(scope)
  }), expected)
  assert.equal(state.runtime.status, 'error')
  assert.deepEqual(state.runtime.tools, [])
  assert.deepEqual(state.runtime.resources, [])
  assert.deepEqual(state.runtime.prompts, [])
  assert.match(state.runtime.lastError ?? '', expected)
  assert.equal(state.http, null, 'failed discovery detaches its transport')
  assert.equal(closes(), 1, 'failed discovery awaits transport cleanup')
}

async function main() {
  const largePage = { name: 'large', description: 'x'.repeat(40), inputSchema: { type: 'object' } }
  for (const test of [
    {
      limits: { maxBytes: 70 }, expected: /aggregate response bytes/,
      pages: async (scope: McpDiscoveryScope) => {
        for (let page = 0; page < 6; page++) {
          scope.chargeBytes(35)
          scope.retain({ ...largePage, name: `byte-${page}` })
        }
      },
    },
    {
      limits: { maxEntries: 3 }, expected: /catalogue entries/,
      pages: async (scope: McpDiscoveryScope) => {
        for (let page = 0; page < 6; page++) {
          scope.retain({ ...largePage, name: `entry-${page}-a` })
          scope.retain({ ...largePage, name: `entry-${page}-b` })
        }
      },
    },
    {
      limits: { maxCharacters: 100 }, expected: /schema\/description size/,
      pages: async (scope: McpDiscoveryScope) => {
        for (let page = 0; page < 6; page++) scope.retain({ ...largePage, name: `metadata-${page}` })
      },
    },
  ]) await assertBudgetFailure(test.limits, test.pages, test.expected)

  let requested = 0
  await assertBudgetFailure({ timeoutMs: 25 }, async (scope) => {
    for (let page = 0; page < 6; page++) {
      await delay(10)
      scope.signal.throwIfAborted()
      requested++
    }
  }, /refresh deadline/)
  const settled = requested
  await delay(30)
  assert.equal(requested, settled, 'deadline rejection prevents further page requests after settling')
  assert.ok(settled < 6, 'the deadline stops the finite fixture before its final page')

  const stdio = fixture()
  stdio.state.http = null
  await refreshMcpDiscovery(stdio.state, { timeoutMs: 1, maxBytes: 1, maxEntries: 1, maxCharacters: 1 }, async (scope) => {
    assert.equal(scope, undefined, 'stdio discovery remains unscoped')
    stdio.state.runtime = {
      ...stdio.state.runtime,
      tools: [{ callName: 'stdio', name: 'stdio', serverId: stdio.state.runtime.id, serverName: 'fixture', approvalMode: 'ask', description: 'x'.repeat(100), inputSchema: {} }],
      resources: [{ serverId: stdio.state.runtime.id, serverName: 'fixture', uri: 'fixture://stdio', name: 'stdio' }],
      prompts: [{ serverId: stdio.state.runtime.id, serverName: 'fixture', name: 'stdio', arguments: [] }],
    }
  })
  assert.equal(stdio.state.runtime.tools.length, 1)
  assert.equal(stdio.state.runtime.resources.length, 1)
  assert.equal(stdio.state.runtime.prompts.length, 1)
  assert.equal(stdio.closes(), 0)
  console.log('MCP discovery aggregate byte, entry, metadata, deadline cleanup and stdio passthrough passed')
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
