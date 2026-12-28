// Run: jiti electron/agent/mcp-autoconnect-confirmation.test.ts
import assert from 'node:assert/strict'
import { createMcpServer, McpHost, mcpSpawnFingerprint } from './mcp-client'

const saved = [
  createMcpServer({ id: 'auto-a', name: 'Saved auto A', command: '/bin/echo', args: ['a'], enabled: true, autoConnect: true }),
  createMcpServer({ id: 'auto-b', name: 'Saved auto B', command: '/bin/echo', args: ['b'], enabled: true, autoConnect: true }),
  createMcpServer({ id: 'manual', name: 'Manual only', command: '/bin/echo', enabled: true, autoConnect: false }),
  createMcpServer({ id: 'off', name: 'Disabled', command: '/bin/echo', enabled: false, autoConnect: true }),
]

function hostWithRecorder() {
  const host = new McpHost()
  host.setConfigs(saved)
  const launched: Array<[string, string | undefined]> = []
  ;(host as any).connect = async (id: string, fingerprint?: string) => { launched.push([id, fingerprint]); return {} }
  return { host, launched }
}

{
  const { host, launched } = hostWithRecorder()
  await host.connectEnabled()
  assert.deepEqual(launched, [], 'saved auto-connect servers never launch at startup without a confirmation callback')
}

{
  const { host, launched } = hostWithRecorder()
  const asked: string[] = []
  await host.connectEnabled(async (config) => { asked.push(config.id); return config.id === 'auto-b' })
  assert.deepEqual(asked, ['auto-a', 'auto-b'], 'only enabled auto-connect servers are offered, one prompt at a time')
  assert.deepEqual(launched, [['auto-b', mcpSpawnFingerprint(saved[1])]], 'only the confirmed server launches, pinned to the reviewed configuration')
}

{
  const { host, launched } = hostWithRecorder()
  await host.connectEnabled(async () => { throw new Error('no window') })
  assert.deepEqual(launched, [], 'a failed confirmation fails closed')
}
console.log('MCP auto-connect startup confirmation tests passed')
