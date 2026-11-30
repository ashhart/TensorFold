import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { McpHost, createMcpServer } from './mcp-client'
import type { McpServerConfig, McpServerRuntime } from './types'

interface RpcMessage {
  id?: string | number
  method?: string
  params?: { name?: string; requestId?: string | number }
}

interface StdioInternals {
  getState(config: McpServerConfig): {
    pending: Map<string | number, unknown>
    runtime: McpServerRuntime
    proc: unknown
  }
  request(state: unknown, method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal): Promise<unknown>
}

function trackAbortListeners(signal: AbortSignal) {
  const counts = { added: 0, removed: 0 }
  const add = signal.addEventListener.bind(signal)
  const remove = signal.removeEventListener.bind(signal)
  Object.defineProperty(signal, 'addEventListener', {
    value: (type: string, listener: EventListenerOrEventListenerObject | null, options?: boolean | AddEventListenerOptions) => {
      counts.added++
      add(type, listener, options)
    },
  })
  Object.defineProperty(signal, 'removeEventListener', {
    value: (type: string, listener: EventListenerOrEventListenerObject | null, options?: boolean | EventListenerOptions) => {
      counts.removed++
      remove(type, listener, options)
    },
  })
  return counts
}

async function main() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tf-mcp-stdio-cancel-'))
  const record = path.join(root, 'requests.jsonl')
  const fixture = path.join(__dirname, 'test-fixtures', 'mcp-stdio-withhold.mjs')
  await fs.writeFile(record, '')
  const config = createMcpServer({
    id: 'stdio-cancel-fixture',
    name: 'Stdio cancellation fixture',
    command: process.execPath,
    args: [fixture, record],
    cwd: path.dirname(fixture),
  })
  const host = new McpHost()
  // Private access permits a short request timeout and direct pending-state assertions.
  const internals = host as unknown as StdioInternals
  const state = internals.getState(config)
  const previousUnsandboxed = process.env.VONTRA_ALLOW_UNSANDBOXED_MCP
  process.env.VONTRA_ALLOW_UNSANDBOXED_MCP = '1'

  async function messages(): Promise<RpcMessage[]> {
    return (await fs.readFile(record, 'utf8')).trim().split('\n').filter(Boolean).map((line) => JSON.parse(line))
  }

  async function waitFor(predicate: (entries: RpcMessage[]) => boolean): Promise<RpcMessage[]> {
    const deadline = Date.now() + 2000
    while (Date.now() < deadline) {
      const entries = await messages()
      if (predicate(entries)) return entries
      await sleep(10)
    }
    throw new Error('Timed out waiting for the stdio fixture request.')
  }

  try {
    host.setConfigs([config])
    await host.connect(config.id)
    const tool = host.toolDefinitions().find((candidate) => candidate.name === 'hold')
    const replyTool = host.toolDefinitions().find((candidate) => candidate.name === 'reply')
    assert.ok(tool)
    assert.ok(replyTool)
    const connectedRuntime = state.runtime
    const connectedProcess = state.proc
    const disconnectedAbort = new AbortController()
    const disconnectedListeners = trackAbortListeners(disconnectedAbort.signal)
    disconnectedAbort.abort()
    const beforeDisconnectedAbort = await messages()
    const connect = host.connect
    let reconnects = 0
    host.connect = async (id, expectedFingerprint) => {
      reconnects++
      return connect.call(host, id, expectedFingerprint)
    }
    state.runtime = { ...state.runtime, status: 'errored', lastError: 'Retained catalog after transport failure.' }
    try {
      await Promise.race([
        assert.rejects(host.callTool(tool.callName, {}, disconnectedAbort.signal), /cancelled/),
        sleep(1000, undefined, { ref: false }).then(() => {
          throw new Error('Disconnected pre-abort did not reject promptly.')
        }),
      ])
      assert.equal(reconnects, 0)
      assert.equal(state.proc, connectedProcess)
      assert.deepEqual(await messages(), beforeDisconnectedAbort)
      assert.deepEqual(disconnectedListeners, { added: 0, removed: 0 })
    } finally {
      state.runtime = connectedRuntime
      host.connect = connect
    }

    const preAbort = new AbortController()
    const preListeners = trackAbortListeners(preAbort.signal)
    preAbort.abort()
    await assert.rejects(host.callTool(tool.callName, {}, preAbort.signal), /cancelled/)
    assert.equal(state.pending.size, 0)
    assert.deepEqual(preListeners, { added: 0, removed: 0 })
    assert.equal((await messages()).filter((entry) => entry.method === 'tools/call').length, 0)

    const midAbort = new AbortController()
    const midListeners = trackAbortListeners(midAbort.signal)
    const held = host.callTool(tool.callName, {}, midAbort.signal)
    const transmitted = await waitFor((entries) => entries.some((entry) => entry.method === 'tools/call'))
    const request = transmitted.find((entry) => entry.method === 'tools/call')
    assert.ok(request)
    assert.ok(request.id !== undefined)
    midAbort.abort()
    await Promise.race([
      assert.rejects(held, /cancelled/),
      sleep(1000, undefined, { ref: false }).then(() => { throw new Error('Stdio abort did not reject promptly.') }),
    ])
    assert.equal(state.pending.size, 0)
    assert.deepEqual(midListeners, { added: 1, removed: 1 })
    const cancelled = await waitFor((entries) => entries.some((entry) => entry.method === 'notifications/cancelled'))
    const notifications = cancelled.filter((entry) => entry.method === 'notifications/cancelled')
    assert.equal(notifications.length, 1)
    assert.equal(notifications[0].params?.requestId, request.id)

    const replyController = new AbortController()
    const replyListeners = trackAbortListeners(replyController.signal)
    assert.equal((await host.callTool(replyTool.callName, {}, replyController.signal)).output, 'completed')
    assert.equal(state.pending.size, 0)
    assert.deepEqual(replyListeners, { added: 1, removed: 1 })

    const timeoutController = new AbortController()
    const timeoutListeners = trackAbortListeners(timeoutController.signal)
    await assert.rejects(internals.request(state, 'tools/call', { name: 'hold', arguments: {} }, 25, timeoutController.signal), /timed out/)
    assert.equal(state.pending.size, 0)
    assert.deepEqual(timeoutListeners, { added: 1, removed: 1 })

    const shutdownController = new AbortController()
    const shutdownListeners = trackAbortListeners(shutdownController.signal)
    const shutdownCall = host.callTool(tool.callName, {}, shutdownController.signal)
    const shutdownRejection = assert.rejects(shutdownCall, /stopped/)
    await waitFor((entries) => entries.filter((entry) => entry.method === 'tools/call').length === 4)
    await host.disconnect(config.id)
    await shutdownRejection
    assert.equal(state.pending.size, 0)
    assert.deepEqual(shutdownListeners, { added: 1, removed: 1 })
    assert.equal((await messages()).filter((entry) => entry.method === 'notifications/cancelled').length, 1)
  } finally {
    await host.shutdown()
    await fs.rm(root, { recursive: true, force: true })
    if (previousUnsandboxed === undefined) delete process.env.VONTRA_ALLOW_UNSANDBOXED_MCP
    else process.env.VONTRA_ALLOW_UNSANDBOXED_MCP = previousUnsandboxed
  }
  console.log('MCP stdio pre-abort, cancellation and listener cleanup passed')
}

void main()
