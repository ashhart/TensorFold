import { McpHttpTransport, type McpHttpDeps } from './mcp-http'
import type { McpEnvelope } from './mcp-envelope'
import type { McpServerConfig, McpServerRuntime } from './types'

export interface McpHttpHostState {
  config: McpServerConfig
  runtime: McpServerRuntime
  generation: number
  http: McpHttpTransport | null
}

export async function connectMcpHttp(
  state: McpHttpHostState,
  deps: McpHttpDeps,
  check: () => void,
  refresh: () => Promise<void>,
  receive: (message: McpEnvelope) => void,
): Promise<McpServerRuntime> {
  const generation = state.generation
  const transport = new McpHttpTransport(state.config, (message) => {
    if (state.generation === generation && state.http === transport) receive(message)
  }, () => {
    if (state.generation === generation) state.runtime = {
      ...state.runtime, status: 'error', tools: [], resources: [], prompts: [],
      lastError: 'MCP session expired; reconnect before another request.',
    }
  }, deps)
  state.http = transport
  try {
    const initialized = await transport.initialize()
    check()
    state.runtime = { ...state.runtime, capabilities: initialized.capabilities, serverInfo: initialized.serverInfo }
    await refresh()
    check()
    state.runtime = { ...state.runtime, status: 'connected', lastConnectedAt: Date.now(), lastError: null }
    return state.runtime
  } catch (error) {
    if (state.generation === generation) {
      state.runtime = { ...state.runtime, status: 'error', tools: [], resources: [], prompts: [],
        lastError: error instanceof Error ? error.message : 'MCP HTTP connection failed.' }
      state.http = null
    }
    await transport.close()
    throw error
  }
}
