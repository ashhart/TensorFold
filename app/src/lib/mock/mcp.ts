import type { McpServerConfig, McpServerSnapshot, McpSnapshot, McpToolDefinition } from '../types'
import { ago, mockState } from './state'

mockState.mockMcpServers = [
  { id: 'filesystem_demo', name: 'Filesystem demo', transport: 'stdio', command: 'npx', args: ['-y', '@modelcontextprotocol/server-filesystem', '/Users/example/Projects'], cwd: null, env: {}, enabled: true, autoConnect: false, approvalMode: 'ask', createdAt: ago(120), updatedAt: ago(10) },
]
mockState.mockMcpStopped = new Set<string>()

function mockMcpTools(server: McpServerConfig): McpToolDefinition[] {
  if (!server.enabled) return []
  return [
    {
      serverId: server.id,
      serverName: server.name,
      approvalMode: server.approvalMode,
      name: 'list_allowed_directories',
      callName: `mcp__${server.id}__list_allowed_directories`,
      title: 'List allowed directories',
      description: 'The filesystem roots this MCP server can access.',
      inputSchema: { type: 'object', properties: {} },
      readOnlyHint: true,
    },
    {
      serverId: server.id,
      serverName: server.name,
      approvalMode: server.approvalMode,
      name: 'write_file',
      callName: `mcp__${server.id}__write_file`,
      title: 'Write file',
      description: 'Write a file through the MCP filesystem server.',
      inputSchema: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } }, required: ['path', 'content'] },
      destructiveHint: true,
    },
  ]
}

function mockMcpResources(server: McpServerConfig) {
  if (!server.enabled) return []
  return [
    {
      serverId: server.id,
      serverName: server.name,
      uri: 'file:///Users/example/Projects/README.md',
      name: 'README.md',
      title: 'Project README',
      description: 'Demo MCP resource exposed by the filesystem server.',
      mimeType: 'text/markdown',
    },
  ]
}

function mockMcpPrompts(server: McpServerConfig) {
  if (!server.enabled) return []
  return [
    {
      serverId: server.id,
      serverName: server.name,
      name: 'summarize_project',
      title: 'Summarize the selected project resource.',
      description: 'Summarize the selected project resource.',
      arguments: [{ name: 'uri', description: 'Project resource URI', required: true }],
    },
  ]
}

export function mockMcpSnapshot(): McpSnapshot {
  const servers: McpServerSnapshot[] = mockState.mockMcpServers.map((server) => {
    const connected = server.enabled && !mockState.mockMcpStopped.has(server.id)
    const tools = connected ? mockMcpTools(server) : []
    const resources = connected ? mockMcpResources(server) : []
    const prompts = connected ? mockMcpPrompts(server) : []
    return {
      ...server,
      env: Object.fromEntries(Object.keys(server.env ?? {}).map((key) => [key, '[set]'])),
      headers: Object.fromEntries(Object.entries(server.headers ?? {}).map(([key, value]) => [key, value ? '[set]' : ''])),
      runtime: {
        id: server.id,
        status: connected ? 'connected' : 'stopped',
        pid: connected ? 4242 : null,
        provenance: connected ? { commandPath: '/usr/local/bin/npx', commandSha256: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', checkedAt: ago(8) } : null,
        serverInfo: connected ? { name: server.name, version: 'demo' } : null,
        capabilities: connected ? { tools: { listChanged: true }, resources: { listChanged: true }, prompts: { listChanged: true } } : null,
        tools,
        resources,
        prompts,
        lastConnectedAt: connected ? ago(8) : null,
        lastError: null,
        logs: connected ? ['Demo MCP server connected.', `${tools.length} tools discovered.`] : [],
      },
    }
  })
  return {
    servers,
    tools: servers.flatMap((server) => server.runtime.tools),
    resources: servers.flatMap((server) => server.runtime.resources),
    prompts: servers.flatMap((server) => server.runtime.prompts),
    updatedAt: Date.now(),
  }
}
