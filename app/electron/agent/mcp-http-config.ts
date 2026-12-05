import { createHash } from 'node:crypto'
import { assertConnectorBaseUrl } from './security'
import type { McpServerConfig } from './types'

const RESERVED = new Set(['host', 'connection', 'content-length', 'content-type', 'accept', 'cookie', 'set-cookie',
  'transfer-encoding', 'upgrade', 'proxy-authorization', 'mcp-session-id', 'mcp-protocol-version', 'last-event-id', 'origin'])

export function mcpHttpUrl(raw: unknown, allowPrivateNetwork = false): string {
  if (typeof raw !== 'string' || !raw.trim() || raw.length > 4096) throw new Error('MCP endpoint URL is required.')
  assertConnectorBaseUrl(raw, 'MCP endpoint', { allowPrivateNetwork })
  const url = new URL(raw.trim())
  if (url.search || url.hash) throw new Error('MCP endpoint URL cannot contain a query or fragment; use headers for secrets.')
  return url.href
}

export function mcpHttpHeaders(raw: unknown): Record<string, string> {
  if (raw == null) return {}
  if (typeof raw !== 'object' || Array.isArray(raw)) throw new Error('MCP HTTP headers must be an object.')
  const entries = Object.entries(raw)
  if (entries.length > 32) throw new Error('MCP HTTP headers exceed the 32 header limit.')
  const result = new Map<string, string>()
  let bytes = 0
  for (const [key, value] of entries) {
    const name = key.toLowerCase()
    if (!/^[!#$%&'*+.^_`|~0-9a-z-]+$/.test(name) || name.length > 128 || RESERVED.has(name)
      || name.startsWith('sec-') || name.startsWith('proxy-')) throw new Error('MCP HTTP header name is invalid or reserved.')
    if (result.has(name)) throw new Error('MCP HTTP header names must be unique ignoring case.')
    if (typeof value !== 'string' || /[^\t\x20-\x7e]/.test(value)) throw new Error('MCP HTTP header value is invalid.')
    bytes += Buffer.byteLength(name) + Buffer.byteLength(value)
    if (bytes > 16 * 1024) throw new Error('MCP HTTP headers exceed the 16 KiB limit.')
    result.set(name, value)
  }
  return Object.fromEntries(result)
}

export function mcpHttpManifestIdentity(config: McpServerConfig): Record<string, unknown> {
  const headers = Object.entries(mcpHttpHeaders(config.headers)).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
  return {
    transport: 'streamable_http',
    url: mcpHttpUrl(config.url, config.allowPrivateNetwork === true),
    allowPrivateNetwork: config.allowPrivateNetwork === true,
    headersSha256: createHash('sha256').update(JSON.stringify(headers)).digest('hex'),
  }
}

export function verifyMcpHttpManifest(config: McpServerConfig, manifest: Record<string, unknown>): string | null {
  const identity = mcpHttpManifestIdentity(config)
  for (const key of Object.keys(identity)) {
    if (manifest[key] !== identity[key]) return `MCP manifest ${key} does not match the HTTP configuration.`
  }
  return null
}
