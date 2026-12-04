import type { McpServerConfig } from '../lib/types'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import { parseMcpArguments } from '../lib/plugin-library'

export { McpHttpFields } from './McpHttpFields'

// A saved draft's transport fields; a Streamable HTTP server is sent no process arguments.
export function mcpTransportPayload(draft: Partial<McpServerConfig> & { argsText?: string }): Partial<McpServerConfig> {
  const http = draft.transport === 'streamable_http'
  return {
    transport: http ? 'streamable_http' : 'stdio',
    url: draft.url,
    headers: draft.headers,
    allowPrivateNetwork: draft.allowPrivateNetwork === true,
    args: http ? [] : parseMcpArguments(draft.argsText || ''),
  }
}

// The draft's transport choice; switching transport drops destination-bound headers.
export function McpTransportPicker<T extends Partial<McpServerConfig>>({ draft, set }: { draft: T; set: (next: T) => void }) {
  const tx = useAuthoredText()
  return <label className="mb-3 block text-[13px] text-ink-2">{tx("Transport")}
    <select className="ml-2 rounded-lg border border-line bg-card px-2 py-1.5 text-ink"
      value={draft.transport || 'stdio'} onChange={(event) => set({ ...draft,
        transport: event.target.value === 'streamable_http' ? 'streamable_http' : 'stdio', headers: {} })}>
      <option value="stdio">{tx("Local process (stdio)")}</option>
      <option value="streamable_http">Streamable HTTP</option>
    </select>
  </label>
}
