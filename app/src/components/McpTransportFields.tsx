import type { McpServerConfig } from '../lib/types'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import { McpHttpFields } from './McpHttpFields'
import { Input } from './ui'

export function Labeled({ label, children }: { label: string; children: React.ReactNode }) {
  const tx = useAuthoredText()
  return (
    <label className="block">
      <div className="mb-1.5 text-[13px] font-medium text-ink-2">{label}</div>
      {children}
    </label>
  )
}

export type McpTransportDraft = Partial<McpServerConfig> & { argsText?: string; envAllowlistText?: string }

export function McpTransportFields({ draft, change }: {
  draft: McpTransportDraft
  change: (patch: McpTransportDraft) => void
}) {
  const tx = useAuthoredText()
  return <>
    <label className="mb-3 block text-[13px] text-ink-2">{tx('Transport')}
      <select className="ml-2 rounded-lg border border-line bg-card px-2 py-1.5 text-ink"
        value={draft.transport || 'stdio'} onChange={(event) => change({
          transport: event.target.value === 'streamable_http' ? 'streamable_http' : 'stdio', headers: {},
        })}>
        <option value="stdio">{tx('Local process (stdio)')}</option>
        <option value="streamable_http">Streamable HTTP</option>
      </select>
    </label>
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
      <Labeled label={tx('Name')}><Input value={draft.name || ''} onChange={(event) => change({ name: event.target.value })} placeholder={tx('Filesystem')} /></Labeled>
      {draft.transport !== 'streamable_http' && <>
        <Labeled label={tx('Command')}><Input value={draft.command || ''} onChange={(event) => change({ command: event.target.value })} placeholder='npx' spellCheck={false} /></Labeled>
        <Labeled label={tx('Arguments')}><Input value={draft.argsText || ''} onChange={(event) => change({ argsText: event.target.value })} placeholder='-y @modelcontextprotocol/server-filesystem ~/Projects' spellCheck={false} /></Labeled>
        <Labeled label={tx('Working directory')}><Input value={draft.cwd || ''} onChange={(event) => change({ cwd: event.target.value })} placeholder={tx('optional')} spellCheck={false} /></Labeled>
      </>}
    </div>
    {draft.transport === 'streamable_http' && <McpHttpFields draft={draft} change={change} />}
  </>
}
