import { useState } from 'react'
import type { McpServerConfig } from '../lib/types'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import { Input, Button, Toggle } from './ui'

export function McpHttpFields({ draft, change }: {
  draft: Partial<McpServerConfig>
  change: (patch: Partial<McpServerConfig>) => void
}) {
  const tx = useAuthoredText()
  const [renameRefused, setRenameRefused] = useState(false)
  const entries = Object.entries(draft.headers ?? {})
  const header = (index: number, key: string, value: string) => {
    if (key !== entries[index]?.[0] && (value === '••••••••' || value === '[set]')) {
      setRenameRefused(true)
      return
    }
    setRenameRefused(false)
    const next = entries.map(([name, text], i) => i === index ? [key, value] : [name, text])
    if (next.some(([name], i) => i !== index && name.toLowerCase() === key.toLowerCase())) return
    change({ headers: Object.fromEntries(next) })
  }
  return <div className="mt-3 space-y-3 rounded-xl border border-line bg-card-2 p-3">
    <label className="block text-[13px] text-ink-2">{tx('MCP endpoint URL')}
      <Input value={draft.url || ''} onChange={(event) => change({ url: event.target.value })}
        placeholder="https://example.com/mcp" spellCheck={false} />
    </label>
    <div className="flex items-center gap-2 text-[13px] text-ink-2">
      <Toggle checked={draft.allowPrivateNetwork === true}
        onChange={(allowPrivateNetwork) => change({ allowPrivateNetwork })} label={tx('Allow private network access')} />
      {tx('Allow private network access')}
    </div>
    <p className="text-[12px] text-ink-2">{tx('Public endpoints require HTTPS. Enable private access for a local or LAN server.')}</p>
    <div className="text-[13px] font-medium text-ink-2">{tx('Request headers')}</div>
    {entries.map(([name, value], index) => <div key={index} className="flex gap-2">
      <Input aria-label={tx('Header name')} value={name} onChange={(event) => header(index, event.target.value, value)}
        spellCheck={false} autoComplete="off" />
      <Input aria-label={tx('Header value')} type="password" value={value}
        onChange={(event) => header(index, name, event.target.value)} autoComplete="new-password" />
      <Button size="sm" variant="ghost" onClick={() => change({ headers: Object.fromEntries(entries.filter((_, i) => i !== index)) })}>
        {tx('Remove')}
      </Button>
    </div>)}
    {renameRefused && <p role="alert" className="text-[12px] text-danger">{tx('Re-enter the saved header value before renaming the header.')}</p>}
    <Button size="sm" variant="ghost" disabled={entries.length >= 32} onClick={() => {
      let name = 'authorization', index = 1
      while (entries.some(([key]) => key.toLowerCase() === name)) name = `x-header-${index++}`
      change({ headers: { ...draft.headers, [name]: '' } })
    }}>{tx('Add header')}</Button>
    <p className="text-[12px] text-ink-2">{tx('Saved header values stay masked. Re-enter them after changing the endpoint.')}</p>
  </div>
}
