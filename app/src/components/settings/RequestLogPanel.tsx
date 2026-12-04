import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../lib/ipc'
import { useAuthoredText } from '../../lib/preferences/useAuthoredText'
import { Button, Input } from '../ui'
import type { RequestLogEntry, RequestLogSnapshot } from '../../../shared/request-log-view'

// The environment variable the engine reads; the panel shows the file it names.
const envName = 'TENSORFOLD_REQUEST_LOG'

// Pure path-field state, shared with the regression test: a typed value is a custom override,
// a blank one drops the flag so the next refresh shows the server-resolved default again.
export const markTypedPath = (value: string): boolean => value.trim().length > 0
export const typedPathOverride = (edited: boolean, value: string): string | undefined =>
  edited ? value.trim() || undefined : undefined
export const displayedPath = (edited: boolean, current: string, resultPath: string | null): string =>
  edited ? current : resultPath ?? ''

// A read-only view of the request log: the requests it recorded and the reply beside each one.
export function RequestLogPanel() {
  const tx = useAuthoredText()
  const [path, setPath] = useState('')
  const [snapshot, setSnapshot] = useState<RequestLogSnapshot | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const readSeq = useRef(0)
  // True once the human typed a path: only then does Refresh resend it as an explicit override,
  // so an auto-filled default never pins the view to a stale file across a relaunch.
  const edited = useRef(false)

  const load = useCallback(async (requested?: string) => {
    const seq = readSeq.current + 1
    readSeq.current = seq
    setBusy(true)
    setNotice(null)
    try {
      const next = await api.requestLogViewRead(requested ? { path: requested } : {})
      if (seq !== readSeq.current) return
      setSnapshot(next)
      setPath(current => displayedPath(edited.current, current, next.path))
      setSelected(current => (current && next.entries.some(entry => entry.id === current) ? current : next.entries.at(-1)?.id ?? null))
    } catch (error) {
      if (seq === readSeq.current) setNotice(error instanceof Error ? error.message : String(error))
    } finally {
      if (seq === readSeq.current) setBusy(false)
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const entry: RequestLogEntry | null = snapshot?.entries.find(row => row.id === selected) ?? null
  const rows = [...(snapshot?.entries ?? [])].reverse()
  const state = (row: RequestLogEntry) => (row.status === 0 ? tx('pending') : row.status >= 400 ? tx('Error') : String(row.status))
  const facts = entry ? [
    { name: 'finish_reason', value: entry.finishReason ?? '' },
    { name: 'prompt_tokens', value: entry.promptTokens === null ? '' : String(entry.promptTokens) },
    { name: 'cached_tokens', value: entry.cachedTokens === null ? '' : String(entry.cachedTokens) },
    { name: 'completion_tokens', value: entry.completionTokens === null ? '' : String(entry.completionTokens) },
    { name: 'queue_ms', value: entry.queueMs === null ? '' : String(entry.queueMs) },
    { name: 'ttft_ms', value: entry.ttftMs === null ? '' : String(entry.ttftMs) },
    { name: 'decode_tps', value: entry.decodeTps === null ? '' : String(entry.decodeTps) },
    { name: 'stream', value: entry.stream ? 'true' : '' },
    { name: 'truncated', value: entry.truncated ? 'true' : '' },
  ].filter(fact => fact.value !== '') : []

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2">
        <div className="min-w-0 flex-1">
          <Input value={path} onChange={event => { const next = event.target.value; edited.current = markTypedPath(next); setPath(next) }} placeholder={envName} aria-label={envName} />
        </div>
        <Button variant="default" onClick={() => void load(typedPathOverride(edited.current, path))} disabled={busy}>{busy ? tx('Reading') : tx('Refresh')}</Button>
      </div>
      {notice && <div role="alert" className="rounded-lg border border-line bg-card-2 px-3 py-2 text-[13px] text-ink-2">{notice}</div>}
      {snapshot && !snapshot.read && <div className="rounded-lg border border-line bg-card-2 px-3 py-2 text-[13px] text-ink-2">{snapshot.reason ?? tx('None')}</div>}
      {snapshot?.read && snapshot.entries.length === 0 && <div className="rounded-lg border border-line bg-card-2 px-3 py-2 text-[13px] text-ink-2">{tx('None')}</div>}
      {snapshot?.read && snapshot.entries.length > 0 && (
        <div className="grid gap-3 md:grid-cols-2">
          <ul aria-label={envName} className="max-h-72 space-y-1 overflow-auto rounded-lg border border-line bg-card p-2">
            {rows.map(row => (
              <li key={row.id}>
                <button type="button" onClick={() => setSelected(row.id)} aria-current={row.id === selected ? 'true' : undefined} className={`w-full rounded-md px-2 py-1.5 text-left text-[13px] ${row.id === selected ? 'bg-card-2 text-ink' : 'text-ink-2 hover:bg-card-2'}`}>
                  <span className="tabular-nums">{state(row)}</span> · {row.model ?? '—'} · {row.id}
                </button>
              </li>
            ))}
          </ul>
          <div className="rounded-lg border border-line bg-card p-3 text-[13px] text-ink-2">
            {entry && (
              <div className="space-y-2">
                <div className="grid gap-x-4 gap-y-1 text-[12px] text-ink-3 sm:grid-cols-2">
                  {facts.map(fact => <div key={fact.name} className="truncate"><span className="tabular-nums">{fact.name}</span>: {fact.value}</div>)}
                </div>
                {entry.error && <div className="break-words rounded-md border border-line bg-card-2 px-2 py-1.5">{entry.error}</div>}
                {entry.reasoning && (
                  <div>
                    <div className="mb-1 text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-4">{tx('Reasoning')}</div>
                    <div className="whitespace-pre-wrap break-words">{entry.reasoning}</div>
                  </div>
                )}
                <div>
                  <div className="mb-1 text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-4">{tx('Text')}</div>
                  <div className="whitespace-pre-wrap break-words">{entry.text}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
      {snapshot?.truncated && <div className="text-[12px] text-ink-3">truncated</div>}
    </div>
  )
}
