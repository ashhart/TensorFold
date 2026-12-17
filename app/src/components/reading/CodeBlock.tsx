import { useAuthoredText } from '../../lib/preferences/useAuthoredText'
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { detectPreviewableArtifact, type ArtifactPreviewTelemetry } from '../../lib/artifact-preview'
import { Icon } from '../../lib/icons'
import { api } from '../../lib/ipc'
import { highlight } from '../../lib/highlight'
import { ArtifactPreviewModal } from './ArtifactPreviewModal'
import { useArtifactTelemetry } from './artifact-telemetry'

const control = 'min-h-8 rounded-md px-2 py-1 text-[12px] font-medium text-ink-2 hover:bg-ink-5 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent'
const previewControl = 'inline-flex min-h-8 items-center gap-1 rounded-md bg-accent-soft px-2.5 py-1 text-[12px] font-medium text-accent transition-colors hover:bg-accent hover:text-accent-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent'

// Keep block choices local while later Markdown streams in so wrap, collapse, and preview stay stable.
export const CodeBlock = memo(function CodeBlock({
  code,
  language,
  telemetry,
}: {
  code: string
  language?: string
  telemetry?: ArtifactPreviewTelemetry | null
}) {
  const tx = useAuthoredText()
  const inheritedTelemetry = useArtifactTelemetry()
  const activeTelemetry = telemetry ?? inheritedTelemetry
  const [wrap, setWrap] = useState(false), [collapsed, setCollapsed] = useState(false)
  const [previewOpen, setPreviewOpen] = useState(false)
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null), mounted = useRef(true)
  const previewable = useMemo(() => detectPreviewableArtifact({ code, language }), [code, language])
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; if (timer.current) clearTimeout(timer.current) } }, [])
  const copy = async () => {
    try {
      const result = await api.writeClipboard(code)
      if (!mounted.current) return
      setCopyState(result?.ok === false ? 'failed' : 'copied')
    } catch { if (mounted.current) setCopyState('failed') }
    if (timer.current) clearTimeout(timer.current)
    if (mounted.current) timer.current = setTimeout(() => { if (mounted.current) setCopyState('idle') }, 1800)
  }
  const lines = code.split('\n').length
  return <div className="my-3 min-w-0 overflow-hidden rounded-lg border border-line bg-card-2">
    <div className="flex flex-wrap items-center gap-1 border-b border-line px-2 py-1">
      <span className="mr-auto px-1 text-[12px] text-ink-3">{language || tx("Code")} · {lines} {lines === 1 ? tx("line") : tx("lines")}</span>
      {previewable && (
        <button type="button" className={previewControl} onClick={() => setPreviewOpen(true)} title={tx("Preview HTML/SVG artifact")}>
          <Icon name="play" size={11} />
          {tx("Preview")}
        </button>
      )}
      <button type="button" className={control} aria-pressed={wrap} onClick={() => setWrap((value) => !value)}>{tx("Wrap")}</button>
      <button type="button" className={control} aria-expanded={!collapsed} onClick={() => setCollapsed((value) => !value)}>{collapsed ? tx("Expand code") : tx("Collapse code")}</button>
      <button type="button" className={control} onClick={() => void copy()}>{copyState === 'copied' ? tx("Copied") : tx("Copy code")}</button>
    </div>
    <div hidden={collapsed}><pre tabIndex={0} aria-label={language ? tx("{value0} block", { value0: language }) : tx("Code block")} className={`scroll-thin max-h-[32rem] overflow-auto p-3 text-[13px] focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent ${wrap ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'}`}><code className="syn-code">{code.length <= 128_000 ? highlight(code, language) : code}</code></pre></div>
    <span role="status" aria-live="polite" className={copyState === 'failed' ? 'block px-3 py-1 text-[12px] text-danger' : 'sr-only'}>{copyState === 'copied' ? tx("Code copied to clipboard.") : copyState === 'failed' ? tx("Copy failed. Select the code and copy it manually.") : ''}</span>
    {previewOpen && previewable && (
      <ArtifactPreviewModal artifact={previewable} telemetry={activeTelemetry} onClose={() => setPreviewOpen(false)} />
    )}
  </div>
})
