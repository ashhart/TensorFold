import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  ARTIFACT_PREVIEW_SANDBOX,
  buildStandaloneHtmlFile,
  formatCountNumber,
  formatSpeedNumber,
  isArtifactPreviewUrl,
  saveHtmlBlob,
  toTrustedPreviewSrcDoc,
  type ArtifactPreviewTelemetry,
  type PreviewableArtifact,
} from '../../lib/artifact-preview'
import { Icon } from '../../lib/icons'
import { api } from '../../lib/ipc'
import { currentIntlLocale } from '../../lib/preferences/current-locale'
import { useAuthoredText } from '../../lib/preferences/useAuthoredText'

export interface ArtifactPreviewModalProps {
  artifact: PreviewableArtifact
  telemetry?: ArtifactPreviewTelemetry | null
  onClose: () => void
  onSaveHtml?: (html: string, filename: string) => boolean
}

type PreviewSessionState =
  | { mode: 'loading' }
  | { mode: 'protocol'; token: string; url: string }
  | { mode: 'srcdoc' }

const toolbarBtn = 'inline-flex h-7 items-center gap-1.5 rounded-lg border border-line bg-card px-2.5 text-[12px] font-medium text-ink-2 transition-colors hover:bg-ink-5 hover:text-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent'

export function ArtifactPreviewModal({ artifact, telemetry, onClose, onSaveHtml }: ArtifactPreviewModalProps) {
  const tx = useAuthoredText()
  const intlLocale = currentIntlLocale()
  const titleId = useId()
  const hasDesktopProtocol = typeof api.createArtifactPreview === 'function'
  const [sessionState, setSessionState] = useState<PreviewSessionState>(() => (hasDesktopProtocol ? { mode: 'loading' } : { mode: 'srcdoc' }))
  const [reloadKey, setReloadKey] = useState(0)
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const [saveState, setSaveState] = useState<'idle' | 'saved' | 'failed'>('idle')
  const frameRef = useRef<HTMLIFrameElement>(null)
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const mounted = useRef(true)

  const displayTitle = artifact.titleKey === 'Canvas Preview'
    ? tx("Canvas Preview")
    : artifact.titleKey === 'SVG Preview'
      ? tx("SVG Preview")
      : artifact.titleKey === 'HTML Preview'
        ? tx("HTML Preview")
        : artifact.title

  const standaloneHtml = useMemo(() => buildStandaloneHtmlFile({ ...artifact, title: displayTitle }), [artifact, displayTitle])
  const srcDocBinding = useMemo(() => toTrustedPreviewSrcDoc(artifact.srcDoc), [artifact.srcDoc])
  const decodeNumber = useMemo(() => formatSpeedNumber(telemetry?.decodeTokensPerSecond, intlLocale), [telemetry?.decodeTokensPerSecond, intlLocale])
  const prefillNumber = useMemo(() => formatSpeedNumber(telemetry?.prefillTokensPerSecond, intlLocale), [telemetry?.prefillTokensPerSecond, intlLocale])
  const speedLabel = decodeNumber ? `${decodeNumber} ${tx("tok/s")}` : null
  const speedTitle = useMemo(() => {
    if (!telemetry || !decodeNumber) return undefined
    const parts = [tx("Decode: {speed} tok/s", { speed: decodeNumber })]
    if (prefillNumber) parts.push(tx("Prefill: {speed} tok/s", { speed: prefillNumber }))
    if (typeof telemetry.completionTokens === 'number' && Number.isFinite(telemetry.completionTokens) && telemetry.completionTokens > 0) {
      parts.push(tx("Output: {count} tokens", { count: formatCountNumber(telemetry.completionTokens, intlLocale) }))
    }
    if (telemetry.model) parts.push(telemetry.model)
    return parts.join(' · ')
  }, [telemetry, decodeNumber, prefillNumber, intlLocale, tx])

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      if (copyTimer.current) clearTimeout(copyTimer.current)
      if (saveTimer.current) clearTimeout(saveTimer.current)
    }
  }, [])

  // In Electron desktop, serve preview via isolated tf-preview:// protocol with its own strict response CSP.
  useEffect(() => {
    if (typeof api.createArtifactPreview !== 'function') {
      setSessionState({ mode: 'srcdoc' })
      return
    }
    let active = true
    let activeToken: string | null = null
    setSessionState({ mode: 'loading' })
    const release = (token: string) => {
      if (typeof api.releaseArtifactPreview === 'function') {
        void Promise.resolve(api.releaseArtifactPreview(token)).catch(() => {})
      }
    }
    void Promise.resolve(api.createArtifactPreview({ source: artifact.source, kind: artifact.kind }))
      .then((session) => {
        if (!session || !isArtifactPreviewUrl(session.url)) {
          if (active) setSessionState({ mode: 'srcdoc' })
          return
        }
        if (!active) {
          release(session.token)
          return
        }
        activeToken = session.token
        setSessionState({ mode: 'protocol', token: session.token, url: session.url })
      })
      .catch(() => {
        if (active) setSessionState({ mode: 'srcdoc' })
      })
    return () => {
      active = false
      if (activeToken) release(activeToken)
    }
  }, [artifact.source, artifact.kind])

  // Assign TrustedHTML directly on the iframe node when fallback srcdoc runs under Trusted Types enforcement.
  useEffect(() => {
    if (sessionState.mode === 'srcdoc' && srcDocBinding.trusted != null && frameRef.current) {
      ;(frameRef.current as unknown as { srcdoc: unknown }).srcdoc = srcDocBinding.trusted
    }
  }, [sessionState.mode, srcDocBinding, reloadKey])

  useEffect(() => {
    if (typeof window === 'undefined' || !window.addEventListener) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault()
        onClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const reload = () => setReloadKey((value) => value + 1)

  const copyHtml = async () => {
    try {
      const result = await api.writeClipboard(standaloneHtml)
      if (!mounted.current) return
      setCopyState(result?.ok === false ? 'failed' : 'copied')
    } catch {
      if (mounted.current) setCopyState('failed')
    }
    if (copyTimer.current) clearTimeout(copyTimer.current)
    if (mounted.current) copyTimer.current = setTimeout(() => { if (mounted.current) setCopyState('idle') }, 1800)
  }

  const saveHtml = () => {
    const ok = (onSaveHtml ?? saveHtmlBlob)(standaloneHtml, artifact.filename)
    setSaveState(ok ? 'saved' : 'failed')
    if (saveTimer.current) clearTimeout(saveTimer.current)
    if (mounted.current) saveTimer.current = setTimeout(() => { if (mounted.current) setSaveState('idle') }, 1800)
  }

  const statusMessage = copyState === 'copied'
    ? tx("HTML copied to clipboard.")
    : copyState === 'failed'
      ? tx("Copy failed.")
      : saveState === 'saved'
        ? tx("HTML saved.")
        : saveState === 'failed'
          ? tx("Save failed.")
          : ''

  const modal = (
    <div
      className="fixed inset-0 z-[70] flex items-center justify-center p-4 fade-in"
      onClick={onClose}
    >
      <div className="absolute inset-0 bg-black/50 backdrop-blur-[2px]" />
      <div
        role="dialog"
        aria-modal={true}
        aria-labelledby={titleId}
        className="relative flex h-[min(86vh,820px)] w-[min(1040px,calc(100vw-32px))] flex-col overflow-hidden rounded-2xl border border-line bg-card shadow-pop"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex flex-wrap items-center gap-2 border-b border-line bg-card-2 px-3.5 py-2.5">
          <Icon name="browser" size={15} className="shrink-0 text-accent" />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <h2 id={titleId} className="truncate text-[14px] font-semibold text-ink">{displayTitle}</h2>
              <span className="shrink-0 rounded border border-line bg-card px-1.5 py-0.5 font-mono text-[11px] uppercase text-ink-3">
                {artifact.kind}
              </span>
              {speedLabel && (
                <span
                  data-testid="artifact-preview-speed"
                  title={speedTitle}
                  className="inline-flex shrink-0 items-center gap-1 rounded-full bg-accent-soft px-2 py-0.5 text-[12px] font-medium tabular-nums text-accent"
                >
                  <Icon name="bolt" size={11} />
                  {speedLabel}
                </span>
              )}
            </div>
          </div>
          <span
            title={tx("Isolated sandbox (scripts only, no app or network access)")}
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-line bg-card px-2 py-1 text-[11px] font-medium text-ink-3"
          >
            <Icon name="lock" size={11} className="text-positive" />
            {tx("Sandbox")}
          </span>
          <div className="flex shrink-0 items-center gap-1.5">
            <button type="button" onClick={reload} className={toolbarBtn} title={tx("Reload")}>
              <Icon name="refresh" size={12} />
              {tx("Reload")}
            </button>
            <button type="button" onClick={() => void copyHtml()} className={toolbarBtn} title={tx("Copy HTML")}>
              <Icon name={copyState === 'copied' ? 'check' : 'copy'} size={12} />
              {copyState === 'copied' ? tx("Copied") : tx("Copy HTML")}
            </button>
            <button type="button" onClick={saveHtml} className={toolbarBtn} title={tx("Save HTML…")}>
              <Icon name={saveState === 'saved' ? 'check' : 'download'} size={12} />
              {saveState === 'saved' ? tx("Saved") : tx("Save HTML…")}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label={tx("Close preview")}
              className="flex h-7 w-7 items-center justify-center rounded-lg border border-line bg-card text-ink-3 transition-colors hover:bg-ink-5 hover:text-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
            >
              <Icon name="x" size={14} />
            </button>
          </div>
        </div>

        {sessionState.mode === 'protocol' ? (
          <iframe
            key={reloadKey}
            ref={frameRef}
            title={displayTitle}
            sandbox={ARTIFACT_PREVIEW_SANDBOX}
            referrerPolicy="no-referrer"
            allow=""
            src={sessionState.url}
            className="min-h-0 w-full flex-1 border-0 bg-white"
          />
        ) : sessionState.mode === 'srcdoc' ? (
          <iframe
            key={reloadKey}
            ref={frameRef}
            title={displayTitle}
            sandbox={ARTIFACT_PREVIEW_SANDBOX}
            referrerPolicy="no-referrer"
            allow=""
            srcDoc={srcDocBinding.prop}
            className="min-h-0 w-full flex-1 border-0 bg-white"
          />
        ) : (
          <div className="flex min-h-0 w-full flex-1 items-center justify-center bg-card-2 text-[13px] text-ink-3">
            {tx("Sandboxed preview")}
          </div>
        )}

        <div className="flex items-center justify-between gap-3 border-t border-line bg-card-2 px-3.5 py-1.5 text-[12px] text-ink-3">
          <div className="flex min-w-0 items-center gap-2">
            <span className="truncate font-mono text-[11px] text-ink-4">{artifact.filename}</span>
            <span aria-hidden="true">·</span>
            <span className="truncate">{tx("Sandboxed preview")}</span>
          </div>
          <span
            role="status"
            aria-live="polite"
            className={copyState === 'failed' || saveState === 'failed' ? 'shrink-0 text-danger' : 'shrink-0 text-ink-2'}
          >
            {statusMessage}
          </span>
        </div>
      </div>
    </div>
  )

  return typeof document !== 'undefined' && document.body ? createPortal(modal, document.body) : modal
}
