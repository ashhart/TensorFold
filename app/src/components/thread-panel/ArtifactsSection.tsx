import { OriginalDiagnostic } from '../OriginalDiagnostic'
import { useAuthoredText } from '../../lib/preferences/useAuthoredText'
import clsx from 'clsx'
import { useEffect, useRef, useState } from 'react'
import {
  detectPreviewableArtifact,
  isPreviewableArtifactRecord,
  telemetryFromTimeline,
  type PreviewableArtifact,
} from '../../lib/artifact-preview'
import { api } from '../../lib/ipc'
import { Icon } from '../../lib/icons'
import type { Artifact, ArtifactPreview, Thread } from '../../lib/types'
import { ArtifactPreviewModal } from '../reading/ArtifactPreviewModal'
import { PanelSection } from './primitives'

// First-class artifacts with provenance, inline preview, sandboxed live HTML/SVG preview, and redaction.
export function ArtifactsSection({ thread }: { thread: Thread }) {
  const tx = useAuthoredText()
  const [artifacts, setArtifacts] = useState<Artifact[]>([])
  const [openPreview, setOpenPreview] = useState<{ id: string; preview: ArtifactPreview } | null>(null)
  const [livePreview, setLivePreview] = useState<{ artifact: PreviewableArtifact; turn?: number | null } | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Only the latest preview request may publish; close, redaction, thread change and unmount invalidate it.
  const previewRequest = useRef(0)

  const reload = () => { api.listArtifacts(thread.id).then(setArtifacts).catch(() => setArtifacts([])) }
  useEffect(reload, [thread.id, thread.updatedAt])
  useEffect(() => {
    setLivePreview(null)
    return () => { previewRequest.current++ }
  }, [thread.id])

  if (artifacts.length === 0) return null

  const togglePreview = async (artifact: Artifact) => {
    const request = ++previewRequest.current
    if (openPreview?.id === artifact.id) { setOpenPreview(null); return }
    setOpenPreview(null)
    try {
      const preview = await api.previewArtifact(artifact.id)
      if (request === previewRequest.current) setOpenPreview({ id: artifact.id, preview })
    } catch (e) { if (request === previewRequest.current) setError(e instanceof Error ? e.message : tx("Preview failed.")) }
  }

  const openLivePreview = async (artifact: Artifact) => {
    const request = ++previewRequest.current
    setError(null)
    setLivePreview(null)
    try {
      let content = artifact.inlineText && !artifact.inlineTruncated ? artifact.inlineText : null
      if (content == null) {
        if (typeof api.exportArtifact === 'function') {
          const exported = await api.exportArtifact(artifact.id)
          content = exported?.content ?? null
        } else {
          const preview = await api.previewArtifact(artifact.id)
          content = preview?.excerpt ?? null
        }
      }
      if (request !== previewRequest.current) return
      const detected = detectPreviewableArtifact({
        code: content ?? '',
        title: artifact.title,
        filename: artifact.path ?? artifact.title,
        mimeType: artifact.mimeType,
      })
      if (!detected) {
        setError(tx("Preview failed."))
        return
      }
      setLivePreview({ artifact: detected, turn: artifact.provenance.turn })
    } catch (e) {
      if (request === previewRequest.current) setError(e instanceof Error ? e.message : tx("Preview failed."))
    }
  }

  const redact = async (artifact: Artifact) => {
    setError(null)
    try {
      await api.redactArtifact(artifact.id)
      previewRequest.current++
      setOpenPreview(null)
      setLivePreview(null)
      reload()
    } catch (e) { setError(e instanceof Error ? e.message : tx("Redaction failed.")) }
  }

  return (
    <>
      <div className="mx-4 border-t border-line" />
      <PanelSection title={tx("Artifacts")} right={<span className="rounded bg-ink-5 px-1.5 text-[12px] tabular-nums text-ink-3">{artifacts.length}</span>}>
        <div className="space-y-0.5">
          {artifacts.map((artifact) => (
            <div key={artifact.id}>
              <div className="group flex h-7 items-center gap-2 rounded-lg px-1.5 text-[13px] transition-colors hover:bg-ink-5">
                <Icon name="file" size={13} className="shrink-0 text-ink-3" />
                <button onClick={() => void togglePreview(artifact)} className="min-w-0 flex-1 truncate text-left text-ink/85 hover:text-ink" title={`${artifact.kind}${artifact.provenance.turn != null ? ` · turn ${artifact.provenance.turn}` : ''}${artifact.provenance.sourceRef ? ` · from ${artifact.provenance.sourceRef}` : ''}`}>
                  {artifact.title}
                </button>
                {isPreviewableArtifactRecord(artifact) && (
                  <button
                    type="button"
                    onClick={() => void openLivePreview(artifact)}
                    title={tx("Preview HTML/SVG artifact")}
                    className="inline-flex shrink-0 items-center gap-1 rounded-md bg-accent-soft px-1.5 py-0.5 text-[11px] font-medium text-accent transition-colors hover:bg-accent hover:text-accent-ink"
                  >
                    <Icon name="play" size={10} />
                    {tx("Preview")}
                  </button>
                )}
                <span className={clsx('shrink-0 text-[11px]', artifact.redaction === 'redacted' ? 'text-positive' : artifact.redaction === 'not_required' ? 'text-ink-4' : 'text-warn')}>
                  {artifact.redaction === 'redacted' ? tx("redacted") : artifact.redaction === 'not_required' ? tx("binary") : tx("unredacted")}
                </span>
                {artifact.redaction === 'unredacted' && (
                  <button onClick={() => void redact(artifact)} title={tx("Make a masked safe copy inside the record (the original file is untouched).")} className="shrink-0 rounded-md px-1.5 py-0.5 text-[12px] font-medium text-ink-3 opacity-0 transition-all hover:bg-ink-5 hover:text-ink group-hover:opacity-100">
                    {tx("Redact")}</button>
                )}
              </div>
              {openPreview?.id === artifact.id && (
                <div className="mb-1 ml-6 rounded-md border border-line bg-card-2 p-2">
                  <div className="mb-1 text-[11px] text-ink-4">{openPreview.preview.meta}</div>
                  {openPreview.preview.excerpt != null
                    ? <pre className="scroll-thin max-h-32 overflow-y-auto whitespace-pre-wrap break-words font-mono text-[12px] leading-snug text-ink-2">{openPreview.preview.excerpt}{openPreview.preview.truncated ? '\n…' : ''}</pre>
                    : <div className="text-[12px] text-ink-4">{tx("No inline preview for this kind.")}</div>}
                </div>
              )}
            </div>
          ))}
        </div>
        {error && <p className="mt-1 px-1.5 text-[12px] text-danger">{<OriginalDiagnostic>{error}</OriginalDiagnostic>}</p>}
      </PanelSection>
      {livePreview && (
        <ArtifactPreviewModal
          artifact={livePreview.artifact}
          telemetry={telemetryFromTimeline(thread.timeline, livePreview.turn)}
          onClose={() => setLivePreview(null)}
        />
      )}
    </>
  )
}
