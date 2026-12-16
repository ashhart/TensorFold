import { useEffect, useRef, useState } from 'react'
import clsx from 'clsx'
import type { EngineSnapshot } from '../../lib/types'
import { Icon } from '../../lib/icons'
import { useFlowText } from '../../lib/preferences/useFlowText'
import { Button } from '../ui'
import { buildQuickStartPlan, quickStartText, type CodingAgentId, type QuickStartFitLevel } from './quickStartModel'

export interface QuickStartCardProps {
  engine: EngineSnapshot | null | undefined
  offline?: boolean
  busy?: boolean
  modelReady?: boolean
  minimal?: boolean
  onDownload: (repo: string, revision: string | null) => Promise<void> | void
  onCancelDownload: (repo: string) => Promise<void> | void
  onStartModel: (repo: string) => Promise<void> | void
  onBrowseModels: () => void
  onCopyCommand?: (command: string) => Promise<boolean> | boolean
}

function fitBadgeStyle(level: QuickStartFitLevel): { pill: string; dot: string } {
  if (level === 'easy') return { pill: 'border-positive/30 bg-positive/10 text-ink', dot: 'bg-positive' }
  if (level === 'tight') return { pill: 'border-warn/35 bg-warn/10 text-ink', dot: 'bg-warn' }
  if (level === 'needs-ram') return { pill: 'border-danger/30 bg-danger/10 text-danger', dot: 'bg-danger' }
  return { pill: 'border-line-strong bg-surface text-ink-2', dot: 'bg-ink-3' }
}

function browserOffline(): boolean {
  return typeof navigator !== 'undefined' && navigator.onLine === false
}

async function copyToClipboard(text: string): Promise<boolean> {
  if (typeof navigator === 'undefined' || !navigator.clipboard?.writeText) return false
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}

export function QuickStartCard({
  engine,
  offline: offlineOverride,
  busy = false,
  modelReady = false,
  minimal = false,
  onDownload,
  onCancelDownload,
  onStartModel,
  onBrowseModels,
  onCopyCommand,
}: QuickStartCardProps) {
  const { t, locale } = useFlowText()
  const [detectedOffline, setDetectedOffline] = useState<boolean>(browserOffline)
  const [actionBusy, setActionBusy] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [pendingStartRepo, setPendingStartRepo] = useState<string | null>(null)
  const [restoreFocusAfterCancel, setRestoreFocusAfterCancel] = useState(false)
  const [copiedAgent, setCopiedAgent] = useState<CodingAgentId | null>(null)
  const [copyAnnouncement, setCopyAnnouncement] = useState('')
  const ctaRef = useRef<HTMLButtonElement>(null)
  const browseRef = useRef<HTMLButtonElement>(null)
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') return
    const handleOnline = () => setDetectedOffline(false)
    const handleOffline = () => setDetectedOffline(true)
    window.addEventListener('online', handleOnline)
    window.addEventListener('offline', handleOffline)
    return () => {
      window.removeEventListener('online', handleOnline)
      window.removeEventListener('offline', handleOffline)
    }
  }, [])

  useEffect(() => () => {
    if (copyTimer.current) clearTimeout(copyTimer.current)
  }, [])

  const offline = offlineOverride ?? detectedOffline
  const plan = buildQuickStartPlan({
    engine,
    offline,
    modelReady,
    minimal,
    locale,
    diagnosticLabel: t('common.diagnostic'),
  })
  const rec = plan.recommended
  const badge = fitBadgeStyle(rec.fitLevel)

  useEffect(() => {
    if (!pendingStartRepo || busy) return
    const finished = engine?.installed.some((item) => item.repo === pendingStartRepo)
    if (finished) {
      const target = pendingStartRepo
      setPendingStartRepo(null)
      void onStartModel(target)
    }
  }, [engine?.installed, pendingStartRepo, busy, onStartModel])

  // Wait until cancellation settles and an enabled replacement control has rendered before moving focus.
  useEffect(() => {
    if (!restoreFocusAfterCancel || actionBusy || busy || rec.actionState === 'downloading') return
    setRestoreFocusAfterCancel(false)
    if (rec.canAct && ctaRef.current) ctaRef.current.focus()
    else browseRef.current?.focus()
  }, [restoreFocusAfterCancel, actionBusy, busy, rec.actionState, rec.canAct])

  const formatDiagnosticError = (err: unknown, fallbackKey: 'errDownloadStart' | 'errDownloadCancel'): string => {
    const raw = err instanceof Error ? err.message : typeof err === 'string' ? err : ''
    const trimmed = raw.trim()
    if (!trimmed) return quickStartText(locale, fallbackKey)
    return `${t('common.diagnostic')}: ${trimmed}`
  }

  const handlePrimaryAction = async () => {
    if (busy || actionBusy || !rec.canAct) return
    setActionError(null)
    if (rec.actionState === 'ready-installed') {
      setActionBusy(true)
      try {
        await onStartModel(rec.repo)
      } catch (err: unknown) {
        setActionError(formatDiagnosticError(err, 'errDownloadStart'))
      } finally {
        setActionBusy(false)
      }
      return
    }
    setActionBusy(true)
    setPendingStartRepo(rec.repo)
    try {
      await onDownload(rec.repo, rec.revision)
    } catch (err: unknown) {
      setPendingStartRepo(null)
      setActionError(formatDiagnosticError(err, 'errDownloadStart'))
    } finally {
      setActionBusy(false)
    }
  }

  const handleCancel = async () => {
    if (actionBusy) return
    setActionBusy(true)
    setActionError(null)
    setPendingStartRepo(null)
    setRestoreFocusAfterCancel(true)
    try {
      await onCancelDownload(rec.repo)
    } catch (err: unknown) {
      setRestoreFocusAfterCancel(false)
      setActionError(formatDiagnosticError(err, 'errDownloadCancel'))
    } finally {
      setActionBusy(false)
    }
  }

  const handleCopyAgent = async (id: CodingAgentId, label: string, command: string) => {
    const ok = onCopyCommand ? await Promise.resolve(onCopyCommand(command)) : await copyToClipboard(command)
    if (copyTimer.current) clearTimeout(copyTimer.current)
    if (ok) {
      setCopiedAgent(id)
      setCopyAnnouncement(quickStartText(locale, 'copiedAnnouncement', { label, command }))
      copyTimer.current = setTimeout(() => setCopiedAgent(null), 2200)
    } else {
      setCopiedAgent(null)
      setCopyAnnouncement(quickStartText(locale, 'manualCopyAnnouncement', { label, command }))
    }
  }

  return (
    <section
      aria-labelledby="quickstart-heading"
      data-testid="onboarding-quickstart"
      className="mb-4 rounded-xl border border-line-strong bg-card p-5 shadow-card"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-md bg-accent/15 px-2 py-0.5 text-[11px] font-medium text-accent">
              <Icon name="spark" size={12} />
              {quickStartText(locale, 'kicker')}
            </span>
            <span
              data-testid="quickstart-fit-badge"
              aria-label={quickStartText(locale, 'fitAria', { badge: rec.fitBadge })}
              className={clsx('inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[12px] font-medium', badge.pill)}
            >
              <span aria-hidden="true" className={clsx('h-1.5 w-1.5 rounded-full', badge.dot)} />
              {rec.fitBadge}
            </span>
          </div>
          <h2 id="quickstart-heading" className="mt-2 text-[17px] font-semibold tracking-tight text-ink">
            {rec.title}
          </h2>
          <p className="mt-1 text-[13px] leading-relaxed text-ink-2">{rec.fitReason}</p>
        </div>
        <div className="shrink-0 rounded-lg border border-line bg-surface px-3 py-2 text-right">
          <div className="text-[11px] text-ink-3">{quickStartText(locale, 'estimatedMemory')}</div>
          <div data-testid="quickstart-memory-est" className="text-[14px] font-semibold text-ink">
            ~{rec.estimatedMemoryLabel}
          </div>
          <div className="mt-0.5 text-[11px] text-ink-3">{plan.hardware.summary}</div>
        </div>
      </div>

      {plan.tightRamNotice && (
        <div role="status" className="mt-3 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-[12px] text-ink">
          {plan.tightRamNotice}
        </div>
      )}
      {plan.unknownHardwareNotice && (
        <div role="status" className="mt-3 rounded-lg border border-line bg-surface px-3 py-2 text-[12px] text-ink-2">
          {plan.unknownHardwareNotice}
        </div>
      )}
      {plan.offlineNotice && (
        <div role="status" className="mt-3 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-[12px] text-ink">
          {plan.offlineNotice}
        </div>
      )}
      {(plan.pullFailureNotice || actionError) && (
        <div role="alert" className="mt-3 rounded-lg border border-danger/25 bg-danger/10 px-3 py-2 text-[12px] text-danger">
          {actionError ?? plan.pullFailureNotice}
        </div>
      )}

      {rec.actionState === 'downloading' && (
        <div className="mt-3 space-y-1.5">
          <div className="flex items-center justify-between text-[12px] text-ink-2">
            <span>{rec.ctaLabel}</span>
            {rec.pullPercent !== null && <span>{rec.pullPercent}%</span>}
          </div>
          <div
            role="progressbar"
            aria-label={quickStartText(locale, 'progressAria', { title: rec.title })}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={rec.pullPercent ?? undefined}
            className="h-2 w-full overflow-hidden rounded-full bg-surface"
          >
            <div
              className="h-full rounded-full bg-accent transition-[width] duration-200"
              style={{ width: `${rec.pullPercent ?? 15}%` }}
            />
          </div>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-2.5">
        <button
          ref={ctaRef}
          type="button"
          data-testid="quickstart-cta"
          disabled={busy || actionBusy || !rec.canAct}
          onClick={() => void handlePrimaryAction()}
          className="no-drag inline-flex h-9 select-none items-center justify-center gap-2 rounded-lg bg-accent px-4 text-[13px] font-medium text-accent-ink shadow-[0_1px_2px_rgb(0_0_0/0.12)] transition-[transform,background-color] duration-100 hover:bg-accent-strong focus-visible:outline-2 focus-visible:outline-accent active:scale-[0.985] disabled:pointer-events-none disabled:opacity-45"
        >
          <Icon name={rec.actionState === 'ready-installed' ? 'play' : rec.actionState === 'retry' ? 'refresh' : 'download'} size={15} />
          {rec.ctaLabel}
        </button>
        {rec.actionState === 'downloading' && (
          <Button
            size="sm"
            variant="default"
            data-testid="quickstart-cancel"
            disabled={actionBusy}
            onClick={() => void handleCancel()}
          >
            {quickStartText(locale, 'cancel')}
          </Button>
        )}
        <button
          ref={browseRef}
          type="button"
          data-testid="quickstart-browse"
          disabled={busy}
          onClick={onBrowseModels}
          className="no-drag inline-flex h-8 select-none items-center justify-center rounded-lg px-3 text-[13px] font-medium text-ink-2 transition-colors hover:bg-ink-5 hover:text-ink focus-visible:outline-2 focus-visible:outline-accent disabled:pointer-events-none disabled:opacity-40"
        >
          {quickStartText(locale, 'browseAll')}
        </button>
      </div>

      <div className="mt-4 border-t border-line pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[12px] font-medium text-ink">{quickStartText(locale, 'agentsHeading')}</div>
          <div className="text-[12px] text-ink-3">{quickStartText(locale, 'agentsSubheading')}</div>
        </div>
        <div className="mt-2.5 grid gap-2 sm:grid-cols-2" role="list" aria-label={quickStartText(locale, 'agentsListAria')}>
          {plan.agents.map((agent) => {
            const copied = copiedAgent === agent.id
            return (
              <div
                key={agent.id}
                role="listitem"
                data-testid={`quickstart-agent-${agent.id}`}
                className="flex items-center justify-between gap-2 rounded-lg border border-line bg-card-2 px-3 py-2"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span
                      aria-hidden="true"
                      className={clsx('h-1.5 w-1.5 shrink-0 rounded-full', agent.ready ? 'bg-positive' : 'bg-ink-4')}
                    />
                    <span className="truncate text-[12px] font-medium text-ink">{agent.label}</span>
                    <span className="text-[11px] text-ink-3">{agent.statusText}</span>
                  </div>
                  <code className="mt-0.5 block truncate font-mono text-[11px] text-ink-2">{agent.command}</code>
                </div>
                <button
                  type="button"
                  aria-label={quickStartText(locale, 'copyAria', { label: agent.label, command: agent.command })}
                  aria-pressed={copied}
                  onClick={() => void handleCopyAgent(agent.id, agent.label, agent.command)}
                  className="no-drag inline-flex h-7 shrink-0 items-center gap-1 rounded-md border border-line bg-card px-2 text-[11px] font-medium text-ink-2 transition-colors hover:border-line-strong hover:text-ink focus-visible:outline-2 focus-visible:outline-accent"
                >
                  <Icon name={copied ? 'check' : 'copy'} size={12} />
                  {quickStartText(locale, copied ? 'copied' : 'copy')}
                </button>
              </div>
            )
          })}
        </div>
        <span role="status" aria-live="polite" className="sr-only">
          {copyAnnouncement}
        </span>
      </div>
    </section>
  )
}
