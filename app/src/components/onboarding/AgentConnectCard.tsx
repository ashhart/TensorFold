import { useEffect, useId, useRef, useState } from 'react'
import clsx from 'clsx'
import { Icon } from '../../lib/icons'
import { useFlowText } from '../../lib/preferences/useFlowText'
import { Button } from '../ui'
import {
  AGENT_CONNECT_IDS,
  agentConnectText,
  buildAgentConnectModel,
  type AgentConnectId,
  type AgentConnectItem,
} from './agentConnectModel'

export interface AgentConnectCardProps {
  baseUrl?: string | null
  model?: string | null
  apiKeyEnv?: string | null
  serverReady?: boolean
  busy?: boolean
  initialAgentId?: AgentConnectId
  onCopyCommand?: (command: string, agentId: AgentConnectId) => Promise<boolean> | boolean
  onApplyAgent?: (item: AgentConnectItem) => Promise<void> | void
}

async function writeClipboard(value: string): Promise<boolean> {
  if (typeof navigator === 'undefined' || !navigator.clipboard?.writeText) return false
  try {
    await navigator.clipboard.writeText(value)
    return true
  } catch {
    return false
  }
}

export function AgentConnectCard({
  baseUrl,
  model,
  apiKeyEnv,
  serverReady = false,
  busy = false,
  initialAgentId = 'claude-code',
  onCopyCommand,
  onApplyAgent,
}: AgentConnectCardProps) {
  const { t, locale } = useFlowText()
  const headingId = useId()
  const previewPanelId = useId()
  const [selectedId, setSelectedId] = useState<AgentConnectId>(initialAgentId)
  const [previewOpen, setPreviewOpen] = useState(true)
  const [copiedCommandId, setCopiedCommandId] = useState<AgentConnectId | null>(null)
  const [copiedPreviewId, setCopiedPreviewId] = useState<AgentConnectId | null>(null)
  const [appliedReceipts, setAppliedReceipts] = useState<Partial<Record<AgentConnectId, string>>>({})
  const [applyingId, setApplyingId] = useState<AgentConnectId | null>(null)
  const [applyErrorState, setApplyErrorState] = useState<{ text: string; signature: string } | null>(null)
  const [announcementState, setAnnouncementState] = useState<{ text: string; signature: string } | null>(null)
  const buttonRefs = useRef<Partial<Record<AgentConnectId, HTMLButtonElement | null>>>({})
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  const previewBase = buildAgentConnectModel({
    baseUrl,
    model,
    apiKeyEnv,
    serverReady,
    locale,
    selectedAgentId: selectedId,
  })
  const currentSignature = previewBase.configSignature
  const latestSignatureRef = useRef<string>(currentSignature)
  latestSignatureRef.current = currentSignature

  // Derive active applied receipts strictly for the currently configured baseUrl, model, and apiKeyEnv.
  const activeAppliedIds = AGENT_CONNECT_IDS.filter((id) => appliedReceipts[id] === currentSignature)
  const view = buildAgentConnectModel({
    baseUrl,
    model,
    apiKeyEnv,
    serverReady,
    locale,
    selectedAgentId: selectedId,
    appliedIds: activeAppliedIds,
  })
  const selectedAgent = view.agents.find((item) => item.id === view.selectedId) ?? view.agents[0]
  const applyError = applyErrorState?.signature === currentSignature ? applyErrorState.text : null
  const announcement = announcementState?.signature === currentSignature ? announcementState.text : ''

  useEffect(() => () => {
    if (copyTimer.current) clearTimeout(copyTimer.current)
  }, [])

  const scheduleCopyReset = () => {
    if (copyTimer.current) clearTimeout(copyTimer.current)
    copyTimer.current = setTimeout(() => {
      setCopiedCommandId(null)
      setCopiedPreviewId(null)
    }, 2000)
  }

  const handleCopyPrimary = async (item: AgentConnectItem) => {
    const payload = item.primaryCopyText
    const ok = onCopyCommand ? await onCopyCommand(payload, item.id) : await writeClipboard(payload)
    if (ok) {
      setCopiedCommandId(item.id)
      const annKey = item.cliSupported ? 'copiedAnnouncement' : 'copiedPreviewAnnouncement'
      setAnnouncementState({ text: agentConnectText(locale, annKey, { label: item.label }), signature: currentSignature })
      scheduleCopyReset()
    } else {
      setAnnouncementState({ text: agentConnectText(locale, 'copyFailedAnnouncement', { label: item.label }), signature: currentSignature })
    }
  }

  const handleCopyPreview = async (item: AgentConnectItem) => {
    const ok = onCopyCommand ? await onCopyCommand(item.previewSnippet, item.id) : await writeClipboard(item.previewSnippet)
    if (ok) {
      setCopiedPreviewId(item.id)
      setAnnouncementState({ text: agentConnectText(locale, 'copiedPreviewAnnouncement', { label: item.label }), signature: currentSignature })
      scheduleCopyReset()
    } else {
      setAnnouncementState({ text: agentConnectText(locale, 'copyFailedAnnouncement', { label: item.label }), signature: currentSignature })
    }
  }

  const handleApply = async (item: AgentConnectItem) => {
    if (busy || applyingId !== null) return
    setApplyErrorState(null)
    if (!onApplyAgent) {
      setSelectedId(item.id)
      setPreviewOpen(true)
      return
    }
    const submittedSignature = currentSignature
    setApplyingId(item.id)
    try {
      await onApplyAgent(item)
      // Record receipt against submittedSignature only; ignore announcements if inputs changed mid-flight.
      setAppliedReceipts((prev) => ({ ...prev, [item.id]: submittedSignature }))
      if (latestSignatureRef.current === submittedSignature) {
        setAnnouncementState({ text: agentConnectText(locale, 'appliedAnnouncement', { label: item.label }), signature: submittedSignature })
      }
    } catch (err) {
      if (latestSignatureRef.current === submittedSignature) {
        const detail = err instanceof Error ? err.message.trim() : typeof err === 'string' ? err.trim() : ''
        const diag = t('common.diagnostic')
        const message = detail
          ? `${diag}: ${detail}`
          : agentConnectText(locale, 'applyFailedFallback', { label: item.label })
        setApplyErrorState({ text: message, signature: submittedSignature })
      }
    } finally {
      setApplyingId((active) => (active === item.id ? null : active))
    }
  }

  const handleKeyNav = (index: number, key: string) => {
    let nextIndex: number | null = null
    if (key === 'ArrowDown' || key === 'ArrowRight') nextIndex = (index + 1) % AGENT_CONNECT_IDS.length
    else if (key === 'ArrowUp' || key === 'ArrowLeft') {
      nextIndex = (index - 1 + AGENT_CONNECT_IDS.length) % AGENT_CONNECT_IDS.length
    } else if (key === 'Home') nextIndex = 0
    else if (key === 'End') nextIndex = AGENT_CONNECT_IDS.length - 1
    if (nextIndex === null) return
    const nextId = AGENT_CONNECT_IDS[nextIndex]
    setSelectedId(nextId)
    setPreviewOpen(true)
    buttonRefs.current[nextId]?.focus()
  }

  return (
    <section
      aria-labelledby={headingId}
      data-testid="agent-connect-card"
      className="rounded-xl border border-line bg-card p-4 shadow-xs"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <Icon name="plug" size={14} className="text-accent" />
            <h3 id={headingId} className="text-[13px] font-semibold text-ink">
              {agentConnectText(locale, 'heading')}
            </h3>
          </div>
          <p className="mt-0.5 text-[11.5px] text-ink-3">{agentConnectText(locale, 'subheading')}</p>
        </div>
        <span
          className={clsx(
            'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium',
            view.serverReady ? 'border-positive/30 bg-positive/10 text-ink' : 'border-line bg-surface text-ink-2',
          )}
        >
          <span aria-hidden="true" className={clsx('h-1.5 w-1.5 rounded-full', view.serverReady ? 'bg-positive' : 'bg-ink-4')} />
          {agentConnectText(locale, view.serverReady ? 'serverReady' : 'serverPending')}
        </span>
      </div>

      {view.notices.length > 0 && (
        <div className="mt-3 space-y-1">
          {view.notices.map((notice) => (
            <p key={notice} role="status" className="rounded-md border border-warn/30 bg-warn/10 px-2.5 py-1.5 text-[11px] text-ink">
              {notice}
            </p>
          ))}
        </div>
      )}

      <div
        role="list"
        aria-label={agentConnectText(locale, 'listAria')}
        className="mt-3 space-y-1.5"
      >
        {view.agents.map((agent, index) => {
          const isSelected = agent.id === selectedAgent.id
          const copied = copiedCommandId === agent.id
          const copyLabelKey = copied ? 'copiedCommand' : agent.cliSupported ? 'copyCommand' : 'copyConfig'
          const copyAria = agent.cliCommand
            ? agentConnectText(locale, 'copyAria', { label: agent.label, command: agent.cliCommand })
            : agentConnectText(locale, 'copyConfigAria', { label: agent.label })
          return (
            <div
              key={agent.id}
              role="listitem"
              data-testid={`agent-connect-row-${agent.id}`}
              className={clsx(
                'flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 transition-colors',
                isSelected ? 'border-accent/50 bg-card-2' : 'border-line bg-surface/50',
              )}
            >
              <button
                ref={(node) => {
                  buttonRefs.current[agent.id] = node
                }}
                type="button"
                data-testid={`agent-select-${agent.id}`}
                aria-expanded={isSelected && previewOpen}
                aria-controls={previewPanelId}
                aria-label={agentConnectText(locale, 'previewToggleAria', { label: agent.label })}
                onClick={() => {
                  if (isSelected) setPreviewOpen((open) => !open)
                  else {
                    setSelectedId(agent.id)
                    setPreviewOpen(true)
                  }
                }}
                onKeyDown={(event) => {
                  if (['ArrowDown', 'ArrowUp', 'ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
                    event.preventDefault()
                    handleKeyNav(index, event.key)
                  }
                }}
                className="no-drag min-w-0 flex-1 text-left focus-visible:outline-2 focus-visible:outline-accent"
              >
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[12px] font-medium text-ink">{agent.label}</span>
                  <span className="rounded border border-line bg-card px-1.5 py-0.5 text-[10px] text-ink-3">
                    {agent.protocol}
                  </span>
                  <span className="text-[10.5px] text-ink-3">{agent.modeBadge}</span>
                  {agent.applied && (
                    <span className="inline-flex items-center gap-0.5 text-[10.5px] font-medium text-positive">
                      <Icon name="check" size={11} />
                      {agentConnectText(locale, 'appliedAction')}
                    </span>
                  )}
                </div>
                <code className="mt-0.5 block truncate font-mono text-[11px] text-ink-2">
                  {agent.cliCommand ?? agent.configTarget}
                </code>
              </button>

              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  data-testid={`agent-copy-${agent.id}`}
                  aria-label={copyAria}
                  aria-pressed={copied}
                  onClick={() => void handleCopyPrimary(agent)}
                  className="no-drag inline-flex h-7 items-center gap-1 rounded-md border border-line bg-card px-2 text-[11px] font-medium text-ink-2 transition-colors hover:border-line-strong hover:text-ink focus-visible:outline-2 focus-visible:outline-accent"
                >
                  <Icon name={copied ? 'check' : 'copy'} size={12} />
                  {agentConnectText(locale, copyLabelKey)}
                </button>
              </div>
            </div>
          )
        })}
      </div>

      {previewOpen && selectedAgent && (
        <div
          id={previewPanelId}
          role="region"
          data-testid="agent-connect-preview"
          aria-label={agentConnectText(locale, 'previewRegionAria', { label: selectedAgent.label })}
          className="mt-3 rounded-lg border border-line bg-surface p-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-[12px] font-medium text-ink">
                {agentConnectText(locale, 'previewHeading', { label: selectedAgent.label })}
              </div>
              <div className="text-[11px] text-ink-3">
                {agentConnectText(locale, 'configTargetLabel')}: <code className="font-mono">{selectedAgent.configTarget}</code>
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="agent-copy-preview"
                aria-label={agentConnectText(locale, 'copyPreviewAria', { label: selectedAgent.label })}
                aria-pressed={copiedPreviewId === selectedAgent.id}
                onClick={() => void handleCopyPreview(selectedAgent)}
                className="no-drag inline-flex h-7 items-center gap-1 rounded-md border border-line bg-card px-2 text-[11px] font-medium text-ink-2 hover:border-line-strong hover:text-ink focus-visible:outline-2 focus-visible:outline-accent"
              >
                <Icon name={copiedPreviewId === selectedAgent.id ? 'check' : 'copy'} size={12} />
                {agentConnectText(locale, copiedPreviewId === selectedAgent.id ? 'copiedPreview' : 'copyPreview')}
              </button>
              {onApplyAgent && (
                <Button
                  size="sm"
                  data-testid="agent-apply-button"
                  disabled={busy || applyingId !== null}
                  aria-label={agentConnectText(locale, 'applyAria', { label: selectedAgent.label })}
                  onClick={() => void handleApply(selectedAgent)}
                >
                  {applyingId === selectedAgent.id
                    ? agentConnectText(locale, 'applyingAction')
                    : selectedAgent.applied
                      ? agentConnectText(locale, 'appliedAction')
                      : agentConnectText(locale, 'applyAction')}
                </Button>
              )}
            </div>
          </div>

          <p className="mt-1.5 text-[11px] text-ink-2">{selectedAgent.description}</p>
          {!selectedAgent.cliSupported && (
            <p className="mt-1 text-[11px] text-ink-3">{agentConnectText(locale, 'manualCliNote')}</p>
          )}
          <pre className="mt-2 overflow-x-auto rounded-md border border-line bg-card p-2.5 font-mono text-[11px] text-ink">
            <code>{selectedAgent.previewSnippet}</code>
          </pre>

          <div className="mt-2 flex items-center gap-1.5 text-[11px] text-ink-3">
            <Icon name="shield" size={12} className="shrink-0 text-ink-3" />
            <span>{view.securityNote}</span>
          </div>

          {applyError && (
            <p role="alert" className="mt-2 flex items-center gap-1.5 rounded-md border border-danger/30 bg-danger/10 px-2.5 py-1.5 text-[11px] text-danger">
              <Icon name="alert" size={12} className="shrink-0" />
              <span>{applyError}</span>
            </p>
          )}
        </div>
      )}

      <span role="status" aria-live="polite" className="sr-only">
        {announcement}
      </span>
    </section>
  )
}
