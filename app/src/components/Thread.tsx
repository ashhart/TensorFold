import { CollectionPicker } from './documents/CollectionPicker'
import { ConversationOutline } from './search/ConversationOutline'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import { ModelHelperDialog } from './models/ModelHelperDialog'
import { RunOutcomeReviewDialog } from './run-recovery/RunOutcomeReviewDialog'
import { RunRecoveryCard } from './run-recovery/RunRecoveryCard'
import { useTranscriptWindow } from './search/useTranscriptWindow'
import { useConversationScroll } from './search/useConversationScroll'
import { scrollTranscriptTarget } from './search/scroll-transcript-target'
import { ReadableExportDialog } from './reading/ReadableExportDialog'
import { requestConversationSearch } from './search/search-events'
import { useConversationSearchTarget } from './search/useConversationSearchTarget'
import { EarlierMessageRevisions } from './SentUserMessage'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { threadPendingApproval } from '../lib/thread-approval'
import { useStore } from '../lib/store'
import { api } from '../lib/ipc'
import clsx from 'clsx'
import { Composer } from './Composer'
import { CueBubble, ErrorBlock, ToolCard, VisualizationCard } from './timeline'
import { ThreadPanel } from './ThreadPanel'
import { TaskContextBar } from './thread-panel/TaskContextBar'
import { ConversationTools } from './thread-panel/ConversationTools'
import { RunPlanCard } from './thread-panel/RunPlanCard'
import { ApprovalCard } from './ApprovalCard'
import { Icon } from '../lib/icons'
import { buildTurnRows, type TurnSummary } from '../lib/turn-blocks'
import type { GitStatus, TimelineItem } from '../lib/types'
import { isPinned, parseAnnotations, pinMessage, serializeAnnotations, unpinMessage } from '../lib/thread-annotations'
import { effectiveThreadCwd, effectiveThreadWorkspace } from '../lib/thread-workspace'
import { changeTotals, threadChangeTurns } from '../lib/thread-changes'
import { TurnWorkRow } from './turn/TurnWorkRow'
import { EditedFilesCard } from './turn/EditedFilesCard'
import { TranscriptMessage } from './turn/TranscriptMessage'
import { TurnOutcome } from './turn/TurnOutcome'
import { QuestionCard } from './user-question/QuestionCard'
import { BotChatContext } from './bots/BotChatContext'
import { BotComposerSettings } from './bots/BotComposerSettings'
import { activeRoomWorkerEffort } from '../lib/room-worker-effort'
import { BrandMark } from './BrandMark'
import { isBuiltInProvider, isExternalProvider } from '../../shared/provider-trust'
import { useEngineStatus } from '../lib/engine'
import { builtinChatLoadingPhase } from '../lib/chat-loading-phase'

const BUSY_STATES = ['thinking', 'streaming', 'tool', 'awaiting']

export function ThreadView({ threadId, simpleLayout = false }: { threadId: string; simpleLayout?: boolean }) {
  const tx = useAuthoredText()
  const thread = useStore((s) => s.threads.find((t) => t.id === threadId))
  const roomWorkerEffort = useStore((s) => activeRoomWorkerEffort(s.tickets, threadId))
  const st = useStore((s) => s.status[threadId])
  const approvals = useStore((s) => s.approvals[threadId])
  const durableJobs = useStore((s) => s.jobs)
  const approve = useStore((s) => s.approve)
  const collapseToolRunsDefault = useStore((s) => s.collapseToolRunsDefault)
  const dockRequest = useStore((s) => s.threadDockRequest)
  const project = useStore((s) => thread?.projectId ? s.projects.find((candidate) => candidate.id === thread.projectId) ?? null : null)
  const selectedProvider = useStore((s) => s.settings?.providers.find((provider) => provider.id === (thread?.providerId ?? s.settings?.activeProviderId)) ?? null)
  const localEngineRoute = isBuiltInProvider(selectedProvider) && !isExternalProvider(selectedProvider) && !thread?.orchestratorHostId
  const engineStatus = useEngineStatus(localEngineRoute)
  const loadingPhaseSource = builtinChatLoadingPhase({ status: st, provider: selectedProvider, model: thread?.model, engine: engineStatus, remoteExecution: !!thread?.orchestratorHostId })
  const loadingPhase = loadingPhaseSource ? tx('Loading model') : undefined
  const [helpersOpen, setHelpersOpen] = useState(false)
  const [reviewOpen, setReviewOpen] = useState(false)
  const [exportOpen, setExportOpen] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const followRef = useRef(true)
  const [revealedTurns, setRevealedTurns] = useState<Record<string, number>>({})
  const showRecordedActivity = (key: string) => {
    followRef.current = false
    setRevealedTurns((previous) => ({ ...previous, [key]: (previous[key] ?? 0) + 1 }))
    requestAnimationFrame(() => {
      const container = scrollRef.current
      const target = document.getElementById(`turn-work-${key}`)
      if (container?.dataset.conversationId === threadId && target && container.contains(target)) {
        scrollTranscriptTarget(container, target, window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth')
      }
    })
  }

  const workspace = thread ? effectiveThreadWorkspace(thread, project) : null
  const workspaceCwd = thread ? effectiveThreadCwd(thread, project) : ''
  const isTask = thread?.kind === 'task' && !!workspaceCwd
  const [git, setGit] = useState<GitStatus | null>(null)
  const [gitTick, setGitTick] = useState(0)
  const changes = useMemo(() => thread && isTask
    ? changeTotals(threadChangeTurns(thread, git, workspaceCwd))
    : { files: 0, additions: 0, deletions: 0 }, [thread?.timeline, isTask, git, workspaceCwd])
  const refreshGit = () => setGitTick((n) => n + 1)
  // ⌘J and dock requests (command palette, run links) open the work pane's tabs.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'j') { e.preventDefault(); useStore.getState().openWorkPane('terminal') }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  useEffect(() => {
    if (!dockRequest || dockRequest.threadId !== threadId || !isTask) return
    useStore.getState().openWorkPane(dockRequest.dock)
  }, [dockRequest?.nonce, dockRequest?.threadId, dockRequest?.dock, isTask, threadId])

  const timeline = thread?.timeline ?? []
  const busy = !!st && BUSY_STATES.includes(st)
  const lastAssistantId = useMemo(() => [...timeline].reverse().find((i) => i.kind === 'assistant')?.id, [timeline])
  // Pinned-message annotations (VST-040): parsed from the thread blob, toggled per message.
  const patchThread = useStore((s) => s.patchThread)
  const annotations = useMemo(() => parseAnnotations(thread?.annotations), [thread?.annotations])
  // One turn, one block: the user message, one "Worked for" row, then the answer and its edits.
  const turnRows = useMemo(() => buildTurnRows(timeline, { running: busy }), [timeline, busy])
  const searchTarget = useConversationSearchTarget({ threadId, timeline, rows: turnRows, scrollRef, followRef,
    revealWork: key => setRevealedTurns(previous => ({ ...previous, [key]: (previous[key] ?? 0) + 1 })) })
  const transcriptWindow = useTranscriptWindow(threadId, turnRows, searchTarget.itemId, scrollRef)
  const transcriptContentRef = useRef<HTMLDivElement>(null)
  const [transcriptOverflows, setTranscriptOverflows] = useState(false)
  const hasThread = Boolean(thread)
  useLayoutEffect(() => {
    const scroller = scrollRef.current
    const content = transcriptContentRef.current
    if (!scroller || !content) return

    let measuredOverflow: boolean | undefined
    const measure = () => {
      const next = scroller.clientHeight > 0 && scroller.scrollHeight > scroller.clientHeight
      if (next === measuredOverflow) return
      measuredOverflow = next
      setTranscriptOverflows(next)
    }
    const observer = new ResizeObserver(measure)
    observer.observe(scroller)
    observer.observe(content)
    measure()
    return () => observer.disconnect()
  }, [hasThread, threadId])
  const userTurns = useMemo(() => timeline.filter((item) => item.kind === 'user').length, [timeline])
  // Turns that have a checkpoint can be undone from their edits card.
  const [checkpointTurns, setCheckpointTurns] = useState<Set<number>>(() => new Set())
  useEffect(() => {
    if (!isTask) { setCheckpointTurns(new Set()); return }
    let alive = true
    api.checkpointTurns({ threadId })
      .then((list) => { if (alive) setCheckpointTurns(new Set((Array.isArray(list) ? list : []).map((cp) => cp.turn))) })
      .catch(() => { if (alive) setCheckpointTurns(new Set()) })
    return () => { alive = false }
  }, [threadId, isTask, busy, userTurns])
  const pendingApproval = useMemo(() => {
    return threadPendingApproval(threadId, timeline, approvals ?? [], durableJobs)
  }, [threadId, approvals, timeline, durableJobs])

  const signature = timeline.map((i) => i.id + (i.text?.length ?? 0) + (i.output?.length ?? 0) + (i.state ?? '')).join('|')
  const conversationScroll = useConversationScroll({ threadId, revision: `${signature}|${pendingApproval?.callId ?? ''}`, scrollRef, followRef })

  // Pull working-tree git state for the panel + the files-changed card.
  useEffect(() => {
    if (!isTask || !thread) { setGit(null); return }
    let alive = true
    api.gitStatus(workspaceCwd, workspace).then((g) => { if (alive) setGit(g) }).catch(() => { if (alive) setGit(null) })
    return () => { alive = false }
  }, [isTask, workspaceCwd, workspace, thread?.updatedAt, gitTick])

  // Refresh git the moment a run finishes so the running pill / files-changed
  // tally reflects the final edits rather than a stale mid-run snapshot (#14).
  const prevBusyRef = useRef(false)
  useEffect(() => {
    if (prevBusyRef.current && !busy && isTask) refreshGit()
    prevBusyRef.current = busy
  }, [busy, isTask])

  if (!thread) {
    // A thread id with no loaded thread used to render a blank window: every
    // [Open] path navigates by id alone, and a ticket keeps its threadId after
    // its thread is archived or deleted (#3387). Say so instead of nothing.
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center">
        <h1 className="text-[16px] font-medium text-ink">{tx("Conversation unavailable")}</h1>
        <p className="max-w-[420px] text-[13px] leading-relaxed text-ink-2">{tx("This conversation was archived or deleted, or it has not loaded yet.")}</p>
        <button
          type="button"
          className="rounded-lg bg-accent px-3 py-1.5 text-[13px] font-medium text-accent-ink transition-colors hover:bg-accent-strong focus-visible:outline-2 focus-visible:outline-accent"
          onClick={() => useStore.getState().setView({ name: 'home' })}
        >
          {tx("Back to Home")}
        </button>
      </div>
    )
  }
  const renderTimelineItem = (item: TimelineItem, turn: TurnSummary) => {
    if (item.kind === 'user' || item.kind === 'assistant') return <TranscriptMessage threadId={thread.id}
      orchestratorHostId={thread.orchestratorHostId} item={item} busy={busy}
      active={st === 'streaming' && item.id === lastAssistantId} showStats={item.id === turn.answerId && !turn.running} />
    if (item.kind === 'cue') return <CueBubble text={item.text || ''} state={item.state} />
    if (item.kind === 'tool' && item.tool === 'ask_user' && item.question) return <QuestionCard item={item} />
    if (item.kind === 'tool') return <ToolCard item={item} />
    if (item.kind === 'visualization') return <VisualizationCard item={item} />
    if (item.kind === 'error') return <ErrorBlock text={item.text || ''} />
    if (item.kind === 'notice') return (
      <div className="flex items-center justify-center py-1 fade-in">
        <span className="flex items-center gap-1.5 rounded-full border border-line bg-card-2/60 px-2.5 py-1 text-[13px] text-ink-3"><Icon name="layers" size={12} className="text-ink-3" />{item.text}</span>
      </div>
    )
    return null
  }

  // Pin affordance (VST-040): user/assistant messages get a hover pin toggle so key turns
  // surface in the right panel's Pinned section. Persisted in thread.annotations.
  const renderPinnable = (item: TimelineItem, turn: TurnSummary) => {
    const rendered = renderTimelineItem(item, turn)
    if (!rendered || (item.kind !== 'user' && item.kind !== 'assistant')) return rendered
    const pinned = isPinned(annotations, item.id)
    const toggle = () => {
      const next = pinned ? unpinMessage(annotations, item.id) : pinMessage(annotations, item.id, null, Date.now(), () => `pin-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`)
      void patchThread(thread.id, { annotations: serializeAnnotations(next) })
    }
    return (
      <div className="group/pin relative">
        {rendered}
        <button
          onClick={toggle}
          aria-label={pinned ? tx("Unpin this message") : tx("Pin this message")}
          title={pinned ? tx("Unpin this message") : tx("Pin this message")}
          className={clsx('absolute -left-6 top-1 flex h-5 w-5 items-center justify-center rounded-md transition-opacity focus-visible:opacity-100 focus-visible:outline-2 focus-visible:outline-accent', pinned ? 'text-accent opacity-100' : 'text-ink-4 opacity-0 hover:text-ink group-hover/pin:opacity-100')}
        >
          <Icon name={pinned ? 'starFilled' : 'star'} size={13} />
        </button>
      </div>
    )
  }

  return (
    <div className="relative flex h-full">
      <div className="flex h-full min-w-0 flex-1 flex-col">
        {isTask && <TaskContextBar cwd={workspaceCwd} projectName={project?.name}
          remote={workspace?.kind === 'ssh' || !!thread.orchestratorHostId || api.platform === 'web-remote'}
          branch={git?.branch ?? null} gitAvailable={!!git} changes={changes}
          onWorkspace={() => useStore.getState().openWorkPane('details')}
          onReview={() => useStore.getState().openWorkPane('changes')}
          onTerminal={() => useStore.getState().openWorkPane('terminal')} />}
        <div className="flex shrink-0 flex-wrap items-center justify-end gap-2 border-b border-line/50 px-4 py-1.5">
          <CollectionPicker key={`collections-${threadId}`} threadId={threadId} sourceIds={thread.documentSourceIds} disabled={busy || thread.status === 'running' || !!thread.bot || !!thread.phoneLocalOnly || !!thread.googleLocalOnly || !!thread.orchestratorHostId || workspace?.kind === 'ssh' || api.platform === 'web-remote' || !!selectedProvider && isExternalProvider(selectedProvider)} onChange={ids => patchThread(threadId, { documentSourceIds: ids })} />
          <ConversationOutline key={threadId} threadId={threadId} timeline={timeline} annotations={annotations} activeAssistantId={st === 'streaming' ? lastAssistantId : undefined} />
          <button type="button" className="rounded-lg px-2 py-1 text-[12px] text-ink-2 hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent" onClick={() => requestConversationSearch({ scope: 'thread', threadId })}>{tx("Find in chat")}</button>
          <ConversationTools helpersDisabled={!!busy || !!thread.bot || !!thread.phoneLocalOnly || !!thread.googleLocalOnly || !!thread.orchestratorHostId || api.platform === 'web-remote'}
            exportDisabled={!!thread.orchestratorHostId || api.platform === 'web-remote'}
            onHelpers={() => setHelpersOpen(true)} onExport={() => setExportOpen(true)} />
        </div>
        {helpersOpen && <ModelHelperDialog key={threadId} thread={thread} onClose={() => setHelpersOpen(false)} />}
        {reviewOpen && <RunOutcomeReviewDialog key={threadId} thread={thread} onClose={() => setReviewOpen(false)} />}
        {exportOpen && <ReadableExportDialog key={threadId} threadId={threadId} messages={timeline.filter(item => item.kind === 'user' || item.kind === 'assistant').map((item, index) => ({ id: item.id, label: `${index + 1}. ${item.kind === 'user' ? 'You' : 'Assistant'}: ${(item.text || '').slice(0, 90)}` }))} api={api} onClose={() => setExportOpen(false)} />}
        {searchTarget.notice && <div role="status" className="flex items-center gap-3 border-b border-line bg-card px-6 py-2 text-[12px] text-ink-2"><span className="flex-1">{searchTarget.notice}</span><button type="button" className="rounded px-2 py-1 text-accent focus-visible:outline-2 focus-visible:outline-accent" onClick={searchTarget.clear}>{tx("Clear match")}</button></div>}
        <div ref={scrollRef} data-conversation-id={threadId} onScroll={conversationScroll.onScroll} tabIndex={transcriptOverflows ? 0 : -1} role={transcriptOverflows ? 'region' : undefined} aria-label={transcriptOverflows ? tx("Conversation") : undefined} className="scroll-thin min-h-0 flex-1 overflow-y-auto select-text focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
          <div ref={transcriptContentRef} className="mx-auto w-full max-w-3xl space-y-4 px-6 pb-8 pt-12">
            {thread.bot && <BotChatContext thread={thread} />}
            <EarlierMessageRevisions thread={thread} />
            {simpleLayout && thread.kind === 'chat' && !timeline.length && !busy && <div className="flex min-h-[220px] flex-col items-center justify-center gap-4 px-2 text-center">
              <BrandMark size={64} />
              <div><h1 className="text-[20px] font-medium tracking-tight text-ink">{tx("Start a conversation")}</h1><p className="mt-2 max-w-[420px] text-[13px] leading-relaxed text-ink-2">{tx("Choose a model below and tell TensorFold what you need. Models has downloads and setup; Complete workspace opens projects and developer tools.")}</p>{localEngineRoute && <p className="mt-2 max-w-[420px] text-[12px] leading-relaxed text-ink-2">{tx("The selected TensorFold model loads on your first send. The first answer can take longer while it loads.")}</p>}</div>
            </div>}
            {transcriptWindow.segments.flatMap(segment => segment.kind === 'gap'
              ? [<div key={`gap-${segment.start}`} className="flex flex-wrap items-center justify-center gap-3 rounded-lg border border-dashed border-line p-3 text-[12px] text-ink-2"><span>{segment.end - segment.start} {tx("earlier transcript rows hidden")}</span><button type="button" className="rounded-lg px-3 py-1 text-accent focus-visible:outline-2 focus-visible:outline-accent" onClick={() => transcriptWindow.load(Math.max(segment.start, segment.end - transcriptWindow.pageSize), segment.end)}>{tx("Load ")}{Math.min(transcriptWindow.pageSize, segment.end - segment.start)} {tx("earlier rows")}</button><button type="button" className="rounded-lg px-3 py-1 text-ink-2 focus-visible:outline-2 focus-visible:outline-accent" onClick={() => transcriptWindow.load(segment.start, segment.end)}>{tx("Show this entire gap")}</button></div>]
              : turnRows.slice(segment.start, segment.end).map((row) => {
              if (row.type === 'work') return (
                <div key={`work-${row.turn.key}`} id={`turn-work-${row.turn.key}`} data-transcript-row={`work-${row.turn.key}`}>
                  <TurnWorkRow turn={row.turn} status={row.turn.running ? st : undefined} phaseLabel={row.turn.running ? loadingPhase : undefined} defaultOpen={!collapseToolRunsDefault} reveal={revealedTurns[row.turn.key] ?? 0} searchItemId={searchTarget.itemId} />
                  {!row.turn.answerId && <TurnOutcome turn={row.turn} onShowActivity={() => showRecordedActivity(row.turn.key)} />}
                </div>
              )
              if (row.type === 'edits') return (
                <div key={`edits-${row.turn.key}`} data-transcript-row={`edits-${row.turn.key}`}>
                  <EditedFilesCard thread={thread} turn={row.turn} canUndo={isTask && !busy && checkpointTurns.has(row.turn.index)} onChanged={refreshGit} />
                </div>
              )
              return <div key={row.item.id} id={`ti-${row.item.id}`} data-transcript-row={`item-${row.item.id}`} className={searchTarget.itemId === row.item.id ? 'rounded-lg outline outline-2 outline-accent outline-offset-4' : undefined}>{renderPinnable(row.item, row.turn)}{row.item.id === row.turn.answerId && <div className="mt-3"><TurnOutcome turn={row.turn} onShowActivity={() => showRecordedActivity(row.turn.key)} /></div>}</div>
            }))}

            <RunRecoveryCard recovery={thread.runRecovery} onEditRequest={() => scrollRef.current?.parentElement?.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message composer"]')?.focus()} onChooseModel={() => useStore.getState().setView({ name: 'models' })} onReviewEffects={() => { const last = [...turnRows].reverse().find(row => row.type === 'work'); if (last) showRecordedActivity(last.turn.key); setReviewOpen(true) }} />
            <RunPlanCard thread={thread} busy={!!busy} />

            <div className="h-px" />
          </div>
        </div>

        {!conversationScroll.following && <div className="pointer-events-none relative z-10 h-0">
          <button type="button" onClick={conversationScroll.jumpToLatest} className="pointer-events-auto absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1.5 whitespace-nowrap rounded-full border border-line-strong bg-card px-3 py-1.5 text-[12px] font-medium text-ink-2 shadow-card hover:bg-surface-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent">
            <Icon name="arrowDown" size={13} />{tx('Jump to latest')}
          </button>
        </div>}

        {/* Docked composer — no scroll scrim: a gradient fading to the opaque
            --canvas paints a visible band over the glass theme's translucent
            canvas. The composer is a distinct floating card, so no fade needed. */}
        <div className="relative shrink-0 px-6 pb-5">
          <div className="mx-auto w-full max-w-3xl">
            {/* Live plan (Goal Mode): a compact progress strip in the transcript so
                the thinking→acting→done cadence is visible without opening the right
                panel. Mirrors Codex's inline plan tracking. */}
            {isTask && thread.goal && thread.goalStatus === 'active' && (thread.plan?.length ?? 0) > 0 && (
              <div className="mb-2 fade-in">
                <div className="inline-flex max-w-full items-center gap-2 rounded-full border border-line bg-card-2/70 px-3 py-1 text-[13px] text-ink-2">
                  <Icon name="grid" size={12} className="shrink-0 text-ink-3" />
                  <span className="shrink-0 font-medium text-ink-3">{(thread.plan ?? []).filter((p) => p.done).length}/{thread.plan!.length} {tx("steps")}</span>
                  <span className="min-w-0 truncate text-ink-3">{(thread.plan ?? []).find((p) => !p.done)?.text ?? tx("wrapping up")}</span>
                </div>
              </div>
            )}
            {pendingApproval && (
              <ApprovalCard
                key={pendingApproval.callId}
                title={pendingApproval.item.title}
                subject={pendingApproval.item.command || pendingApproval.item.path || pendingApproval.item.tool || ''}
                mono={!!pendingApproval.item.command}
                reason={pendingApproval.item.output}
                canAllowScoped={pendingApproval.item.tool !== 'phone_control' && Boolean(thread.projectId || thread.cwd)}
                onDeny={() => approve(threadId, pendingApproval.callId, 'deny')}
                onAllowScoped={() => approve(threadId, pendingApproval.callId, 'allow_always')}
                onAllow={() => approve(threadId, pendingApproval.callId, 'allow')}
              />
            )}
            <BotComposerSettings bot={thread.bot ?? (roomWorkerEffort === undefined ? undefined : { reasoningEffort: roomWorkerEffort })}>
              <Composer mode="thread" thread={thread} />
            </BotComposerSettings>
          </div>
        </div>
      </div>

      {/* The work pane decides for itself whether it is open (see lib/work-pane.ts). */}
      {thread.bot?.executionTarget !== 'vm' && <div className={simpleLayout ? 'hidden' : 'contents'} aria-hidden={simpleLayout || undefined} data-full-workspace-pane><ThreadPanel thread={thread} git={git} onChanged={refreshGit} /></div>}
    </div>
  )
}
