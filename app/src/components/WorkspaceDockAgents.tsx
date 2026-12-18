import { authoredText } from '../lib/preferences/language-packs'
import { useStore as useLocaleStore } from '../lib/store'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import clsx from 'clsx'
import type { RoomAgentNodeStatus, RoomAgentTreeNode } from '../lib/room-agent-tree'
import type { ThreadAgentNodeStatus, ThreadAgentTreeNode } from '../lib/thread-agent-tree'
import type { DiffLine, Thread } from '../lib/types'

export interface DiffStats {
  added: number
  removed: number
}

type AgentStatus = ThreadAgentNodeStatus | RoomAgentNodeStatus

const AGENT_STATUS_DOT: Record<AgentStatus, string> = {
  idle: 'bg-ink-4',
  queued: 'bg-ink-4',
  running: 'bg-accent',
  active: 'bg-accent',
  succeeded: 'bg-positive',
  done: 'bg-positive',
  failed: 'bg-danger',
  cancelled: 'bg-ink-4',
}

const AGENT_STATUS_TEXT: Record<AgentStatus, string> = {
  idle: 'text-ink-4',
  queued: 'text-ink-3',
  running: 'text-accent',
  active: 'text-accent',
  succeeded: 'text-positive',
  done: 'text-positive',
  failed: 'text-danger',
  cancelled: 'text-ink-4',
}

const AGENT_STATUS_LABEL: Record<AgentStatus, string> = {
  get idle() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "idle") },
  get queued() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "queued") },
  get running() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "working") },
  get active() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "working") },
  get succeeded() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "done") },
  get done() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "done") },
  get failed() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "failed") },
  get cancelled() { return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "stopped") },
}

export function ThreadDockAgentTreeView({ tree, stats }: { tree: ThreadAgentTreeNode; stats: Map<string, DiffStats> }) {
  return (
    <div className="space-y-1">
      <ThreadDockAgentRow node={tree} stats={stats} />
    </div>
  )
}

function ThreadDockAgentRow({ node, stats }: { node: ThreadAgentTreeNode; stats: Map<string, DiffStats> }) {
  const nodeStats = stats.get(node.id) ?? (node.eventId ? stats.get(node.eventId) : undefined)
  return (
    <div className="min-w-0">
      <AgentRowShell
        name={node.name}
        status={node.status}
        detail={node.detail}
        childCount={node.children.length}
        stats={nodeStats}
        prominent={node.kind === 'thread'}
      />
      {node.children.length > 0 && (
        <div className="ml-3 mt-1 space-y-1 border-l border-line pl-2">
          {node.children.map((child) => <ThreadDockAgentRow key={child.id} node={child} stats={stats} />)}
        </div>
      )}
    </div>
  )
}

export function RoomDockAgentTreeView({ tree }: { tree: RoomAgentTreeNode[] }) {
  const tx = useAuthoredText()
  const visible = tree.filter((node) => node.children.length > 0 || node.status !== 'idle')
  if (visible.length === 0) return <div className="px-1 text-[13px] text-ink-4">{tx("No sub-agents yet.")}</div>
  return (
    <div className="space-y-1">
      {visible.map((node) => <RoomDockAgentRow key={node.id} node={node} />)}
    </div>
  )
}

function RoomDockAgentRow({ node }: { node: RoomAgentTreeNode }) {
  return (
    <div className="min-w-0">
      <AgentRowShell
        name={node.name}
        status={node.status}
        detail={node.kind === 'seat' ? node.role || node.detail : node.detail}
        childCount={node.children.length}
        prominent={node.kind === 'seat'}
      />
      {node.children.length > 0 && (
        <div className="ml-3 mt-1 space-y-1 border-l border-line pl-2">
          {node.children.map((child) => <RoomDockAgentRow key={child.id} node={child} />)}
        </div>
      )}
    </div>
  )
}

function AgentRowShell({
  name,
  status,
  detail,
  childCount,
  stats,
  prominent,
}: {
  name: string
  status: AgentStatus
  detail: string
  childCount: number
  stats?: DiffStats
  prominent?: boolean
}) {
  return (
    <div className={clsx('flex min-w-0 items-start gap-2 rounded-lg px-2 py-1.5', prominent ? 'bg-card-2/70' : 'hover:bg-ink-5')}>
      <span className={clsx('mt-[7px] h-2 w-2 shrink-0 rounded-sm', AGENT_STATUS_DOT[status], (status === 'running' || status === 'active') && 'animate-pulse')} />
      <div className="min-w-0 flex-1">
        <div className="flex min-w-0 items-center gap-1.5">
          <span title={name} className={clsx('min-w-0 truncate text-[13px] font-medium', prominent ? 'text-ink' : 'text-ink-2')}>{name}</span>
          {childCount > 0 && <span className="shrink-0 rounded bg-ink-5 px-1.5 text-[12px] tabular-nums text-ink-3">{childCount}</span>}
        </div>
        <div title={detail} className="mt-0.5 truncate text-[12px] text-ink-4">{detail}</div>
      </div>
      <div className="flex shrink-0 flex-col items-end gap-0.5 pt-0.5">
        <span className={clsx('text-[12px] font-medium', AGENT_STATUS_TEXT[status])}>{AGENT_STATUS_LABEL[status]}</span>
        {stats && (stats.added > 0 || stats.removed > 0) && (
          <span className="font-mono text-[12px]">
            {stats.added > 0 && <span className="text-positive">+{stats.added}</span>}
            {stats.added > 0 && stats.removed > 0 && <span className="text-ink-4"> </span>}
            {stats.removed > 0 && <span className="text-danger">-{stats.removed}</span>}
          </span>
        )}
      </div>
    </div>
  )
}

export function countRoomAgentNodes(node: RoomAgentTreeNode): number {
  return node.children.reduce((sum, child) => sum + 1 + countRoomAgentNodes(child), 0)
}

export function threadAgentDiffStats(thread: Thread): Map<string, DiffStats> {
  const stats = new Map<string, DiffStats>()
  for (const item of thread.timeline) {
    if (item.kind !== 'tool' || !item.diff?.length) continue
    const aliases = [
      item.id,
      item.subAgentId,
      item.subAgent?.id,
      item.args?.agentId,
      item.args?.subAgentId,
      item.args?.subagentId,
      item.args?.id,
    ]
      .filter((value): value is string => typeof value === 'string' && value.trim().length > 0)
      .flatMap((value) => [value, value.startsWith('subagent:') ? value : `subagent:${value}`])
    if (aliases.length === 0) continue
    const diff = diffStats(item.diff)
    for (const alias of aliases) {
      const current = stats.get(alias) ?? { added: 0, removed: 0 }
      current.added += diff.added
      current.removed += diff.removed
      stats.set(alias, current)
    }
  }
  return stats
}

function diffStats(lines: DiffLine[]): DiffStats {
  return lines.reduce<DiffStats>((sum, line) => {
    if (line.type === 'add') sum.added += 1
    else if (line.type === 'del') sum.removed += 1
    return sum
  }, { added: 0, removed: 0 })
}
