import { captureThreadMemoryPolicy } from '../../../shared/thread-memory-policy'
import { randomUUID } from 'node:crypto'
import { spineEligible } from '../../agent/incognito'
import { closeCodexAppServerSession } from '../../agent/codex-app-server'
import type { EventSpineHost } from '../../agent/event-spine-host'
import type { ConversationState } from '../../agent/conversation-checkpoints'
import type { TurnFork } from '../../agent/turn-checkpoints'
import type { Thread } from '../../agent/types'
import { sendToRenderer } from './renderer-events'
import { store } from '../state'

export interface ThreadRevertForkDeps {
  persistThreads(): void
  // remoteServer + spineHost are forward-declared / assigned later in the bootstrap than this
  // factory; accessors keep the lookups lazy so the factory can be constructed early.
  remoteServer(): { publish(event: { kind: string; data: unknown }): void }
  spineHost(): EventSpineHost | null
}

/** A bot keeps its captured executor; a host worktree cannot stand in for it. */
export function assertThreadForkRestrictions(source: Pick<Thread, 'bot' | 'engine'>, worktree: boolean): void {
  if (source.bot === undefined) return
  if (!source.bot || typeof source.bot !== 'object' || Array.isArray(source.bot)) throw new Error('This chat has an invalid captured bot configuration; start a new bot chat.')
  if (worktree) throw new Error('Bot conversations cannot fork into a host worktree. Fork this chat without a worktree to retain its captured permissions.')
  if (source.engine && source.engine !== 'native') throw new Error('Bot conversations require TensorFold\'s native permission checks before they can fork.')
}

function frozenBotCopy(bot: NonNullable<Thread['bot']>): NonNullable<Thread['bot']> {
  const copy = structuredClone(bot)
  const seen = new WeakSet<object>()
  const freeze = (value: unknown): void => {
    if (!value || typeof value !== 'object' || seen.has(value)) return
    seen.add(value)
    for (const child of Object.values(value)) freeze(child)
    Object.freeze(value)
  }
  freeze(copy)
  return copy
}

/**
 * Apply a turn-revert's restored conversation to the live thread (VST-036): swap the
 * messages/timeline back, persist, and push the update so the renderer reflects the revert.
 *
 * Extracted verbatim from the registerWorkspaceIpc callback in main-app.ts.
 */
export function createThreadRevertApply(deps: ThreadRevertForkDeps): (threadId: string, conversation: ConversationState) => void {
  const { persistThreads, remoteServer } = deps
  return function applyThreadRevert(threadId, conversation) {
    const thread = store.threads.find((t) => t.id === threadId)
    if (!thread) return
    thread.apiMessages = conversation.apiMessages as typeof thread.apiMessages
    thread.timeline = conversation.timeline as typeof thread.timeline
    // Goal/plan were part of the snapshot: restore them too, and CLEAR them when the
    // turn being restored predates them (a revert that keeps a later goal is half-applied).
    thread.goal = typeof conversation.goal === 'string' && conversation.goal ? conversation.goal : undefined
    thread.goalStatus = (conversation.goalStatus as Thread['goalStatus']) || undefined
    thread.plan = Array.isArray(conversation.plan) ? (conversation.plan as Thread['plan']) : undefined
    // An engine session still holds the removed turns; like a fork, start over from the restored messages.
    thread.codexResumeCursor = null
    thread.claudeResumeCursor = null
    thread.openCodeResumeCursor = null
    thread.piResumeCursor = null
    thread.cursorResumeCursor = null
    thread.ompResumeCursor = null
    closeCodexAppServerSession(thread.id)
    // This push is an authoritative replacement, not a potentially-stale persistence
    // snapshot racing live deltas. Bump the epoch so renderer projections accept the
    // shorter timeline/apiMessages produced by a revert exactly once.
    thread.conversationRevision = (thread.conversationRevision ?? 0) + 1
    thread.updatedAt = Date.now()
    persistThreads()
    sendToRenderer('thread:update', thread)
    remoteServer().publish({ kind: 'thread', data: thread })
  }
}

/**
 * Create the forked thread from a turn fork (VST-036): seeded with the fork's conversation,
 * homed like its source (project/cwd/provider), WITHOUT the source's engine resume cursors —
 * the forked history diverges, so resuming the original harness session would desync; the
 * seeded apiMessages carry the context instead.
 *
 * Extracted verbatim from the registerWorkspaceIpc callback in main-app.ts.
 */
export function createThreadForkFactory(deps: ThreadRevertForkDeps): (sourceThreadId: string, fork: TurnFork, overrides?: { cwd?: string; notice?: string }) => Thread | null {
  const { persistThreads, remoteServer, spineHost } = deps
  return function createForkThread(sourceThreadId, fork, overrides) {
    const source = store.threads.find((t) => t.id === sourceThreadId)
    if (!source) return null
    assertThreadForkRestrictions(source, overrides?.cwd !== undefined)
    const now = Date.now()
    const t: Thread = {
      id: randomUUID(),
      title: `Fork of ${source.title}`,
      kind: source.kind,
      documentSourceIds: source.documentSourceIds ? [...source.documentSourceIds] : [],
      memoryPolicy: { ...captureThreadMemoryPolicy(source) },
      memoryPolicyRevision: 0,
      ...(source.bot ? { bot: frozenBotCopy(source.bot) } : {}),
      ...(source.phoneLocalOnly ? { phoneLocalOnly: true } : {}),
      ...(source.googleLocalOnly ? { googleLocalOnly: true } : {}),
      projectId: source.projectId ?? null,
      // A fork worktree (VST-036) homes the fork at its own copy of the fork-point
      // snapshot; otherwise the fork shares the source folder as before. A worktree
      // fork drops the SSH workspace binding — the worktree is local by construction.
      cwd: overrides?.cwd ?? source.cwd,
      workspace: overrides?.cwd ? null : source.workspace ?? null,
      // A task paired from a phone stays confined to the home folder and out of input history, like its edits.
      ...(source.workspaceBoundary ? { workspaceBoundary: source.workspaceBoundary } : {}),
      parentId: source.id,
      forkedAt: now,
      orchestratorHostId: source.orchestratorHostId,
      providerId: source.providerId,
      providerAccountId: source.providerAccountId,
      model: source.model,
      createdAt: now,
      updatedAt: now,
      status: 'idle',
      apiMessages: fork.conversation.apiMessages as Thread['apiMessages'],
      timeline: [
        ...(fork.conversation.timeline as Thread['timeline']),
        {
          id: randomUUID(),
          kind: 'notice',
          text: `Forked from “${source.title}” at turn ${fork.turn} (branch ${fork.branch}). This thread continues independently — the original is untouched.${overrides?.notice ? `\n${overrides.notice}` : ''}`,
          createdAt: now,
        },
      ],
      ...(typeof fork.conversation.goal === 'string' && fork.conversation.goal ? { goal: fork.conversation.goal } : {}),
      ...(fork.conversation.goalStatus ? { goalStatus: fork.conversation.goalStatus as Thread['goalStatus'] } : {}),
      ...(Array.isArray(fork.conversation.plan) ? { plan: fork.conversation.plan as Thread['plan'] } : {}),
      ...(source.incognito ? { incognito: true } : {}),
    }
    store.threads.unshift(t)
    persistThreads()
    if (spineEligible(t)) {
      spineHost()?.executeCommand(
        { commandId: randomUUID(), aggregate: 'thread', streamId: t.id, kind: 'thread.fork', actor: 'user' },
        () => ({ aggregate: 'thread', streamId: t.id, type: 'thread.forked', payload: { sourceThreadId, turn: fork.turn, branch: fork.branch } }),
      )
    }
    sendToRenderer('thread:update', t)
    remoteServer().publish({ kind: 'thread', data: t })
    return t
  }
}
