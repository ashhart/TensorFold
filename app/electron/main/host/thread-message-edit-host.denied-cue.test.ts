import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { Thread } from '../../agent/types'
import { WorkspaceMutationGuard } from './workspace-mutation-guard'

process.env.VONTRA_HOME = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-denied-cue-'))
const { saveThreads, closeSessionSearchIndexes } = await import('../../store')
const { createThreadMessageEditHost } = await import('./thread-message-edit-host')

const thread: Thread = { id: 'synthetic-chat', title: 'Synthetic chat', kind: 'chat', cwd: '', providerId: 'local', model: 'synthetic', createdAt: 1, updatedAt: 1, status: 'idle',
  apiMessages: [{ role: 'user', content: 'SYNTHETIC_FIRST' }, { role: 'assistant', content: 'SYNTHETIC_ANSWER' }],
  timeline: [{ id: 'u', kind: 'user', text: 'SYNTHETIC_FIRST' }, { id: 'a', kind: 'assistant', text: 'SYNTHETIC_ANSWER' },
    { id: 'stopped-guide', kind: 'cue', text: 'Guidance sent just before Stop', state: 'denied', meta: 'not applied' }] }
const threads = [thread]
const host = createThreadMessageEditHost({ threads: () => threads, provider: () => undefined, aborters: new Map(), guard: new WorkspaceMutationGuard(), publish: () => {} })
try {
  await saveThreads(threads)
  const input = { ...host.prepare(thread.id, 'u'), threadId: thread.id, text: 'SYNTHETIC_REVISED' }
  const edited = await host.edit(input)
  assert.equal(edited.apiMessages[0].content, 'SYNTHETIC_REVISED', 'a cue that was never applied does not block editing the chat')
  for (const state of [undefined, 'pending', 'running', 'awaiting'] as const) {
    threads[0].timeline.push({ id: `cue-${state}`, kind: 'cue', text: 'Queued guidance', ...(state ? { state } : {}) })
    assert.throws(() => host.prepare(thread.id, 'u'), /pending guidance/, `a ${state ?? 'stateless'} cue still blocks editing`)
    threads[0].timeline.pop()
  }
} finally { closeSessionSearchIndexes() }
console.log('PASS message edit host: only pending guidance blocks edits; a cue that was never applied does not')
