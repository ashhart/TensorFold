// Run: node electron/main/host/thread-revert-fork.resume-cursor.test.ts
import assert from 'node:assert/strict'
import { createThreadRevertApply } from './thread-revert-fork'
import { closeAllCodexAppServerSessions, getOrCreateCodexAppServerSession, pooledCodexAppServerSessionKeys, type CodexStdioTransport } from '../../agent/codex-app-server'
import { store } from '../state'
import type { Thread } from '../../agent/types'

const savedThreads = store.threads
const savedWin = store.win
const first = { role: 'user', content: 'Synthetic first turn' }
const thread = {
  id: 'reverted-thread', title: 'Synthetic', kind: 'task', status: 'idle', cwd: '/synthetic-root', createdAt: 1, updatedAt: 1,
  apiMessages: [first, { role: 'assistant', content: 'Synthetic reply' }, { role: 'user', content: 'Synthetic second turn' }],
  timeline: [],
  codexResumeCursor: { threadId: 'synthetic-codex-session' },
  claudeResumeCursor: { sessionId: 'synthetic-claude-session' },
  openCodeResumeCursor: { sessionId: 'synthetic-opencode-session' },
  piResumeCursor: { sessionId: 'synthetic-pi-session' },
  cursorResumeCursor: { sessionId: 'synthetic-cursor-session' },
  ompResumeCursor: { sessionId: 'synthetic-omp-session', sessionPath: '/synthetic-root/session.jsonl' },
} as unknown as Thread
function fakeTransport(): CodexStdioTransport {
  let onLine: (line: string) => void = () => {}
  return {
    write(line: string) {
      const message = JSON.parse(line)
      const result = message.method === 'thread/start' ? { thread: { id: 'synthetic-codex-session' } } : {}
      if (message.id != null) queueMicrotask(() => onLine(JSON.stringify({ jsonrpc: '2.0', id: message.id, result })))
    },
    onLine(cb: (line: string) => void) { onLine = cb },
    onClose() {},
    kill() {},
  }
}

const other = { ...thread, id: 'other-thread', apiMessages: [...thread.apiMessages] } as Thread

try {
  store.win = null
  store.threads = [thread, other]
  closeAllCodexAppServerSessions()
  await getOrCreateCodexAppServerSession('reverted-thread', fakeTransport, {}, null)
  await getOrCreateCodexAppServerSession('other-thread', fakeTransport, {}, null)
  let persisted = 0
  const published: unknown[] = []
  const applyRevert = createThreadRevertApply({ persistThreads: () => { persisted++ }, remoteServer: () => ({ publish: (event) => { published.push(event) } }), spineHost: () => null })
  applyRevert('reverted-thread', { apiMessages: [first], timeline: [] })

  assert.deepEqual(thread.apiMessages, [first])
  assert.equal(thread.codexResumeCursor ?? null, null, 'a revert drops the Codex session that still holds the removed turns')
  assert.equal(thread.claudeResumeCursor ?? null, null)
  assert.equal(thread.openCodeResumeCursor ?? null, null)
  assert.equal(thread.piResumeCursor ?? null, null)
  assert.equal(thread.cursorResumeCursor ?? null, null)
  assert.equal(thread.ompResumeCursor ?? null, null)
  assert.deepEqual(pooledCodexAppServerSessionKeys(), ['other-thread'], 'the live pooled Codex session of the reverted thread is closed')
  assert.equal(thread.conversationRevision, 1)
  assert.equal(persisted, 1)
  assert.equal(published.length, 1)
  assert.deepEqual(other.codexResumeCursor, { threadId: 'synthetic-codex-session' }, 'another thread keeps its session')
  console.log('PASS thread-revert-fork: a turn revert drops every engine resume cursor and its pooled Codex session')
} finally {
  closeAllCodexAppServerSessions()
  store.threads = savedThreads
  store.win = savedWin
}
