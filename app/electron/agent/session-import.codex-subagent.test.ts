import assert from 'node:assert/strict'
import { collectImportableSessions, parseCodexRollout, scanImportableSessions, type SessionFileSystem } from './session-import'

const jsonl = (lines: unknown[]) => lines.map((line) => JSON.stringify(line)).join('\n')

// The parent session the user typed into.
const parent = jsonl([
  { type: 'session_meta', payload: { id: 'thread-parent', session_id: 'thread-parent', source: 'cli', timestamp: '2026-07-01T10:00:00Z', cwd: '/srv/app' } },
  { timestamp: '2026-07-01T10:00:05Z', type: 'event_msg', payload: { type: 'user_message', message: 'Ship the release' } },
  { timestamp: '2026-07-01T10:01:00Z', type: 'response_item', payload: { type: 'message', role: 'assistant', content: [] } },
])

// A subagent it spawned: its own thread id, the parent's session_id, written later than the parent.
const subagent = jsonl([
  { type: 'session_meta', payload: { id: 'thread-child', session_id: 'thread-parent', source: { subagent: { thread_spawn: { parent_thread_id: 'thread-parent', depth: 1 } } }, timestamp: '2026-07-01T10:02:00Z', cwd: '/srv/app' } },
  { timestamp: '2026-07-01T10:05:00Z', type: 'response_item', payload: { type: 'message', role: 'assistant', content: [] } },
])

assert.equal(parseCodexRollout(subagent), null)
const picked = collectImportableSessions([parseCodexRollout(parent), parseCodexRollout(subagent)])
assert.deepEqual(picked.map((s) => [s.sessionId, s.title, s.messageCount, s.resumeCursor]), [
  ['thread-parent', 'Ship the release', 2, { threadId: 'thread-parent' }],
])

const files: Record<string, string> = { '/srv/rollouts/rollout-child.jsonl': subagent, '/srv/rollouts/rollout-parent.jsonl': parent }
const fs: SessionFileSystem = {
  listFiles: async (source) => (source === 'codex' ? Object.keys(files) : []),
  readFile: async (path) => files[path],
}
scanImportableSessions(fs, { sources: ['codex'] }).then((sessions) => {
  assert.deepEqual(sessions.map((s) => [s.sessionId, s.title]), [['thread-parent', 'Ship the release']])
  console.log('session-import skips subagent rollouts')
}).catch((error) => { console.error(error); process.exit(1) })
