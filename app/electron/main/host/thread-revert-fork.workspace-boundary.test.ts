import assert from 'node:assert/strict'
import { createThreadForkFactory } from './thread-revert-fork'
import { resolveThreadRunCwd } from './thread-run-policy'
import { store } from '../state'
import type { Thread } from '../../agent/types'

const savedThreads = store.threads
const savedWin = store.win
const conversation = { apiMessages: [{ role: 'user', content: 'Synthetic first turn' }], timeline: [] }
const fork = { turn: 1, branch: 'synthetic-branch', fileRef: null, conversation, checkpoint: {} } as any
// The filesystem root exists everywhere and is outside every home folder, so a home-confined run refuses it.
const outside = '/'
const paired = {
  id: 'paired-source', title: 'Synthetic phone task', kind: 'task', status: 'idle', cwd: outside, createdAt: 1, updatedAt: 1,
  workspaceBoundary: 'home', workspace: null, apiMessages: conversation.apiMessages, timeline: [],
} as unknown as Thread
const ordinary = { ...paired, id: 'ordinary-source', workspaceBoundary: undefined } as unknown as Thread

try {
  store.win = null
  store.threads = [paired, ordinary]
  const createForkThread = createThreadForkFactory({ persistThreads: () => {}, remoteServer: () => ({ publish: () => {} }), spineHost: () => null })

  const forked = createForkThread(paired.id, fork)
  assert.ok(forked)
  assert.equal(forked.workspaceBoundary, 'home', 'a fork of a home-confined task stays home-confined')
  await assert.rejects(resolveThreadRunCwd(forked, forked.workspace ?? null), /limited to the home folder/, 'the fork\'s runs keep the home folder check')

  const worktree = createForkThread(paired.id, fork, { cwd: '/synthetic-worktree' })
  assert.equal(worktree?.workspaceBoundary, 'home', 'a worktree fork stays home-confined too')

  assert.equal('workspaceBoundary' in (createForkThread(ordinary.id, fork) ?? {}), false, 'an ordinary fork gains no boundary')
  const confinedChat = { ...paired, id: 'confined-chat', kind: 'chat' } as unknown as Thread
  await assert.rejects(resolveThreadRunCwd(confinedChat, confinedChat.workspace ?? null), /limited to the home folder/, 'chat runs keep the home folder check')
  const chatWithoutWorkspace = { ...confinedChat, cwd: '', workspace: null }
  assert.equal(await resolveThreadRunCwd(chatWithoutWorkspace, null), '', 'a chat with no workspace remains valid')
  console.log('PASS thread-revert-fork: a fork keeps the source task\'s home-folder boundary')
} finally {
  store.threads = savedThreads
  store.win = savedWin
}
