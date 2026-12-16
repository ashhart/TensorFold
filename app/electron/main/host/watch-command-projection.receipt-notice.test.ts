import assert from 'node:assert/strict'
import {store} from '../state'
import {createWatchCommandProjection} from './watch-command-projection'
import type {WatchSnapshot} from '../../../shared/watch-relay'
import type {Thread} from '../../agent/types'

const original = {...store}
const input: WatchSnapshot = {version: 1, session: 'paired-session', generatedAt: 10, emittedAt: 10, connected: true, serverName: 'Host', jobs: [{id: 'shared-task', title: 'Task', state: 'finished', updatedAt: 1, canReply: true, latestReply: null, latestReplyId: null}], running: 0, queued: 0, approvals: 0, transcriptReview: false, error: null}
const thread = (timeline: unknown[]): Thread => ({id: 'shared-task', title: 'Task', kind: 'task', cwd: '', providerId: 'example', model: 'example', createdAt: 1, updatedAt: 2, status: 'running', apiMessages: [], timeline} as Thread)
const project = createWatchCommandProjection({now: () => 50, activeThreadIds: () => ['shared-task'], environment: () => ({VONTRA_SECURITY_ROLE: 'operator'})})
const stateOf = (timeline: unknown[]) => { store.threads = [thread(timeline)]; return project(input, 'paired-session').jobs[0].state }
try {
  store.settings = {remoteControl: {serverName: 'Host'}} as any
  store.jobs = []; store.connectorEvents = []; store.missions = []
  // Settlement leaves an earlier run's receipt notice 'awaiting' for good when that run needed review.
  const receipt = {id: 'receipt-1', kind: 'notice', title: 'Run receipt', text: 'Run receipt: cancelled.', state: 'awaiting', runReceipt: {}}
  assert.equal(stateOf([receipt, {id: 'a', kind: 'assistant', text: 'working'}]), 'running', 'an old receipt notice does not make a new run wait')
  const verify = {id: 'verify-1', kind: 'notice', title: 'Verify-on-stop', text: 'Code changes need fresh verification.', state: 'awaiting'}
  assert.equal(stateOf([verify]), 'running', 'a verify-on-stop nudge is for the agent, not the user')
  assert.equal(stateOf([receipt, {id: 'tool-1', kind: 'tool', state: 'awaiting'}]), 'waiting', 'a tool awaiting approval still waits')
  assert.equal(stateOf([receipt, {id: 'ap-1', kind: 'approval', state: 'pending'}]), 'waiting', 'a pending approval still waits')
  assert.equal(stateOf([{...receipt, state: 'ok'}]), 'running')
  console.log('watch shows a running task as running when only a notice is awaiting')
} finally { Object.assign(store, original) }
