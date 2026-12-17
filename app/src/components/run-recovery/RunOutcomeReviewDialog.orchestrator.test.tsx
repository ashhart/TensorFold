import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

Object.assign(globalThis, { document: { body: {} } })
const reviews: unknown[] = []
const localThreads = [{ id: 'local-chat', orchestratorHostId: null }]
const api = {
  reviewRunOutcome: async (input: { threadId: string; runId: string }) => {
    reviews.push(input)
    if (!localThreads.some((thread) => thread.id === input.threadId && !thread.orchestratorHostId)) throw new Error('Choose a local conversation.')
    return { reviewedRunId: input.runId }
  },
}
const state = { settings: { uiPreferences: { locale: 'en' } }, threads: [] as unknown[] }
const useStore = Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state, setState: (update: (value: typeof state) => Partial<typeof state>) => Object.assign(state, update(state)) })
const flow = { useFlowText: () => ({ t: (key: string) => key, authored: (value: string) => value, known: () => true }) }
const recovery = { state: 'needs_review', retry: 'requires_review', runId: 'run-one', message: 'The provider stopped answering mid-request.' }

function open(thread: Record<string, unknown>) {
  const hooks = harness()
  let closed = 0
  const { RunOutcomeReviewDialog } = load('src/components/run-recovery/RunOutcomeReviewDialog.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: unknown) => node },
    '../../lib/ipc': { api }, '../../lib/store': { useStore }, '../../lib/preferences/useFlowText': flow,
    '../navigation/useAccessibleDialog': { useAccessibleDialog: () => {} },
  })
  const view = () => hooks.render(() => RunOutcomeReviewDialog({ thread: { ...thread, runRecovery: recovery }, onClose: () => { closed++ } }))
  const record = (tree: unknown) => find(tree, (node) => node.type === 'button' && text(node) === 'review.record')
  let tree = view()
  find(tree, (node) => node.type === 'input' && node.props.type === 'checkbox').props.onChange({ target: { checked: true } })
  tree = view()
  return { tree, record, closed: () => closed }
}

const remote = open({ id: 'remote-chat', orchestratorHostId: 'orchestrator-one' })
assert.equal(remote.record(remote.tree).props.disabled, true, 'Record review is disabled for a chat run by a paired Orchestrator, which this host always refuses')
remote.record(remote.tree).props.onClick()
await settle()
assert.deepEqual(reviews, [], 'no review is sent for an Orchestrator chat')
assert.match(text(remote.tree), /Review this outcome on the Orchestrator that ran it/)
assert.equal(find(remote.tree, (node) => node.type === 'input').props.disabled, true)

const local = open({ id: 'local-chat', orchestratorHostId: null })
assert.equal(local.record(local.tree).props.disabled, false)
assert.doesNotMatch(text(local.tree), /Orchestrator that ran it/)
local.record(local.tree).props.onClick()
await settle()
assert.deepEqual(reviews, [{ threadId: 'local-chat', runId: 'run-one' }], 'a local chat still records its review')
assert.equal(local.closed(), 1)
console.log('Outcome reviews are recorded only for chats this host runs')
