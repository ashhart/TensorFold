import assert from 'node:assert/strict'
import clsx from 'clsx'
import { find, harness, jsx, load, nodes, text } from '../reading/reading-test-harness'
import type { Steer } from './SteerQueueList'

const listHooks = harness()
const rowHooks = new Map<string, ReturnType<typeof harness>>()
const modules = new Map<string, any>()
const loadQueue = (hooks: ReturnType<typeof harness>) => load('src/components/composer/SteerQueueList.tsx', { react: hooks.hooks, 'react/jsx-runtime': jsx, clsx, '../../lib/icons': { Icon: 'icon' } })
const { SteerQueueList, QueuedFollowUpRow } = loadQueue(listHooks)
const queued: Steer[] = [{ id: 'first', text: 'check the tests', status: 'queued' }, { id: 'second', text: 'then the docs', status: 'queued' }]
let ownerEditing: string | null = null
const guided: string[] = []
const owner = {
  liveSteering: true, running: true, onRemove() {}, onEdit: async () => true,
  onEditingChange: (id: string | null) => { ownerEditing = id },
  onGuide: (id: string) => { if (!ownerEditing) guided.push(id) },
}
const row = (id: string) => {
  const element = nodes(listHooks.render(() => SteerQueueList({ queued, ...owner }))).find((node) => node.type === QueuedFollowUpRow && node.props.q.id === id)
  assert.ok(element, `the queue lists ${id}`)
  if (!rowHooks.has(id)) { const hooks = harness(); rowHooks.set(id, hooks); modules.set(id, loadQueue(hooks).QueuedFollowUpRow) }
  const tree = rowHooks.get(id)!.render(() => modules.get(id)(element.props))
  return (label: string) => find(tree, (node) => node.type === 'button' && (node.props['aria-label'] === label || text(node) === label))
}

assert.ok(!row('first')('Guide').props.disabled, 'with no edit open, every queued follow-up can be guided')
row('second')('Edit queued follow-up').props.onClick()
assert.equal(ownerEditing, 'second', 'the owner still hears that an edit opened')
const guide = row('first')('Guide')
assert.equal(guide.props.disabled, true, 'Guide on another follow-up is disabled while an edit is open, because the owner ignores it then')
guide.props.onClick()
assert.deepEqual(guided, [])

row('second')('Cancel').props.onClick()
assert.equal(ownerEditing, null)
const ready = row('first')('Guide')
assert.ok(!ready.props.disabled, 'closing the edit enables Guide again')
ready.props.onClick()
assert.deepEqual(guided, ['first'])
console.log('Queued follow-ups cannot be guided while another follow-up is being edited, and can again once the edit closes')
