import assert from 'node:assert/strict'
import { GoogleApiError } from '../../../../../electron/agent/google-workspace/transport'
import { find, harness, jsx, load, nodes, text } from '../../../reading/reading-test-harness'
import * as time from './google-calendar-time'

const denied = new GoogleApiError(403, 'permission').message
const review = {
  id: 'review-one', accountId: 'account-a', accountEmail: 'account-a@example.com', revision: 1, digest: 'fixture-digest', expiresAt: Date.now() + 60_000,
  action: { kind: 'gmail.send', email: { to: ['recipient@example.com'], subject: 'Quarterly notes', text: 'Exact fixture body' } },
}
let recentActions: unknown[] = []
const hooks = harness()
const { GoogleActionReviews } = load('src/components/settings/connectors/google/GoogleActionReviews.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, './google-calendar-time': time, '../../../ui': { Button: 'button' },
  '../../../../lib/ipc': { api: { googleWorkspaceExecuteAction: async () => ({ id: review.id, status: 'failed', error: denied }) } },
})
const render = (props: Record<string, unknown>) => hooks.render(() => GoogleActionReviews({ reviews: [], recentActions, refresh: async () => {}, ...props }))
const outcome = (tree: unknown) => { const details = find(tree, (node) => node.type === 'details'); assert.ok(details, 'the saved outcome is listed'); return text(details) }

let tree = render({ reviews: [review], refresh: async () => { recentActions = [{ review, result: { id: review.id, status: 'failed', error: denied } }] } })
await find(tree, (node) => node.type === 'button' && text(node) === 'Review and approve on this Mac').props.onClick()
tree = render({})
assert.ok(text(find(tree, (node) => node.props?.role === 'status')).includes('review the saved outcome'), 'the approval points at the saved outcome')
assert.ok(outcome(tree).includes(denied), 'the saved outcome of a refused send says why Google refused it')

recentActions = [{ review, result: { id: review.id, status: 'uncertain', error: 'Google may have applied this operation, but confirmation was lost.' } }]
assert.ok(outcome(render({})).includes('confirmation was lost'), 'an uncertain outcome keeps the reason the host recorded')

for (const result of [{ id: review.id, status: 'succeeded' }, { id: review.id, status: 'failed', cancelled: true, error: 'Cancelled before sending.' }]) {
  recentActions = [{ review, result }]
  const listed = render({})
  assert.equal(nodes(listed).filter((node) => node.props?.className?.includes('text-warn') && node.type === 'p').length, 0, `${result.status} outcomes show no failure reason`)
}
console.log('Failed and uncertain Google action outcomes show the reason the host recorded')
