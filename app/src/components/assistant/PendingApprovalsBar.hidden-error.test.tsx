import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'
import { selectPendingApprovals } from './pending-approvals'

const event = (id: string, createdAt: number, outbound: boolean) => ({ id, connectorId: 'slack', title: `Approval ${id}`, summary: 'Synthetic request', actor: 'Fixture', threadKey: `slack:${id}`,
  createdAt, priority: 'normal', requiresApproval: true, approvalStatus: 'pending', action: outbound ? 'send_requested' : 'connector_action' })
let events = [event('send', 3, true), event('plain', 2, false), event('kept', 1, true)]
const failures: Record<string, string> = { send: 'Connector approval not found.', plain: 'Synthetic role refusal', kept: 'Synthetic digest mismatch' }
const hooks = harness()
const { PendingApprovalsBar } = load('src/components/assistant/PendingApprovalsBar.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, './pending-approvals': { selectPendingApprovals }, './OutboundApprovalDialog': { OutboundApprovalDialog: 'dialog' },
  '../../lib/icons': { Icon: 'icon' }, '../../lib/brand': { BrandIcon: 'brand', connectorBrand: (id: string) => id },
  '../../lib/ipc': { api: { resolveConnectorApproval: async (id: string) => { throw new Error(failures[id]) } } },
})
const render = () => hooks.render(() => PendingApprovalsBar({ events, onResolved: () => { events = events.filter((item) => item.id !== 'send') } }))
const click = (id: string, label: string) => {
  const row = find(render(), (node) => node.type === 'div' && nodes(node).filter((child) => child.type === 'brand').length === 1 && text(node).includes(`Approval ${id}`))
  const button = row && find(row, (node) => node.type === 'button' && text(node) === label)
  assert.ok(button, `${label} for ${id}`)
  void button.props.onClick()
}
const alert = () => { const node = find(render(), (item) => item.type === 'p' && item.props.role === 'alert'); return node ? text(node) : null }
const dialog = () => find(render(), (node) => node.type === 'dialog')
click('send', 'Review')
assert.equal(dialog()?.props.event.id, 'send', 'Review opens the outbound approval dialog')
void dialog().props.onConfirm('digest')
await settle()
assert.equal(dialog(), undefined, 'the dialog closes once its approval has left the queue')
assert.equal(alert(), 'Connector approval not found.', 'An approval that failed and then left the queue still shows why it failed')
click('plain', 'Reject')
await settle()
assert.equal(alert(), 'Synthetic role refusal', 'later decisions in the bar still report their errors')
click('kept', 'Review')
void dialog().props.onConfirm('digest')
await settle()
assert.equal(dialog()?.props.error, 'Synthetic digest mismatch', 'an open dialog still shows its own error')
assert.equal(alert(), null, 'the error is not repeated under an open dialog')
console.log('PASS the approvals bar keeps showing errors after a reviewed approval leaves the queue')
