import assert from 'node:assert/strict'
import { find, harness, jsx, load } from '../reading/reading-test-harness'

const focused: string[] = []
const listeners = new Set<(event: any) => void>()
const doc: any = { activeElement: null, addEventListener: (_: string, listener: any) => listeners.add(listener), removeEventListener: (_: string, listener: any) => listeners.delete(listener) }
const element = (name: string) => { const node: any = { name, focus() { focused.push(name); doc.activeElement = node } }; return node }
const opener = element('opener'), cancel = element('cancel'), approve = element('approve')
Object.defineProperty(globalThis, 'document', { configurable: true, value: doc })
doc.activeElement = opener

const hooks = harness()
const { OutboundApprovalDialog } = load('src/components/assistant/OutboundApprovalDialog.tsx', { react: hooks.hooks, 'react/jsx-runtime': jsx, '../ui': { Button: 'button' } })
const event = { id: 'review-1', connectorId: 'whatsapp', reviewDigest: 'a'.repeat(64), outbound: { connectorId: 'whatsapp', recipient: 'synthetic-recipient', body: 'See you at six' } }
const closed: string[] = []
const render = (busy: boolean, onClose: () => void) => {
  const tree = hooks.render(() => OutboundApprovalDialog({ event, busy, onConfirm() {}, onClose }))
  const dialog = find(tree, (node) => node.type === 'div' && node.props.role === 'dialog')
  assert.ok(dialog, 'the dialog renders')
  const ref = dialog.ref ?? dialog.props.ref
  ref.current ??= Object.assign(element('dialog'), { querySelectorAll: () => [cancel, approve] })
  hooks.flush()
}
const press = (key: string) => { for (const listener of [...listeners]) listener({ key, shiftKey: false, preventDefault() {} }) }
render(false, () => closed.push('first'))
assert.deepEqual([focused, doc.activeElement.name], [['dialog'], 'dialog'], 'opening the dialog focuses it')
approve.focus()
render(false, () => closed.push('second'))
assert.equal(doc.activeElement.name, 'approve', 'A parent re-render with a new onClose keeps focus on the chosen button')
render(true, () => closed.push('busy'))
assert.deepEqual(focused, ['dialog', 'approve'], 'focus never left the dialog for the element behind it')
press('Escape')
assert.deepEqual([...closed], [], 'Escape is ignored while the message is sending')
render(false, () => closed.push('latest'))
press('Escape')
assert.deepEqual(closed, ['latest'], 'Escape calls the latest onClose')
assert.equal(listeners.size, 1, 'one key listener stays registered')
hooks.cleanup()
assert.deepEqual([listeners.size, doc.activeElement.name], [0, 'opener'], 'closing removes the listener and returns focus to the opener')
console.log('PASS the outbound review dialog keeps keyboard focus across parent re-renders and busy changes')
