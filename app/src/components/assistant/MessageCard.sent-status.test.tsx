import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, text } from '../reading/reading-test-harness'

const hooks = harness()
const { MessageCardView } = load('src/components/assistant/MessageCard.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  '../../lib/icons': { Icon: 'icon' }, '../BrandMark': { BrandMark: 'brand-mark' }, '../../lib/brand': { BrandIcon: 'brand-icon', connectorBrand: () => null },
})
const card = (status: string) => {
  const view = hooks.render(() => MessageCardView({ items: [{ id: `m-${status}`, author: 'Riley Park', text: 'See you at noon', status, sort: 1 }] }))
  const element = find(view, (node) => typeof node.type === 'function' && node.props.item?.id === `m-${status}`)
  assert.ok(element, 'the message card is rendered')
  return hooks.render(() => element.type(element.props))
}
const sent = card('sent')
assert.equal(text(find(sent, (node) => node.props?.role === 'status')), 'Delivered', 'a sent message reports its delivery')
assert.deepEqual(nodes(sent).filter((node) => /^(Delivered|Sent)$/.test(text(node))).map(text), ['Delivered'], 'A sent message shows one delivery status, not "Delivered" and "Sent"')
assert.equal(text(find(card('failed'), (node) => node.props?.role === 'status')), 'Delivery failed', 'other delivery states keep their status line')
console.log('PASS a sent message card shows a single delivery status')
