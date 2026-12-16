import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from '../../reading/reading-test-harness'
import * as connectionState from './messaging-connection-state'

const hooks = harness()
const draftState = load('src/components/settings/connectors/useMessagingDraftState.ts', { react: hooks.hooks })
const { LiveMessagingSource } = load('src/components/settings/connectors/LiveMessagingSource.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../lib/brand': { BrandIcon: 'brand' }, '../../ui': { Button: 'button', Field: 'field', Input: 'input' },
  './messaging-connection-state': connectionState, './useMessagingDraftState': draftState,
})
const channels = [{ id: 'C1', name: 'general' }, { id: 'C2', name: 'random', detail: 'Off-topic' }]
const value = { id: 'slack-fixture', label: 'Workspace', token: 'fixture-token', channels: '', enabled: false, lastSyncAt: null }
const props = { brand: 'slack', value, edit() {}, save: async () => {}, verify: async () => ({ ok: true }), listChannels: async () => channels, sync: async () => '', remove: async () => {} }
const render = () => { const tree = hooks.render(() => LiveMessagingSource(props)); hooks.flush(); return tree }
const button = (label: string) => { const node = find(render(), (entry) => entry.type === 'button' && text(entry) === label); assert.ok(node, `${label} is rendered`); return node }
button('Save and verify token').props.onClick()
await settle()
const choose = button('Choose channels')
choose.props.onClick()
await settle()
const listed = (tree: any) => nodes(tree).filter((node) => node.type === 'input' && node.props.type === 'checkbox').length
const filterTo = (query: string) => {
  const input = find(render(), (node) => node.type === 'input' && node.props['aria-label'] === 'Filter Slack channels')
  assert.ok(input, 'the channel filter is rendered')
  input.props.onChange({ target: { value: query } })
  return render()
}
assert.equal(listed(filterTo('')), 2)
let tree = filterTo('#gen')
assert.equal(listed(tree), 1, 'A filter typed as "#gen" finds the channel shown as "#general"')
assert.match(text(tree), /general C1/); assert.doesNotMatch(text(tree), /random/)
assert.doesNotMatch(text(tree), /No channels match this filter/)
assert.equal(listed(filterTo(' random ')), 1, 'Spaces around the filter are ignored')
tree = filterTo('#missing')
assert.equal(listed(tree), 0)
assert.match(text(tree), /No channels match this filter/)
console.log('PASS the channel filter matches channels as they are displayed, with a leading # and spaces ignored')
