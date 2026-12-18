import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'

const exportSource = { id: 'slack_export', label: 'Team export', path: '/synthetic/slack-export', kind: 'export', enabled: true, createdAt: 1, updatedAt: 1, lastSyncAt: null, lastError: null }
let outcome: () => Promise<unknown> = async () => ({ sources: [] })
const api = { syncSlack: (id: string) => { assert.equal(id, exportSource.id); return outcome() } }
const hooks = harness()
const { SlackConnector } = load('src/components/settings/connectors/SlackConnector.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../lib/ipc': { api }, '../../../lib/format': { shortPath: (value: string) => value },
  '../../ui': { Button: 'button', Input: 'input', Toggle: 'toggle' }, '../shared': { Section: 'section' },
  './LiveMessagingSource': { LiveMessagingSource: 'live' }, './MessagingSetupGuide': { MessagingSetupGuide: 'guide' },
})
const ctx = { draft: { slack: { sources: [exportSource] } }, setDraft: () => {}, save: async () => {}, persistedSettings: null, slackBusy: '' }
const render = () => { const tree = hooks.render(() => SlackConnector({ ctx })); hooks.flush(); return tree }
const alert = (tree: unknown) => find(tree, (node) => node.props?.role === 'alert')
async function read(result: () => Promise<unknown>) {
  outcome = result
  find(render(), (node) => node.type === 'button' && text(node) === 'Read export').props.onClick(); await settle()
  return render()
}
let tree = await read(async () => ({ sources: [{ ...exportSource, lastError: 'ENOENT: no such file or directory' }], messages: 0 }))
assert.match(text(alert(tree)), /export action failed/, 'A Slack export read the host reports as failed is not silent')
tree = await read(async () => ({ sources: [{ ...exportSource, lastSyncAt: 2 }], messages: 4 }))
assert.equal(alert(tree), undefined, 'a successful read clears the alert')
tree = await read(async () => { throw new Error('Slack source not found.') })
assert.match(text(alert(tree)), /export action failed/)
console.log('PASS a failed Slack export read shows its alert instead of looking like a successful read')
