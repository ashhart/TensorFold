import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

let available = false
const client = {
  workspaceBackupList: async () => { if (!available) throw new Error('Workspace backup is unavailable for this window'); return { available: true, conversations: [], projects: [], bots: [] } },
  workspaceBackupCancel: async () => {},
}
const mount = () => {
  const hooks = harness()
  const { WorkspaceBackupPanel } = load('src/components/workspace-backup/WorkspaceBackupPanel.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api: client }, '../ui': { Button: 'button', Input: 'input' },
  })
  return async () => { hooks.render(() => WorkspaceBackupPanel({ client })); hooks.flush(); await settle(); return hooks.render(() => WorkspaceBackupPanel({ client })) }
}
const button = (tree: unknown, label: string) => find(tree, (node) => node.type === 'button' && text(node) === label)
const status = (tree: unknown) => find(tree, (node) => node.props?.role === 'status' && /Checking workspace backup access/.test(text(node)))
const alert = (tree: unknown) => text(find(tree, (node) => node.props?.role === 'alert'))
let render = mount()
let tree = await render()
assert.equal(alert(tree), 'Workspace backup is unavailable for this window', 'the failed access check is reported')
assert.equal(status(tree), undefined)
for (const label of ['Restore backup', 'Create backup']) {
  button(tree, label).props.onClick()
  tree = await render()
  assert.equal(status(tree), undefined, `${label} after a failed check does not claim the check is still running`)
  assert.equal(alert(tree), 'Workspace backup is unavailable for this window', `${label} keeps the failed check visible`)
}
available = true
render = mount()
tree = await render()
assert.equal(alert(tree), '')
assert.ok(button(tree, 'Preview selected backup'), 'a loaded inventory still offers the backup preview')
button(tree, 'Restore backup').props.onClick()
tree = await render()
assert.ok(button(tree, 'Choose backup and preview'), 'switching mode after a successful check still works')
console.log('PASS a failed backup access check stays visible instead of turning into an endless Checking message')
