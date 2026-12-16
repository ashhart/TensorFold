import assert from 'node:assert/strict'
import { find, harness, jsx, load, text } from '../reading/reading-test-harness'

const hooks = harness()
const used: { hostId: string; path: string }[] = []
let closes = 0
const host = { id: 'ssh-fixture', label: 'Fixture box', hostName: 'box.example.test', user: 'dev', lastRemoteDir: '/srv/' }
const { WorkspaceList } = load('src/components/composer/WorkspaceList.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../ui': { MenuItem: 'menu-item' }, '../../lib/icons': { Icon: 'icon' }, './SshStatusDot': { SshStatusDot: 'status-dot' },
})
const render = () => hooks.render(() => WorkspaceList({
  workspace: null, hosts: [host], statusMap: {}, onLocal() {}, onAddHost() {},
  onHost: (picked: typeof host, path: string) => { used.push({ hostId: picked.id, path }) }, close: () => { closes++ },
}))
const hostItem = () => {
  const item = find(render(), (node) => node.type === 'menu-item' && text(node).includes(host.label) && text(node).includes(host.hostName))
  assert.ok(item, 'The SSH host row is rendered')
  return item
}
const field = () => {
  const input = find(render(), (node) => node.type === 'input')
  assert.ok(input, 'The remote folder field is open')
  return input
}
const key = (name: string, composing: { isComposing?: boolean; keyCode?: number } = {}) => field().props.onKeyDown({ key: name, keyCode: composing.keyCode ?? 0, nativeEvent: { isComposing: composing.isComposing ?? false, keyCode: composing.keyCode ?? 0 } })

assert.equal(find(render(), (node) => node.type === 'input'), undefined, 'No folder field before a host is picked')
hostItem().props.onClick()
assert.equal(field().props.value, '/srv/', 'Picking a host offers its last remote folder')
field().props.onChange({ target: { value: '/srv/プロジ' } })
key('Enter', { isComposing: true })
assert.deepEqual(used, [], 'Enter that confirms an IME candidate does not connect with the half-typed folder')
assert.equal(closes, 0, 'The menu stays open while composing')
key('Enter', { keyCode: 229 })
assert.deepEqual(used, [], 'A 229 composition Enter does not connect')
assert.equal(closes, 0, 'The menu stays open after a 229 composition Enter')
assert.equal(field().props.value, '/srv/プロジ', 'The folder field keeps the composing text')

field().props.onChange({ target: { value: '/srv/プロジェクト ' } })
key('Enter')
assert.deepEqual(used, [{ hostId: host.id, path: '/srv/プロジェクト' }], 'Enter after composition connects with the finished folder')
assert.equal(closes, 1)
console.log('Remote folder entry waits for IME composition before connecting')
