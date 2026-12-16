import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

let failLoad = true
;(globalThis as any).document ??= { body: 'portal-root' }
const client = { documentLibraryList: async () => { if (failLoad) throw new Error('Library unavailable'); return { sources: [{ id: 'kept', label: 'Kept notes', enabled: true }] } } }
const hooks = harness()
const { CollectionPicker } = load('src/components/documents/CollectionPicker.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: unknown) => node },
  '../navigation/useAccessibleDialog': { useAccessibleDialog() {} }, '../../lib/ipc': { api: {} }, '../ui': { Button: 'button' },
})
const render = () => { const tree = hooks.render(() => CollectionPicker({ threadId: 'thread-1', sourceIds: ['kept', 'removed'], onChange() {}, client })); hooks.flush(); return tree }
const missing = /Some selected collections are no longer available/
const open = async () => {
  const trigger = find(render(), (node) => node.type === 'button' && node.props['aria-haspopup'] === 'dialog')
  assert.ok(trigger, 'the collection button is rendered')
  trigger.props.onClick()
  await settle()
  return render()
}
let tree = await open()
assert.ok(find(tree, (node) => node.props?.role === 'alert' && text(node).includes('Library unavailable')), 'the load error is shown')
assert.doesNotMatch(text(tree), missing, 'A failed load does not claim the chat\'s collections were removed')
const save = find(tree, (node) => node.type === 'button' && text(node) === 'Save collections')
assert.equal(save?.props.disabled, true, 'Save stays unavailable until the collections load')
find(tree, (node) => node.type === 'button' && text(node) === 'Cancel').props.onClick()
failLoad = false
tree = await open()
assert.match(text(tree), missing, 'A collection that is really gone is still reported after a successful load')
console.log('PASS a failed collection load shows its error without reporting the selected collections as removed')
