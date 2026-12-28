import assert from 'node:assert/strict'
import * as browserPreview from '../lib/browser-preview'
import { find, harness, jsx, load } from './reading/reading-test-harness'

// A loopback URL from thread text only fills the address bar; the page loads after the user presses Go or Load.
const state = { view: { name: 'thread', id: 't1' }, threads: [{ id: 't1', cwd: '/synthetic/app', updatedAt: 1, timeline: [{ id: 'a1', kind: 'assistant', text: 'open http://localhost:3000/admin/reset?confirm=1' }] }] }
const hooks = harness()
const { Preview } = load('src/components/Preview.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../lib/icons': { Icon: 'icon' }, '../lib/ipc': { api: {} },
  '../lib/store': { useStore: (select: (input: typeof state) => unknown) => select(state) }, '../lib/browser-preview': browserPreview,
  '../lib/artifact-preview': { formatSpeedNumber: () => null, latestPreviewableArtifactFromTimeline: () => null },
  './reading/ArtifactPreviewModal': { ArtifactPreviewModal: 'preview-modal' },
})
const render = () => { const tree = hooks.render(() => Preview({ onClose() {} })); hooks.flush(); return tree }
const address = (tree: unknown) => find(tree, (node) => node.type === 'input' && node.props.placeholder === 'http://localhost:5173')
const frame = (tree: unknown) => find(tree, (node) => node.type === 'iframe')
const go = (tree: unknown) => find(tree, (node) => node.type === 'button' && node.props.title === 'Go / reload')

let tree = render()
assert.equal(address(tree).props.value, 'http://localhost:3000/admin/reset?confirm=1', 'the thread URL is offered in the address bar')
assert.equal(frame(tree), undefined, 'no local page is requested before the user acts')
const idle = find(tree, (node) => node.props?.['data-testid'] === 'preview-idle')
assert.ok(idle && find(idle, (node) => node.type === 'button' && node.props.onClick), 'an idle placeholder offers an explicit Load button')
tree = render()
assert.equal(frame(tree), undefined, 'a re-render still does not auto-load')
go(tree).props.onClick()
tree = render()
assert.equal(frame(tree)?.props.src, 'http://localhost:3000/admin/reset?confirm=1', 'Go loads the reviewed URL')
console.log('PASS loopback URLs from thread text need an explicit Go before the preview loads them')
