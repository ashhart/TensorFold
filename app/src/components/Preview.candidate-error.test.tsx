import assert from 'node:assert/strict'
import * as browserPreview from '../lib/browser-preview'
import { find, harness, jsx, load, text } from './reading/reading-test-harness'

const state = { view: { name: 'home' }, threads: [] }
const hooks = harness()
const { Preview } = load('src/components/Preview.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../lib/icons': { Icon: 'icon' }, '../lib/ipc': { api: {} },
  '../lib/store': { useStore: (select: (input: typeof state) => unknown) => select(state) }, '../lib/browser-preview': browserPreview,
  '../lib/artifact-preview': { formatSpeedNumber: () => null, latestPreviewableArtifactFromTimeline: () => null },
  './reading/ArtifactPreviewModal': { ArtifactPreviewModal: 'preview-modal' },
})
const render = () => { const tree = hooks.render(() => Preview({ onClose() {} })); hooks.flush(); return tree }
const address = (tree: unknown) => find(tree, (node) => node.type === 'input' && node.props.placeholder === 'http://localhost:5173')
const select = (tree: unknown) => find(tree, (node) => node.type === 'select')
const frame = (tree: unknown) => find(tree, (node) => node.type === 'iframe')
let tree = render()
address(tree).props.onChange({ target: { value: 'example.com' } })
tree = render()
address(tree).props.onKeyDown({ key: 'Enter' })
tree = render()
assert.match(text(tree), /Enter a loopback URL/, 'a URL outside the loopback preview ports is refused')
select(tree).props.onChange({ target: { value: 'http://localhost:3000/' } })
tree = render()
assert.equal(frame(tree)?.props.src, 'http://localhost:3000/', 'the chosen candidate is loaded')
assert.doesNotMatch(text(tree), /Enter a loopback URL/, 'Choosing a listed candidate clears the refusal of the typed URL')
frame(tree).props.onError()
tree = render()
assert.match(text(tree), /Preview failed to load this local URL/, 'a failed load is reported')
select(tree).props.onChange({ target: { value: 'http://localhost:5173/' } })
tree = render()
assert.doesNotMatch(text(tree), /Preview failed to load/, 'Choosing another candidate clears the failed-load error')
console.log('PASS choosing a preview candidate clears an error left by a typed URL or a failed load')
