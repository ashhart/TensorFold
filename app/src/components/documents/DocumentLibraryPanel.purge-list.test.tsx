import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

type Deferred = { resolve: (value: any) => void; reject: (error: unknown) => void }
const indexed = { indexedAt: 1, sources: [{ id: 'notes', label: 'Notes', enabled: true }], files: [
  { id: 'one', sourceId: 'notes', relativePath: 'one.md', status: 'ready' }, { id: 'two', sourceId: 'notes', relativePath: 'two.md', status: 'ready' },
] }
const cleared = { indexedAt: null, sources: [{ id: 'notes', label: 'Notes', enabled: true }], files: [] }

function mount() {
  let refreshKey = 'library'
  const hooks = harness()
  hooks.hooks.useCallback = (callback: unknown, deps: unknown[]) => {
    const slot = hooks.hooks.useRef(null)
    if (!slot.current || deps.some((value, index) => value !== slot.current.deps[index])) slot.current = { deps, callback }
    return slot.current.callback
  }
  const lists: Deferred[] = [], purges: Deferred[] = []
  const wait = (queue: Deferred[]) => new Promise((resolve, reject) => { queue.push({ resolve, reject }) })
  const client = { documentLibraryList: () => wait(lists), documentLibraryPurge: () => wait(purges) }
  const { DocumentLibraryPanel } = load('src/components/documents/DocumentLibraryPanel.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api: client },
    './DocumentProcessingPanel': { DocumentProcessingPanel: 'processing-panel' }, './DocumentSourceViewer': { DocumentSourceViewer: 'source-viewer' },
    './DocumentEvidence': { documentLocationLabel: () => '' }, '../ui': { Button: 'ui-button', Input: 'ui-input' },
  })
  const render = () => { const tree = hooks.render(() => DocumentLibraryPanel({ refreshKey, onRetry() {}, client })); hooks.flush(); return tree }
  const button = (label: RegExp) => find(render(), (node) => node.type === 'ui-button' && label.test(text(node)))
  const answer = async (queue: Deferred[], value: unknown, fail = false) => { const next = queue.shift()!; if (fail) next.reject(value); else next.resolve(value); await settle() }
  const processed = () => find(render(), (node) => node.type === 'processing-panel').props.onChanged()
  return { hooks, lists, purges, render, button, answer, processed, changeKey: () => { refreshKey += '-next'; render() }, shown: () => text(render()) }
}

const late = mount()
late.render()
await late.answer(late.lists, indexed)
assert.match(late.shown(), /2 ready/)
late.button(/Refresh file states/).props.onClick()
assert.match(late.shown(), /Checking indexed files/)
late.button(/Clear library index/).props.onClick()
await late.answer(late.purges, cleared)
await late.answer(late.lists, indexed)
assert.match(late.shown(), /0 ready/, 'A list read before the purge does not restore the cleared files')
assert.doesNotMatch(late.shown(), /one\.md|two\.md/)
assert.doesNotMatch(late.shown(), /Checking indexed files/, 'The superseded list no longer shows as loading')
assert.equal(late.button(/Refresh file states/).props.disabled, false)
late.hooks.cleanup()

const early = mount()
early.render()
await early.answer(early.lists, indexed)
early.button(/Refresh file states/).props.onClick()
early.button(/Clear library index/).props.onClick()
await early.answer(early.lists, indexed)
await early.answer(early.purges, cleared)
assert.match(early.shown(), /0 ready/, 'A list that lands before the purge is still replaced by it')
early.hooks.cleanup()

const newer = mount()
newer.render()
await newer.answer(newer.lists, indexed)
newer.button(/Clear library index/).props.onClick()
assert.equal(newer.button(/Refresh file states/).props.disabled, true)
newer.processed()
await newer.answer(newer.purges, cleared)
await newer.answer(newer.lists, { ...indexed, files: [indexed.files[1]] })
assert.match(newer.shown(), /1 ready/, 'A list requested by processing after the purge started is still shown')
newer.hooks.cleanup()

for (const refreshFirst of [true, false]) {
  const refresh = mount()
  refresh.render()
  await refresh.answer(refresh.lists, indexed)
  refresh.button(/Clear library index/).props.onClick()
  refresh.processed()
  const rejectList = () => refresh.answer(refresh.lists, new Error('Synthetic list failure'), true)
  if (refreshFirst) await rejectList()
  await refresh.answer(refresh.purges, cleared)
  if (!refreshFirst) await rejectList()
  assert.match(refresh.shown(), /0 ready/, 'A failed newer refresh cannot suppress a successful purge')
  assert.doesNotMatch(refresh.shown(), /one\.md|two\.md|Checking indexed files/)
  assert.match(refresh.shown(), /Synthetic list failure/, 'The refresh error stays visible')
  assert.equal(refresh.button(/Refresh file states/).props.disabled, false)
  assert.equal(refresh.button(/Clear library index/).props.disabled, false)
  assert.equal(refresh.render().props['aria-busy'], false)
  refresh.hooks.cleanup()
}

const successful = mount()
successful.render()
await successful.answer(successful.lists, indexed)
successful.button(/Clear library index/).props.onClick()
successful.processed()
await successful.answer(successful.lists, { ...indexed, files: [indexed.files[1]] })
await successful.answer(successful.purges, cleared)
assert.match(successful.shown(), /1 ready/, 'A newer successful read is preserved even when the purge replies last')
assert.doesNotMatch(successful.shown(), /one\.md/)
successful.hooks.cleanup()

const changed = mount()
changed.render()
await changed.answer(changed.lists, indexed)
changed.button(/Clear library index/).props.onClick()
changed.changeKey()
await changed.answer(changed.lists, new Error('Synthetic new-view failure'), true)
await changed.answer(changed.purges, cleared)
assert.match(changed.shown(), /2 ready/, 'A purge from a retired view cannot replace the current snapshot')
assert.match(changed.shown(), /Synthetic new-view failure/)
assert.equal(changed.button(/Clear library index/).props.disabled, false, 'Changing views releases purge state')
assert.equal(changed.render().props['aria-busy'], false)
changed.hooks.cleanup()

const failed = mount()
failed.render()
await failed.answer(failed.lists, indexed)
failed.button(/Refresh file states/).props.onClick()
failed.button(/Clear library index/).props.onClick()
await failed.answer(failed.purges, new Error('Synthetic purge failure'), true)
await failed.answer(failed.lists, indexed)
assert.match(failed.shown(), /Synthetic purge failure/, 'A failed purge is still reported')
failed.hooks.cleanup()
console.log('Clearing the document library is not undone by a list read before the purge')
