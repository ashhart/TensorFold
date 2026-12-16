import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'

type Deferred = { promise: Promise<any>; resolve(value: unknown): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: (value: unknown) => void, reject!: (error: unknown) => void
  const promise = new Promise<any>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const folder = (id: string) => ({ id, label: `Fixture ${id}`, path: `/workspace/models/${id}` })
const snapshot = (...ids: string[]) => ({ folders: ids.map(folder), models: [], warnings: [], includeHuggingFace: false, scanning: false, scannedAt: null, truncated: false, cancelled: false })

function mount() {
  const hooks = harness(), reads: Deferred[] = [], adds: Deferred[] = []
  let refreshes = 0
  const state = { threads: [], status: {} }
  const api = {
    platform: 'desktop',
    engineLibrary: () => { const read = deferred(); reads.push(read); return read.promise },
    engineAddLibraryFolder: () => { const add = deferred(); adds.push(add); return add.promise },
  }
  const { ModelFoldersSettings } = load('src/components/settings/ModelFoldersSettings.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api }, '../ui': { Button: 'ui-button', Toggle: 'ui-toggle' },
    '../../lib/engine': { ENGINE_PROVIDER_ID: 'engine', formatBytes: String, loadEngineModel: async () => { throw new Error('No model loads in this fixture') }, refreshEngine: async () => { refreshes++ }, useEngine: () => ({ snapshot: { status: { state: 'idle' } } }) },
    '../../lib/learning': { useLearning: () => ({ snapshot: null }), learningBusy: () => false },
    '../../lib/store': { useStore: (select: (input: typeof state) => unknown) => select(state) },
  })
  const render = () => { const tree = hooks.render(() => ModelFoldersSettings({})); hooks.flush(); return tree }
  const folders = () => nodes(render()).filter((node) => node.type === 'p' && /^Fixture folder-/.test(text(node))).map(text)
  const alert = () => find(render(), (node) => node.props?.role === 'alert')
  const addButton = () => find(render(), (node) => node.type === 'ui-button' && text(node) === 'Add folder')
  const add = () => { const pending = addButton().props.onClick(); render(); return pending }
  return { hooks, reads, adds, render, folders, alert, addButton, add, refreshes: () => refreshes }
}

const late = mount()
late.render()
late.add()
assert.equal(late.addButton().props.disabled, true)
late.adds[0].resolve(snapshot('folder-a', 'folder-b')); await settle()
assert.deepEqual(late.folders(), ['Fixture folder-a', 'Fixture folder-b'])
assert.equal(late.alert(), undefined)
assert.equal(late.addButton().props.disabled, false, 'Add folder is enabled again after the change')
assert.equal(late.refreshes(), 1)
late.reads[0].resolve(snapshot('folder-a')); await settle()
assert.deepEqual(late.folders(), ['Fixture folder-a', 'Fixture folder-b'], 'A late initial read cannot remove the added folder')
assert.equal(late.alert(), undefined)
assert.equal(late.reads.length, 1, 'A change that published a snapshot needs no extra read')
late.hooks.cleanup()

const lateError = mount()
lateError.render()
lateError.add()
lateError.adds[0].resolve(snapshot('folder-a', 'folder-b')); await settle()
lateError.reads[0].reject(new Error('Synthetic initial read failed')); await settle()
assert.equal(lateError.alert(), undefined, 'A late initial read error cannot appear after a completed change')
assert.deepEqual(lateError.folders(), ['Fixture folder-a', 'Fixture folder-b'])
lateError.hooks.cleanup()

const pending = mount()
pending.render()
pending.add()
pending.reads[0].resolve(snapshot('folder-a')); await settle()
assert.deepEqual(pending.folders(), [], 'An older read does not publish while a newer change is pending')
pending.adds[0].resolve(snapshot('folder-a', 'folder-b')); await settle()
assert.deepEqual(pending.folders(), ['Fixture folder-a', 'Fixture folder-b'])
pending.hooks.cleanup()

const cancelled = mount()
cancelled.render()
cancelled.add()
cancelled.adds[0].resolve(null); await settle()
assert.equal(cancelled.reads.length, 2, 'A change without a snapshot rereads a library that never loaded')
cancelled.reads[0].resolve(snapshot('folder-x')); cancelled.reads[1].resolve(snapshot('folder-a')); await settle()
assert.deepEqual(cancelled.folders(), ['Fixture folder-a'])
assert.equal(cancelled.addButton().props.disabled, false)
cancelled.hooks.cleanup()

const plain = mount()
plain.render()
plain.reads[0].resolve(snapshot('folder-a')); await settle()
assert.deepEqual(plain.folders(), ['Fixture folder-a'], 'An initial read without a change still renders')
plain.add()
plain.adds[0].reject(new Error('Synthetic folder failure')); await settle()
assert.match(text(plain.alert()), /Synthetic folder failure/, 'A current change still reports its error')
assert.equal(plain.addButton().props.disabled, false, 'A failed change releases busy state')
assert.deepEqual(plain.folders(), ['Fixture folder-a'])
assert.equal(plain.reads.length, 1)
plain.hooks.cleanup()

const unmounted = mount()
unmounted.render()
unmounted.hooks.cleanup()
unmounted.reads[0].resolve(snapshot('folder-a')); await settle()
assert.deepEqual(unmounted.folders(), [], 'A read finishing after cleanup publishes nothing')
console.log('Only the newest model-library read or folder change publishes its snapshot or error')
