import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

type Deferred = { promise: Promise<any>; resolve(value: unknown): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: (value: unknown) => void, reject!: (error: unknown) => void
  const promise = new Promise<any>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const fresh = (cwd: string) => ({ cwd, exists: false, insideWorkTree: false, topLevel: null, branch: null, hasCommits: false })
const ready = (cwd: string) => ({ cwd, exists: true, insideWorkTree: true, topLevel: cwd, branch: 'main', hasCommits: true })

function mount() {
  const hooks = harness(), inits: { cwd: string; result: Deferred }[] = [], created: unknown[] = []
  let picked = ''
  const state: any = {
    newProjectOpen: true, newProjectIntent: 1, closeNewProject() {}, newProject: async (input: unknown) => { created.push(input) },
    projects: [], settings: { providers: [], remoteOrchestrators: [] }, saveSettings: async () => {},
  }
  const useStore = Object.assign((select: (value: any) => unknown) => select(state), { getState: () => state })
  const api = {
    pickDirectory: async () => picked,
    inspectGitRepository: async (cwd: string) => fresh(cwd),
    initGitRepository: (cwd: string) => { const result = deferred(); inits.push({ cwd, result }); return result.promise },
  }
  const { NewProjectModal } = load('src/components/NewProjectModal.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/store': { useStore }, '../lib/execution-target': { resolveExecutionTarget: () => ({ hostId: null }) }, '../lib/ipc': { api },
    '../lib/format': { shortPath: (path: string) => path }, '../lib/icons': { Icon: 'icon' },
    './ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Segmented: 'ui-segmented' },
    '../lib/project-tags': { TAG_COLORS: [], TAG_PRESETS: [], addTag: (tags: string[]) => tags, collectTags: () => [], normalizeTag: (tag: string) => tag, tagTone: () => '', toggleTag: (tags: string[]) => tags },
  })
  const render = () => { const tree = hooks.render(() => NewProjectModal()); hooks.flush(); return tree }
  const button = (icon: string) => find(render(), (node) => node.type === 'ui-button' && node.props.icon === icon)
  const status = () => text(find(render(), (node) => node.type === 'div' && /^Git (setup needed|ready)$|^Checking Git/.test(text(node)) && node.props.className?.includes('font-medium')))
  const choose = async (folder: string) => { picked = folder; await button('folder').props.onClick(); render(); await settle(); render() }
  const name = (value: string) => { find(render(), (node) => node.type === 'ui-input' && node.props.autoFocus).props.onChange({ target: { value } }); render() }
  const create = async () => { await button('plus').props.onClick(); render(); await settle() }
  return { hooks, inits, created, render, button, status, choose, name, create }
}

const moved = mount()
moved.render(); await moved.choose('/work/a')
assert.equal(moved.status(), 'Git setup needed')
moved.button('branch').props.onClick(); moved.render()
assert.deepEqual(moved.inits.map((entry) => entry.cwd), ['/work/a'])
await moved.choose('/work/b')
assert.equal(moved.status(), 'Git setup needed', 'Folder B is checked on its own')
moved.inits[0].result.resolve(ready('/work/a')); await settle()
assert.equal(moved.status(), 'Git setup needed', 'Initializing folder A does not mark folder B as ready')
assert.ok(moved.button('branch'), 'Folder B still offers Initialize Git')
moved.name('Project B')
await moved.create()
assert.deepEqual(moved.created, [], 'Folder B cannot be created as if it had Git')
assert.match(text(moved.render()), /Initialize Git first, or choose Not now/)
moved.hooks.cleanup()

const failed = mount()
failed.render(); await failed.choose('/work/a')
failed.button('branch').props.onClick(); failed.render()
await failed.choose('/work/b')
failed.inits[0].result.reject(new Error('Synthetic init failure for A')); await settle()
assert.doesNotMatch(text(failed.render()), /Synthetic init failure for A/, 'A failure for folder A is not shown under folder B')
failed.hooks.cleanup()

const current = mount()
current.render(); await current.choose('/work/a')
current.button('branch').props.onClick(); current.render()
current.inits[0].result.resolve(ready('/work/a')); await settle()
assert.equal(current.status(), 'Git ready', 'Initializing the folder on screen still marks it ready')
current.name('Project A')
await current.create()
assert.equal(current.created.length, 1, 'The initialized folder can be created')
current.hooks.cleanup()

const currentError = mount()
currentError.render(); await currentError.choose('/work/a')
currentError.button('branch').props.onClick(); currentError.render()
currentError.inits[0].result.reject(new Error('Synthetic init failure')); await settle()
assert.match(text(currentError.render()), /Synthetic init failure/, 'A failure for the folder on screen is still shown')
currentError.hooks.cleanup()
console.log('A Git setup result only applies to the folder it was started for')
