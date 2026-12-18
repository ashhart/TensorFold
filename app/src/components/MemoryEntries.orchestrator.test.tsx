import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from './reading/reading-test-harness'

const calls: string[] = []
const holds: (() => void)[] = []
let holdNext = ''
const held = async (name: string) => { calls.push(name); if (holdNext === name) { holdNext = ''; await new Promise<void>((resolve) => holds.push(resolve)) } }
const fact = { id: 'fact-one', projectId: 'project-one', text: 'Use the shared build cache', kind: 'convention', confidence: 'high', privacyScope: 'project', sourceType: 'manual', createdAt: 1, updatedAt: 1, revision: 1, stateRevision: 1, trashedAt: null }
const candidate = { id: 'candidate-one', projectId: 'project-one', text: 'Prefer the release build', kind: 'convention', confidence: 'medium' }
let candidates: (typeof candidate)[] = []
const api = {
  platform: 'darwin',
  getProjectMemory: async () => { await held('read'); return [fact] },
  getProjectMemoryTrash: async () => { calls.push('trash-read'); return [] },
  getProjectMemoryCandidates: async () => { calls.push('candidate-read'); return candidates },
  memoryCandidateDiff: async (id: string) => { calls.push(`preview:${id}`); return { candidateId: id, action: 'create', changes: [] } },
  trashProjectMemory: async () => { await held('trash'); return fact },
}
const state = { settings: { uiPreferences: { locale: 'en' } }, projects: [{ id: 'project-one', name: 'Project one', executionTarget: 'local' }] }
const useStore = Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state })
const buttons = (tree: unknown) => nodes(tree).filter((node) => node.type === 'button')
const button = (tree: unknown, label: string) => { const node = find(tree, (item) => item.type === 'button' && text(item).includes(label)); assert.ok(node, label); return node }
const moveTo = (target: string) => { state.projects[0].executionTarget = target }

function mount(target: string) {
  moveTo(target); calls.length = 0
  const hooks = harness()
  const { MemoryEntries } = load('src/components/MemoryEntries.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../lib/store': { useStore }, '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' },
  })
  const view = () => hooks.render(() => MemoryEntries({ projectId: 'project-one' }))
  const render = async () => { view(); hooks.flush(); await settle(); return view() }
  return { hooks, view, render }
}

let panel = mount('orchestrator')
let tree = await panel.render()
assert.deepEqual([...calls], [], 'An Orchestrator project does not ask the local host for memory it always refuses')
assert.match(text(tree), /owning host/, 'the panel says where this memory is managed')
assert.equal(buttons(tree).length, 0, 'no memory action is offered for an Orchestrator project')
moveTo('local')
tree = await panel.render()
assert.equal(calls.filter((call) => call === 'read').length, 1, 'switching the project to this Mac loads its memory')
assert.match(text(tree), /Use the shared build cache/)
assert.equal(button(tree, 'Add memory').props.disabled, false)
moveTo('orchestrator')
tree = await panel.render()
assert.equal(buttons(tree).length, 0, 'Moving a loaded project to an Orchestrator withdraws the memory actions the host would refuse')
panel.hooks.cleanup()

panel = mount('local')
tree = await panel.render()
holdNext = 'trash'
button(tree, 'Move to Trash').props.onClick()
await settle()
assert.equal(holds.length, 1, 'the local Move to Trash is still waiting for the host')
moveTo('orchestrator')
tree = await panel.render()
calls.length = 0
holds.shift()!()
await settle()
tree = panel.view()
assert.deepEqual([...calls], [], 'A local action that finishes after the move to an Orchestrator starts no new local memory reads')
assert.match(text(tree), /owning host/)
assert.doesNotMatch(text(tree), /Moved to Trash/)
moveTo('local')
tree = await panel.render()
assert.deepEqual(calls, ['read', 'trash-read', 'candidate-read'], 'moving back to this Mac loads the memory afresh')
assert.match(text(tree), /Use the shared build cache/)
assert.doesNotMatch(text(tree), /Moved to Trash/, 'the earlier location\'s completion notice is not revived')
assert.equal(button(tree, 'Move to Trash').props.disabled, false, 'the earlier location\'s pending action does not block this one')
panel.hooks.cleanup()

candidates = [candidate]
holdNext = 'read'
panel = mount('local')
panel.view(); panel.hooks.flush(); await settle()
assert.equal(holds.length, 1, 'the first local memory read is still waiting for the host')
moveTo('orchestrator')
tree = await panel.render()
holds.shift()!()
await settle()
tree = panel.view()
assert.equal(calls.filter((call) => call.startsWith('preview:')).length, 0, 'A local read that finishes after the move to an Orchestrator requests no candidate previews')
assert.match(text(tree), /owning host/)
moveTo('local')
tree = await panel.render()
assert.deepEqual(calls.filter((call) => call.startsWith('preview:')), ['preview:candidate-one'], 'moving back previews the candidates once')
assert.match(text(tree), /Prefer the release build/)
panel.hooks.cleanup()
console.log('Project memory is managed only for projects that run on this host, and local work stops when a project moves')
