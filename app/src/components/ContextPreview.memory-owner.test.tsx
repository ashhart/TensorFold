import assert from 'node:assert/strict'
import * as memoryPolicy from '../../shared/thread-memory-policy'
import { find, harness, jsx, load, nodes, settle, text } from './reading/reading-test-harness'

type Deferred = { promise: Promise<any>; resolve(value: unknown): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: (value: unknown) => void, reject!: (error: unknown) => void
  const promise = new Promise<any>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const entry = (id: string, value: string) => ({ id, text: value, kind: 'fact', createdAt: 1, updatedAt: 1 })
const candidate = (id: string, value: string) => ({ id, text: value, kind: 'fact', sourceType: 'compaction', reason: '' })

function mount() {
  const hooks = harness()
  const reads: { kind: 'entries' | 'candidates'; projectId: string; result: Deferred }[] = [], decisions: { id: string; approve: boolean; result: Deferred }[] = []
  const read = (kind: 'entries' | 'candidates') => (projectId: string) => { const result = deferred(); reads.push({ kind, projectId, result }); return result.promise }
  const decide = (approve: boolean) => (id: string) => { const result = deferred(); decisions.push({ id, approve, result }); return result.promise }
  const api = {
    getProjectMemory: read('entries'), getProjectMemoryCandidates: read('candidates'),
    approveProjectMemoryCandidate: decide(true), rejectProjectMemoryCandidate: decide(false),
    getSkills: async () => [], getCommands: async () => [], resolveInstructions: async () => { throw new Error('Not used by this fixture') },
  }
  const state = {
    settings: { providers: [{ id: 'provider-local', name: 'Local fixture', kind: 'local' }], uiPreferences: { locale: 'en' } },
    projects: [{ id: 'project-a', name: 'Project A', cwd: '/workspace/a' }, { id: 'project-b', name: 'Project B', cwd: '/workspace/b' }],
  }
  const { ContextPreviewSection } = load('src/components/ContextPreview.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/store': { useStore: Object.assign((select: (input: typeof state) => unknown) => select(state), { getState: () => state }) },
    '../../shared/thread-memory-policy': memoryPolicy, '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' },
    '../lib/provider-accounts': { resolveProviderModel: () => null },
    '../lib/context-preview': { resolveThreadInstructionPreview: async () => ({ graph: null, unavailableReason: null }) },
    '../lib/thread-workspace': { effectiveThreadCwd: (_thread: unknown, project: { cwd?: string } | null) => project?.cwd ?? '' },
  })
  let thread: any = { id: 'thread-a', kind: 'task', projectId: 'project-a', providerId: 'provider-local', model: null, cwd: '', timeline: [], compactions: [], memoryPolicy: { useExisting: true, contribute: true } }
  const render = (flush = true) => { const tree = hooks.render(() => ContextPreviewSection({ thread })); if (flush) hooks.flush(); return tree }
  const pending = (kind: 'entries' | 'candidates', projectId: string) => reads.filter((item) => item.kind === kind && item.projectId === projectId)
  const resolve = async (projectId: string, entries: unknown[], candidates: unknown[]) => {
    pending('entries', projectId).at(-1)!.result.resolve(entries); pending('candidates', projectId).at(-1)!.result.resolve(candidates); await settle()
  }
  const hasKey = (node: any, key: string) => node.key === key || node.key === `.$${key}` || String(node.key ?? '').endsWith(`:$${key}`)
  const button = (tree: any, label: string, id: string) => find(find(tree, (node) => node.type === 'div' && hasKey(node, id)), (node) => node.type === 'button' && text(node) === label)
  const memoryBucket = (tree: any) => find(tree, (node) => node.type === 'div' && hasKey(node, 'memory'))
  const memoryCount = (tree: any) => text(find(memoryBucket(tree), (node) => node.type === 'span' && /font-mono/.test(node.props.className ?? '')))
  const moveTo = (projectId: string) => { thread = { ...thread, projectId } }
  return { hooks, reads, decisions, render, pending, resolve, button, memoryCount, moveTo }
}
const visible = (tree: any, value: string) => text(tree).includes(value)
const actions = (tree: any) => nodes(tree).filter((node) => node.type === 'button' && ['Approve', 'Reject'].includes(text(node)))

const moved = mount()
moved.render()
await moved.resolve('project-a', [entry('entry-a', 'Typed memory A')], [candidate('candidate-a', 'Memory proposal A')])
let tree = moved.render()
assert.ok(visible(tree, 'Memory proposal A'))
assert.ok(moved.button(tree, 'Approve', 'candidate-a') && moved.button(tree, 'Reject', 'candidate-a'))
assert.equal(moved.memoryCount(tree), '1')
moved.moveTo('project-b')
tree = moved.render(false)
assert.equal(visible(tree, 'Memory proposal A'), false, 'Old project candidates disappear in the first render after reassignment')
assert.deepEqual(actions(tree), [], 'No action can target the previous project candidate')
assert.equal(moved.memoryCount(tree), '0', 'The memory bucket drops the previous project entry count before effects')
moved.hooks.flush(); await settle(); tree = moved.render()
assert.equal(moved.pending('entries', 'project-b').length, 1)
assert.equal(moved.pending('candidates', 'project-b').length, 1)
assert.equal(visible(tree, 'Memory proposal A'), false, 'Old memory stays hidden while the new project reads are pending')
assert.equal(moved.memoryCount(tree), '0')
await moved.resolve('project-b', [entry('entry-b1', 'Typed memory B1'), entry('entry-b2', 'Typed memory B2')], [candidate('candidate-b', 'Memory proposal B')])
tree = moved.render()
assert.ok(visible(tree, 'Memory proposal B'))
assert.equal(visible(tree, 'Memory proposal A'), false)
assert.equal(moved.memoryCount(tree), '2')
moved.hooks.cleanup()

const approving = mount()
approving.render()
await approving.resolve('project-a', [entry('entry-a', 'Typed memory A')], [candidate('candidate-a', 'Memory proposal A')])
approving.button(approving.render(), 'Approve', 'candidate-a').props.onClick()
approving.moveTo('project-b'); approving.render(); await settle()
await approving.resolve('project-b', [entry('entry-b', 'Typed memory B')], [candidate('candidate-b', 'Memory proposal B')])
approving.decisions[0].result.resolve(entry('entry-a2', 'Approved A')); await settle()
for (const late of approving.pending('candidates', 'project-a').slice(1)) late.result.resolve([candidate('candidate-a', 'Memory proposal A')])
await settle(); tree = approving.render()
assert.ok(visible(tree, 'Memory proposal B'), 'A late approval for the old project cannot replace current candidates')
assert.equal(visible(tree, 'Memory proposal A'), false)
approving.button(tree, 'Approve', 'candidate-b').props.onClick()
assert.deepEqual(approving.decisions.map(({ id, approve }) => [id, approve]), [['candidate-a', true], ['candidate-b', true]])
approving.decisions[1].result.resolve(entry('entry-b2', 'Approved B')); await settle()
assert.equal(approving.pending('candidates', 'project-b').length, 2, 'A current approval still reloads its own project candidates')
approving.pending('candidates', 'project-b')[1].result.resolve([]); await settle()
assert.equal(visible(approving.render(), 'Memory proposal B'), false)
approving.hooks.cleanup()

const failed = mount()
failed.render()
await failed.resolve('project-a', [entry('entry-a', 'Typed memory A')], [candidate('candidate-a', 'Memory proposal A')])
failed.moveTo('project-b'); failed.render(); await settle()
failed.pending('entries', 'project-b')[0].result.reject(new Error('Synthetic memory read failure'))
failed.pending('candidates', 'project-b')[0].result.reject(new Error('Synthetic candidate read failure'))
await settle(); tree = failed.render()
assert.equal(visible(tree, 'Memory proposal A'), false, 'Failed reads for the new project never reveal the old memory')
assert.deepEqual(actions(tree), [])
assert.equal(failed.memoryCount(tree), '0')
failed.hooks.cleanup()

const unmounted = mount()
unmounted.render()
await unmounted.resolve('project-a', [], [candidate('candidate-a', 'Memory proposal A')])
unmounted.button(unmounted.render(), 'Reject', 'candidate-a').props.onClick()
unmounted.decisions[0].result.resolve(candidate('candidate-a', 'Memory proposal A')); await settle()
const reload = unmounted.pending('candidates', 'project-a')[1]
assert.ok(reload, 'A current rejection reloads candidates')
unmounted.hooks.cleanup()
reload.result.resolve([candidate('candidate-late', 'Late proposal')]); await settle()
assert.equal(visible(unmounted.render(false), 'Late proposal'), false, 'A candidate reload finishing after cleanup publishes nothing')
console.log('Project memory previews belong to the current project visit; old reads and reloads never publish')
