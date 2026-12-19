import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const hook = harness()
const pending: { paths: string[]; resolve: (files: unknown[]) => void; reject: (error: Error) => void }[] = []
const api = { gitDiff: (_cwd: string, paths: string[]) => new Promise<unknown[]>((resolve, reject) => { pending.push({ paths, resolve, reject }) }) }
const state = { projects: [] }
const ReviewChangesModal = () => null
const { EditedFilesCard } = load('src/components/turn/EditedFilesCard.tsx', {
  react: hook.hooks, 'react/jsx-runtime': jsx, '../../lib/store': { useStore: Object.assign((select: (value: typeof state) => unknown) => select(state), { getState: () => state }) },
  '../../lib/ipc': { api }, '../../lib/icons': { Icon: () => null }, '../../lib/fileicon': { FileGlyph: () => null }, '../../lib/format': { basename: (value: string) => value.split('/').at(-1) },
  '../../lib/turn-blocks': { editTotals: (edits: unknown[]) => ({ files: edits.length, additions: 2, deletions: 1 }) },
  '../../lib/thread-workspace': { effectiveThreadCwd: () => '/workspace', effectiveThreadWorkspace: () => null, threadUsesLocalWorkspaceTools: () => true },
  '../thread-panel/ReviewChangesModal': { ReviewChangesModal },
})
const edits = [{ path: 'src/a.ts', counted: false }, { path: 'src/b.ts', counted: false }]
const render = () => hook.render(() => EditedFilesCard({ thread: { id: 'chat' }, turn: { index: 0, edits }, canUndo: false, onChanged() {} }))
const modal = () => find(render(), (node) => node.type === ReviewChangesModal)
const reviewButton = () => find(render(), (node) => node.type === 'button' && text(node) === 'Review')
const fileRow = (path: string) => find(render(), (node) => node.type === 'button' && node.props.title === `Review ${path}`)
const diff = (path: string) => ({ path, status: 'modified', additions: 1, deletions: 0, patch: '' })

assert.ok(reviewButton(), 'The card offers Review')
reviewButton().props.onClick()
assert.equal(modal()?.props.loading, true, 'Review opens the modal while the diff loads')
modal().props.onClose()
assert.equal(modal(), undefined, 'Close hides the loading modal')
pending[0].resolve([diff('src/a.ts'), diff('src/b.ts')])
await settle()
assert.equal(modal(), undefined, 'A diff that arrives after Close does not reopen the modal')

reviewButton().props.onClick()
modal().props.onClose()
pending[1].reject(new Error('git is busy'))
await settle()
assert.equal(modal(), undefined, 'A failure that arrives after Close does not reopen the modal')

reviewButton().props.onClick()
modal().props.onClose()
fileRow('src/b.ts').props.onClick()
pending[3].resolve([diff('src/b.ts')])
await settle()
assert.equal(modal()?.props.activePath, 'src/b.ts', 'The newer review shows its own file')
pending[2].resolve([diff('src/a.ts'), diff('src/b.ts')])
await settle()
assert.equal(modal()?.props.activePath, 'src/b.ts', 'An older review that finishes later does not replace the newer one')
assert.equal(modal()?.props.files.length, 1)

modal().props.onClose()
reviewButton().props.onClick()
pending[4].resolve([diff('src/a.ts')])
await settle()
assert.deepEqual([modal()?.props.loading, modal()?.props.activePath, modal()?.props.error], [false, 'src/a.ts', null], 'An uninterrupted review still loads')
modal().props.onPick('src/b.ts')
assert.equal(modal()?.props.activePath, 'src/b.ts', 'Picking another file still works')
console.log('Closing Review while its diff loads keeps the modal closed, and a stale diff never replaces a newer one.')
