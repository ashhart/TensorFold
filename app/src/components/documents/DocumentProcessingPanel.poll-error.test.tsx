import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

let tick: (() => void) | undefined
;(globalThis as any).setInterval = (callback: () => void) => { tick = callback; return 1 }
;(globalThis as any).clearInterval = () => {}
type Deferred = { resolve: (value: unknown) => void; reject: (error: Error) => void }
const polls: Deferred[] = [], actions: Deferred[] = []
const deferred = (list: Deferred[]) => new Promise((resolve, reject) => { list.push({ resolve, reject }) })
const snapshot = () => ({ running: true, paused: false, truncated: false, jobs: [{ id: 'a', relativePath: 'notes/a.md', state: 'processing' }] })
const client = { documentLibraryProcessing: () => deferred(polls), documentLibraryProcess: () => deferred(actions) }
const hooks = harness()
hooks.hooks.useCallback = (callback: unknown) => hooks.hooks.useRef(callback).current
const { DocumentProcessingPanel } = load('src/components/documents/DocumentProcessingPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../ui': { Button: 'button' },
})
const render = () => { const tree = hooks.render(() => DocumentProcessingPanel({ client, refreshKey: 'library', disabled: false, onChanged() {} })); hooks.flush(); return tree }
const alert = (tree: unknown) => text(find(tree, (node) => node.props?.role === 'alert'))
const finish = async (request: Deferred, outcome: string | null) => { if (outcome) request.reject(new Error(outcome)); else request.resolve(snapshot()); await settle(); return render() }
const poll = () => { assert.ok(tick, 'the running queue is polled'); tick(); return polls.at(-1)! }
const pause = () => { find(render(), (node) => node.type === 'button' && text(node) === 'Pause queue').props.onClick(); return actions.at(-1)! }
render()
assert.equal(alert(await finish(polls[0], null)), '', 'the first poll succeeds without an error')
assert.equal(alert(await finish(poll(), 'Processing status unavailable')), 'Processing status unavailable')
assert.equal(alert(await finish(poll(), null)), '', 'A later successful poll clears the error an earlier poll reported')
assert.equal(alert(await finish(pause(), 'Queue is busy')), 'Queue is busy')
assert.equal(alert(await finish(poll(), null)), 'Queue is busy', 'A failed queue action keeps its error after a successful poll')
let action = pause(), overlapping = poll()
await finish(overlapping, 'Processing status unavailable')
assert.equal(alert(await finish(action, 'Queue is busy')), 'Queue is busy')
assert.equal(alert(await finish(poll(), null)), 'Queue is busy', 'A poll that failed while the action was pending does not own its error')
overlapping = poll(); action = pause()
await finish(action, 'Queue is busy')
assert.equal(alert(await finish(overlapping, 'Processing status unavailable')), 'Queue is busy', 'A poll superseded by the action is ignored')
assert.equal(alert(await finish(poll(), null)), 'Queue is busy')
action = pause(); overlapping = poll()
await finish(action, 'Queue is busy')
assert.equal(alert(await finish(overlapping, 'Processing status unavailable')), 'Queue is busy', 'A poll that outlives the failed action is ignored')
assert.equal(alert(await finish(poll(), null)), 'Queue is busy')
assert.equal(alert(await finish(poll(), 'Processing status unavailable')), 'Processing status unavailable')
assert.equal(alert(await finish(poll(), null)), '', 'polling still recovers from its own later failure')
console.log('PASS a successful processing poll clears only an error that a current poll reported, never a failed queue action error')
