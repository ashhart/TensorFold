import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const host = { fail: (_error: Error) => {}, answer: { resolve: (_stopped: boolean) => {}, reject: (_error: Error) => {} }, cancels: 0 }
const hooks = harness()
const { ModelPreviewPanel } = load('src/components/models/ModelPreviewPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../ui': { Button: 'button' }, '../../lib/engine': { loadEngineModel: async () => {} },
  '../../lib/ipc': { api: { onEngineEvent: () => () => {}, engineTryModel: () => new Promise((_resolve, reject) => { host.fail = reject }),
    engineCancelTryModel: () => new Promise<boolean>((resolve, reject) => { host.cancels++; host.answer = { resolve, reject } }) } },
})
const model = { repo: 'example/model-a', title: 'Model A', fitsMemory: true }
const render = () => { const tree = hooks.render(() => ModelPreviewPanel({ models: [model], activeModel: model.repo, locked: false })); hooks.flush(); return tree }
const button = (label: string) => find(render(), (node) => node.type === 'button' && node.props.children === label)
const click = async (label: string) => { const node = button(label); assert.ok(node, label); void node.props.onClick(); await settle() }
const alert = () => { const node = find(render(), (item) => item.type === 'p' && item.props.role === 'alert'); return node ? text(node) : null }
const ready = (label: string) => assert.ok(button('Try model') && !button('Cancel preview'), `${label}: the panel is ready for another preview`)
const aborted = new Error("Error invoking remote method 'engine:tryModel': Error: Model preview cancelled.")
const noText = new Error("Error invoking remote method 'engine:tryModel': Error: The model returned no preview text. Try another model or profile.")
const timedOut = new Error("Error invoking remote method 'engine:tryModel': Error: The model preview timed out. Try a smaller model or context window.")

await click('Try model'); await click('Cancel preview'); host.answer.resolve(true); await settle(); host.fail(aborted); await settle()
assert.equal(alert(), null, 'A preview the host confirmed as cancelled is not reported as a failed preview'); ready('confirmed cancel')

await click('Try model'); await click('Cancel preview'); host.fail(aborted); await settle()
assert.equal(alert(), null, 'The abort is held while its cancel reply is still on the way'); host.answer.resolve(true); await settle()
assert.equal(alert(), null, 'An abort that arrives before its confirmed cancel reply is not reported either'); ready('abort before reply')

await click('Try model'); await click('Cancel preview'); host.answer.resolve(false); await settle(); host.fail(noText); await settle()
assert.equal(alert(), 'The model returned no preview text. Try another model or profile.', 'A cancel the host answered false keeps the real failure')
ready('cancel answered false')

await click('Try model'); await click('Cancel preview'); host.fail(timedOut); await settle(); host.answer.reject(new Error('Synthetic cancel refused')); await settle()
assert.equal(alert(), 'The model preview timed out. Try a smaller model or context window.', 'A failure that arrives before a refused cancel is shown')
ready('failure before refusal')

await click('Try model'); await click('Cancel preview'); host.fail(noText); await settle(); host.answer.resolve(false); await settle()
assert.equal(alert(), 'The model returned no preview text. Try another model or profile.', 'A failure that arrives before a false cancel is shown')

await click('Try model'); await click('Cancel preview'); host.answer.reject(new Error('Synthetic cancel refused')); await settle()
assert.equal(alert(), 'Synthetic cancel refused', 'A refused cancel still reports its refusal'); host.fail(timedOut); await settle()
assert.equal(alert(), 'The model preview timed out. Try a smaller model or context window.', 'A preview whose cancel was refused still reports its failure')

await click('Try model'); await click('Cancel preview'); host.answer.resolve(false); await click('Cancel preview'); host.answer.resolve(true); await settle()
host.fail(aborted); await settle(); assert.equal(alert(), null, 'A second cancel the host confirms still hides the abort after a first false reply')

await click('Try model'); host.fail(noText); await settle()
assert.equal(alert(), 'The model returned no preview text. Try another model or profile.', 'A preview that fails on its own still shows its error')
assert.equal(host.cancels, 8, 'Every Cancel preview press reached the host once'); ready('uncancelled failure')
console.log('PASS only a cancel the host confirmed hides a model preview failure')
