import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

function mount() {
  const hooks = harness(), requests: any[] = []
  let finish!: { resolve: (value: unknown) => void; reject: (error: unknown) => void }
  const api = {
    listLoops: async () => [],
    onLoopUpdate: () => () => {},
    startLoop: (input: unknown) => { requests.push(input); return new Promise((resolve, reject) => { finish = { resolve, reject } }) },
  }
  const { LoopPanel } = load('src/components/LoopPanel.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/icons': { Icon: 'icon' }, '../lib/ipc': { api },
  })
  const render = () => { const tree = hooks.render(() => LoopPanel({ cwd: '/workspace', source: 'room', surfaceId: 'room-one', projectId: null })); hooks.flush(); return tree }
  const textarea = () => find(render(), (node) => node.type === 'textarea')
  const type = (value: string) => { textarea().props.onChange({ target: { value } }); render() }
  const start = () => find(render(), (node) => node.type === 'button' && text(node).includes('Start loop')).props.onClick()
  return { hooks, requests, render, textarea, type, start, finish: () => finish }
}
const row = { id: 'loop-one', surfaceId: 'room-one', goal: 'Submitted goal' } as any

const late = mount()
late.render(); await settle()
late.type('  Submitted goal  ')
const pending = late.start()
assert.equal(late.requests.length, 1)
assert.equal(late.requests[0].goal, 'Submitted goal')
late.type('Unsent replacement goal')
late.finish().resolve(row)
await pending; await settle()
assert.equal(late.textarea().props.value, 'Unsent replacement goal', 'A late start acknowledgement keeps text typed while waiting')
assert.equal(late.requests.length, 1)
late.hooks.cleanup()

const unchanged = mount()
unchanged.render(); await settle()
unchanged.type('  Submitted goal  ')
const sent = unchanged.start()
unchanged.finish().resolve(row)
await sent; await settle()
assert.equal(unchanged.textarea().props.value, '', 'The submitted goal is still cleared after a successful start')
unchanged.hooks.cleanup()

const refused = mount()
refused.render(); await settle()
refused.type('Submitted goal')
const failed = refused.start()
refused.type('Unsent replacement goal')
refused.finish().reject(new Error('Synthetic startup refusal'))
await failed; await settle()
assert.equal(refused.textarea().props.value, 'Unsent replacement goal')
assert.ok(text(refused.render()).includes('Synthetic startup refusal'))
assert.equal(refused.requests.length, 1)
refused.hooks.cleanup()
console.log('Loop start clears only the submitted goal; newer unsent text survives success and failure')
