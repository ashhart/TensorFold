import assert from 'node:assert/strict'
import * as controlVector from '../../../shared/control-vector'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'
import * as strength from './control-vector-strength'

const writes: unknown[] = []
const snapshot = { supported: true, enabled: true, file: '/vectors/calm.gguf', alpha: 1 }
const api = {
  engineControlVector: async () => snapshot,
  engineSetControlVector: async (patch: unknown) => { writes.push(patch); return snapshot },
}
const hooks = harness()
const { ControlVectorSettings } = load('src/components/settings/ControlVectorSettings.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api }, '../../lib/engine': { useEngine: () => ({ snapshot: null }) },
  '../ui': { Button: 'button', Input: 'input', Toggle: 'toggle' }, './shared': { Section: 'section' },
  '../../../shared/control-vector': controlVector, './control-vector-strength': strength,
})
const render = () => hooks.render(() => ControlVectorSettings())
const field = () => { const node = find(render(), (entry) => entry.type === 'input' && entry.props.id === 'control-vector-alpha'); assert.ok(node, 'the strength field is rendered'); return node }
const invalid = /The strength must be above 0/
render(); hooks.flush(); await settle()
assert.equal(field().props.value, '1')
field().props.onBlur({ target: { value: '0' } })
assert.match(text(render()), invalid, 'A strength of 0 is refused with a message')
field().props.onBlur({ target: { value: '1' } })
await settle()
assert.doesNotMatch(text(render()), invalid, 'Entering the live strength again clears the refusal message')
assert.deepEqual(writes, [], 'An unchanged strength is not sent to the engine')
field().props.onBlur({ target: { value: '1.5' } })
await settle()
assert.deepEqual(writes, [{ alpha: 1.5 }], 'A new valid strength is still sent')
console.log('PASS the strength refusal message clears when the live strength is entered again')
