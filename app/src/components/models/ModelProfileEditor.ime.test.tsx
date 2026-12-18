import assert from 'node:assert/strict'
import * as profiles from '../../../shared/model-profiles'
import { find, harness, jsx, load, text } from '../reading/reading-test-harness'

const originalDocument = Object.getOwnPropertyDescriptor(globalThis, 'document')
const listeners = new Map<string, (event: any) => void>()
Object.defineProperty(globalThis, 'document', { configurable: true, value: {
  activeElement: null, body: {},
  addEventListener: (name: string, callback: any) => listeners.set(name, callback),
  removeEventListener: (name: string, callback: any) => { if (listeners.get(name) === callback) listeners.delete(name) },
} })
const model = { repo: 'example/profile-model', title: 'Profile model', modelType: 'qwen3_5', contextTokens: 32768 }
const state: any = { settings: { temperature: 0.2, uiPreferences: { locale: 'en' } } }
const useStore = Object.assign((selector: (input: any) => unknown) => selector(state), { getState: () => state, setState: (next: any) => Object.assign(state, next) })

function mount() {
  const hooks = harness()
  const { ModelProfileEditor } = load('src/components/models/ModelProfileEditor.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node }, '../../../shared/model-profiles': profiles,
    '../../lib/ipc': { api: { engineSaveModelProfiles: async () => state.settings } }, '../../lib/store': { useStore }, '../../lib/engine': { refreshEngine: async () => {} },
    '../ui': { Button: 'ui-button', Input: 'ui-input' },
  })
  let closes = 0
  const render = () => {
    const tree = hooks.render(() => ModelProfileEditor({ model, onClose: () => { closes++ } }))
    const dialog = find(tree, (node) => node.props?.role === 'dialog')
    assert.ok(dialog?.ref, 'The standalone editor renders its dialog with a ref')
    dialog.ref.current ??= { querySelector: () => null, querySelectorAll: () => [], contains: () => true, focus() {} }
    hooks.flush()
    return tree
  }
  const nameField = () => {
    const input = find(render(), (node) => node.type === 'ui-input' && node.props.id === 'model-profile-name')
    assert.ok(input, 'The profile name field is rendered')
    return input
  }
  const escape = (extra: Record<string, unknown> = {}) => {
    const handled = { prevented: false, stopped: false }
    const keydown = listeners.get('keydown')
    assert.ok(keydown, 'The standalone editor listens for keys')
    keydown({ key: 'Escape', keyCode: 27, isComposing: false, shiftKey: false, preventDefault() { handled.prevented = true }, stopPropagation() { handled.stopped = true }, ...extra })
    render()
    return handled
  }
  const prompting = () => /Save your model settings before closing\?/.test(text(render()))
  return { hooks, nameField, escape, prompting, closes: () => closes }
}

try {
  const editing = mount()
  editing.nameField().props.onChange({ currentTarget: { value: 'バランス' } })
  assert.equal(editing.nameField().props.value, 'バランス')
  assert.deepEqual(editing.escape({ isComposing: true, keyCode: 229 }), { prevented: false, stopped: false }, 'Escape that cancels an IME candidate is left to the input')
  assert.equal(editing.prompting(), false, 'Escape during IME composition does not open the close prompt')
  assert.equal(editing.closes(), 0, 'Escape during IME composition does not close the editor')
  assert.deepEqual(editing.escape({ keyCode: 229 }), { prevented: false, stopped: false }, 'A legacy 229 Escape is left to the input')
  assert.equal(editing.prompting(), false, 'A legacy 229 Escape does not open the close prompt')
  assert.equal(editing.nameField().props.value, 'バランス', 'The composed profile name is kept')
  assert.deepEqual(editing.escape(), { prevented: true, stopped: true }, 'Ordinary Escape is still handled by the editor')
  assert.equal(editing.prompting(), true, 'Ordinary Escape on unsaved edits still asks before closing')
  editing.escape({ isComposing: true })
  assert.equal(editing.prompting(), true, 'A composing Escape does not dismiss the close prompt either')
  editing.escape()
  assert.equal(editing.prompting(), false, 'Ordinary Escape at the prompt keeps editing')
  assert.equal(editing.closes(), 0)
  editing.hooks.cleanup()
  assert.equal(listeners.size, 0, 'Closing the editor removes its key and focus listeners')

  const clean = mount()
  clean.nameField()
  clean.escape({ isComposing: true })
  assert.equal(clean.closes(), 0, 'A composing Escape does not close an unchanged editor')
  clean.escape()
  assert.equal(clean.closes(), 1, 'Ordinary Escape still closes an unchanged editor')
  clean.hooks.cleanup()
} finally {
  if (originalDocument) Object.defineProperty(globalThis, 'document', originalDocument)
  else delete (globalThis as any).document
}
console.log('The model settings editor leaves IME Escape to the input and still handles ordinary Escape.')
