import assert from 'node:assert/strict'
import { find, harness, jsx, load } from '../reading/reading-test-harness'

Object.assign(globalThis, { requestAnimationFrame: () => 1, cancelAnimationFrame: () => {} })

function mount() {
  const hooks = harness(), commits: string[] = [], cancels: number[] = []
  const { InlineEditable } = load('src/components/sidebar/primitives.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../lib/icons': { Icon: 'icon' }, '../../lib/brand': { BrandIcon: 'brand-icon', connectorBrand: () => 'brand' },
    './constants': { ACTIVE_ROW: 'active-row', HOVER_ROW: 'hover-row' },
  })
  const props = { value: 'Old name', editing: true, onStartEdit() {}, onCommit: (next: string) => commits.push(next), onCancel: () => cancels.push(1) }
  const field = () => { const tree = hooks.render(() => InlineEditable(props)); hooks.flush(); return find(tree, (node) => node.type === 'input') }
  const type = (value: string) => field().props.onChange({ target: { value } })
  const press = (key: string, native: { isComposing?: boolean; keyCode?: number } = {}, keyCode = 0) => {
    let prevented = false
    field().props.onKeyDown({ key, keyCode, nativeEvent: { isComposing: false, keyCode: 0, ...native }, preventDefault: () => { prevented = true } })
    return prevented
  }
  return { hooks, commits, cancels, field, type, press }
}

const composing = mount()
composing.type('日本')
assert.equal(composing.press('Enter', { isComposing: true }), false, 'Enter that confirms an IME candidate keeps its default')
assert.equal(composing.press('Escape', { isComposing: true }), false, 'Escape that dismisses IME candidates keeps its default')
assert.equal(composing.press('Enter', {}, 229), false)
assert.equal(composing.press('Escape', { keyCode: 229 }), false)
assert.deepEqual(composing.commits, [], 'No composition key commits the rename')
assert.deepEqual(composing.cancels, [], 'No composition key cancels the rename')
assert.equal(composing.field().props.value, '日本', 'The draft survives the composition keys')
composing.type('日本語')
assert.equal(composing.press('Enter'), true, 'An ordinary Enter still commits')
assert.deepEqual(composing.commits, ['日本語'])
composing.hooks.cleanup()

const cancelled = mount()
cancelled.type('Draft')
assert.equal(cancelled.press('Escape'), true, 'An ordinary Escape still cancels')
assert.deepEqual(cancelled.cancels, [1])
assert.deepEqual(cancelled.commits, [])
cancelled.hooks.cleanup()
console.log('Inline rename ignores Enter and Escape while an IME is composing')
