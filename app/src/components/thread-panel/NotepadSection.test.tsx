import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle } from '../reading/reading-test-harness'

function fakeTimers() {
  const callbacks = new Map<number, () => void>()
  const saved = [Object.getOwnPropertyDescriptor(globalThis, 'setTimeout')!, Object.getOwnPropertyDescriptor(globalThis, 'clearTimeout')!] as const
  let next = 0
  Object.defineProperty(globalThis, 'setTimeout', { configurable: true, writable: true, value: (callback: () => void) => { callbacks.set(++next, callback); return next } })
  Object.defineProperty(globalThis, 'clearTimeout', { configurable: true, writable: true, value: (id: number) => { callbacks.delete(id) } })
  return {
    pending: () => callbacks.size,
    drain() { for (const [id, callback] of [...callbacks]) { callbacks.delete(id); callback() } },
    restore() { Object.defineProperty(globalThis, 'setTimeout', saved[0]); Object.defineProperty(globalThis, 'clearTimeout', saved[1]) },
  }
}

function mount(initial: unknown) {
  const hooks = harness()
  const writes: [string, unknown][] = []
  const state = { patchThread: async (id: string, patch: unknown) => { writes.push([id, patch]) } }
  const { NotepadSection } = load('src/components/thread-panel/NotepadSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../lib/store': { useStore: (selector: (value: typeof state) => unknown) => selector(state) },
    '../../lib/preferences/useAuthoredText': { useAuthoredText: () => (text: string) => text },
    './primitives': { PanelSection: 'panel-section' },
  })
  let thread = initial
  let tree: unknown
  const render = (next = thread) => { thread = next; tree = hooks.render(() => NotepadSection({ thread })); hooks.flush() }
  const textarea = () => find(tree, (node) => node.type === 'textarea')
  const type = (value: string) => { textarea().props.onChange({ target: { value } }); render() }
  render()
  return { writes, render, type, textarea, unmount: () => hooks.cleanup() }
}

{
  const timers = fakeTimers()
  try {
    const view = mount({ id: 'note-one', notepad: 'Saved note' } as any)
    view.type('First edit')
    view.type('Last edit')
    assert.deepEqual(view.writes, [])
    assert.equal(timers.pending(), 1, 'typing stays debounced')
    view.unmount()
    assert.deepEqual(view.writes, [['note-one', { notepad: 'Last edit' }]], 'leaving before the debounce saves the last edit')
    timers.drain()
    assert.deepEqual(view.writes, [['note-one', { notepad: 'Last edit' }]], 'the departure save is not repeated')
  } finally {
    timers.restore()
  }
}

{
  const timers = fakeTimers()
  try {
    const view = mount({ id: 'note-one', notepad: 'Saved note' } as any)
    view.type('Outgoing edit')
    const next = { id: 'note-two', notepad: 'Other saved note' } as any
    view.render(next)
    view.render(next)
    assert.deepEqual(view.writes, [['note-one', { notepad: 'Outgoing edit' }]], 'switching threads saves the outgoing edit')
    assert.equal(view.textarea().props.value, 'Other saved note')
    timers.drain()
    view.unmount()
    timers.drain()
    assert.deepEqual(view.writes, [['note-one', { notepad: 'Outgoing edit' }]], 'the outgoing text never reaches the next thread')
  } finally {
    timers.restore()
  }
}

{
  const timers = fakeTimers()
  try {
    const untouched = mount({ id: 'note-one', notepad: 'Saved note' } as any)
    untouched.unmount()
    timers.drain()
    assert.deepEqual(untouched.writes, [], 'an untouched note is not saved')
    const reverted = mount({ id: 'note-one', notepad: 'Saved note' } as any)
    reverted.type('Brief change')
    reverted.type('Saved note')
    reverted.unmount()
    timers.drain()
    assert.deepEqual(reverted.writes, [], 'an edit reverted to the saved text is not saved')
    const settled = mount({ id: 'note-one', notepad: 'Saved note' } as any)
    settled.type('Edited once')
    timers.drain()
    await settle()
    assert.deepEqual(settled.writes, [['note-one', { notepad: 'Edited once' }]])
    settled.unmount()
    timers.drain()
    assert.deepEqual(settled.writes, [['note-one', { notepad: 'Edited once' }]], 'a dispatched edit is not saved again on departure')
  } finally {
    timers.restore()
  }
}

console.log('Notepad saves the last edit once when its thread is left before the debounce, and only to that thread')
