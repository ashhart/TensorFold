import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

const originalDocument = Object.getOwnPropertyDescriptor(globalThis, 'document')
const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')
const listeners = new Map<string, (event?: any) => void>()
Object.defineProperty(globalThis, 'document', { configurable: true, value: { body: {}, querySelector: () => null, getElementById: () => null } })
Object.defineProperty(globalThis, 'window', { configurable: true, value: {
  addEventListener: (name: string, callback: any) => listeners.set(name, callback),
  removeEventListener: (name: string, callback: any) => { if (listeners.get(name) === callback) listeners.delete(name) },
} })

try {
  const hooks = harness()
  const opened: string[] = []
  const state: any = {
    threads: [{ id: 'plan-thread', title: 'プロジェクト計画', kind: 'chat' }, { id: 'notes-thread', title: 'プロジェクト メモ', kind: 'chat' }],
    rooms: [], projects: [], settings: { providers: [], approvalMode: 'ask' }, view: { name: 'home' },
    openThread: (id: string) => opened.push(id), newTask: () => opened.push('new-task'), setView() {},
  }
  const useStore = Object.assign((select: any) => select(state), { getState: () => state })
  const { CommandPalette } = load('src/components/CommandPalette.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node, flushSync: (action: () => void) => action() },
    clsx: (...names: unknown[]) => names.filter(Boolean).join(' '), '../lib/store': { useStore }, '../lib/icons': { Icon: 'icon' },
    '../lib/thread-row': { threadPlace: () => 'Fixture project' }, '../lib/ipc': { api: { listImportableSessions: async () => [] } },
    './navigation/useAccessibleDialog': { useAccessibleDialog() {} }, './search/search-events': { requestConversationSearch() {} },
  })
  const render = () => { const tree = hooks.render(() => CommandPalette()); hooks.flush(); return tree }
  const query = () => {
    const input = find(render(), (node) => node.type === 'input' && node.props.role === 'combobox')
    assert.ok(input, 'The palette query is open')
    return input
  }
  const key = (name: string, ime: { isComposing?: boolean; keyCode?: number } = {}) => {
    let prevented = false
    const keyCode = ime.keyCode ?? 0
    query().props.onKeyDown({ key: name, keyCode, metaKey: false, ctrlKey: false, altKey: false, nativeEvent: { isComposing: ime.isComposing ?? false, keyCode }, preventDefault() { prevented = true } })
    return prevented
  }
  const isOpen = () => !!find(render(), (node) => node.props?.role === 'dialog')

  render()
  const openPalette = listeners.get('vontra:open-palette')
  assert.ok(openPalette, 'The palette listens for its open event')
  openPalette()
  await settle()
  query().props.onChange({ target: { value: 'プロジェクト' } })
  const selected = query().props['aria-activedescendant']
  assert.ok(selected, 'A matching thread is highlighted')

  assert.equal(key('Enter', { isComposing: true, keyCode: 229 }), false, 'A composing Enter is left to the input method')
  assert.equal(key('Enter', { keyCode: 229 }), false, 'The WebKit Enter that commits an IME candidate is left to the input method')
  assert.deepEqual(opened, [], 'Committing an IME candidate does not run the highlighted command')
  assert.equal(isOpen(), true, 'The palette stays open while the query is composed')
  assert.equal(key('ArrowDown', { keyCode: 229 }), false, 'An arrow that moves the IME candidate is left to the input method')
  assert.equal(query().props['aria-activedescendant'], selected, 'Moving an IME candidate does not move the palette selection')
  assert.equal(key('Escape', { keyCode: 229 }), false, 'An Escape that cancels an IME candidate is left to the input method')
  assert.equal(isOpen(), true, 'Cancelling an IME candidate does not close the palette')
  assert.equal(query().props.value, 'プロジェクト', 'The composed query is kept')

  assert.equal(key('ArrowDown'), true, 'Ordinary arrows still move the selection')
  assert.notEqual(query().props['aria-activedescendant'], selected)
  assert.equal(key('Enter'), true, 'Ordinary Enter still runs the highlighted command')
  assert.equal(opened.length, 1, 'Ordinary Enter runs exactly one command')
  assert.ok(['plan-thread', 'notes-thread'].includes(opened[0]), 'Ordinary Enter opens a matching thread')
  assert.equal(isOpen(), false, 'Running a command closes the palette')

  openPalette()
  render()
  assert.equal(key('Escape'), true, 'Ordinary Escape is still handled')
  assert.equal(isOpen(), false, 'Ordinary Escape still closes the palette')
  hooks.cleanup()
  assert.equal(listeners.size, 0, 'Unmounting removes the palette listeners')
} finally {
  if (originalDocument) Object.defineProperty(globalThis, 'document', originalDocument)
  else delete (globalThis as any).document
  if (originalWindow) Object.defineProperty(globalThis, 'window', originalWindow)
  else delete (globalThis as any).window
}
console.log('The command palette leaves IME-settling keys to the input method and still handles ordinary keys.')
