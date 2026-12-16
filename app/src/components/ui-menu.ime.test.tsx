import assert from 'node:assert/strict'
import clsx from 'clsx'
import { find, harness, jsx, load } from './reading/reading-test-harness'

const originalDocument = Object.getOwnPropertyDescriptor(globalThis, 'document')
const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')
const listeners = new Map<string, (event: any) => void>()
Object.defineProperty(globalThis, 'document', { configurable: true, value: {
  body: {}, addEventListener: (name: string, callback: any) => listeners.set(name, callback),
  removeEventListener: (name: string, callback: any) => { if (listeners.get(name) === callback) listeners.delete(name) },
} })
Object.defineProperty(globalThis, 'window', { configurable: true, value: {
  innerWidth: 1024, innerHeight: 768,
  requestAnimationFrame: () => 1, cancelAnimationFrame() {}, addEventListener() {}, removeEventListener() {},
} })

try {
  for (const controlled of [false, true]) {
    const hooks = harness()
    hooks.hooks.useCallback = (callback: any) => callback
    hooks.hooks.useLayoutEffect = hooks.hooks.useEffect
    const { Menu } = load('src/components/ui.tsx', {
      react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node }, clsx,
      '../lib/icons': { Icon: 'icon-fixture' },
    })
    let open = false
    const changes: boolean[] = []
    const props = {
      ...(controlled ? { onOpenChange: (value: boolean) => { changes.push(value); open = value } } : {}),
      trigger: () => jsx.jsx('button', { children: 'Choose model' }, null),
      children: () => jsx.jsx('input', { role: 'searchbox' }, null),
    }
    if (controlled) Object.defineProperty(props, 'open', { get: () => open })
    const render = () => { const tree = hooks.render(() => Menu(props)); hooks.flush(); return tree }
    const shown = () => !!find(render(), (node) => node.props.role === 'searchbox')
    const escape = (extra: Record<string, unknown>) => {
      let prevented = false
      listeners.get('keydown')!({ key: 'Escape', defaultPrevented: false, preventDefault() { prevented = true }, ...extra })
      return prevented
    }
    find(render(), (node) => node.type === 'div' && node.props.onClick).props.onClick()
    assert.ok(shown())
    assert.equal(escape({ isComposing: true }), false, 'Escape that cancels an IME candidate is left to the input')
    assert.ok(shown(), 'Escape during IME composition does not close the menu')
    assert.equal(escape({ isComposing: false, keyCode: 229 }), false)
    assert.ok(shown(), 'Escape reported with the legacy IME key code does not close the menu')
    assert.equal(escape({ isComposing: false, keyCode: 27 }), true, 'Ordinary Escape is still handled')
    assert.equal(shown(), false, 'Ordinary Escape still closes the menu')
    if (controlled) assert.deepEqual(changes, [true, false])
    hooks.cleanup()
    assert.equal(listeners.size, 0)
  }
} finally {
  if (originalDocument) Object.defineProperty(globalThis, 'document', originalDocument)
  else delete (globalThis as any).document
  if (originalWindow) Object.defineProperty(globalThis, 'window', originalWindow)
  else delete (globalThis as any).window
}
console.log('Menus stay open while Escape cancels IME composition and still close on ordinary Escape.')
