import assert from 'node:assert/strict'
import { find, harness, jsx, load } from '../reading/reading-test-harness'

const originalDocument = Object.getOwnPropertyDescriptor(globalThis, 'document')
const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')
const windowListeners = new Map<string, (event: any) => void>()
const documentListeners = new Map<string, (event: any) => void>()
const listen = (map: Map<string, (event: any) => void>) => ({
  addEventListener: (name: string, callback: any) => map.set(name, callback),
  removeEventListener: (name: string, callback: any) => { if (map.get(name) === callback) map.delete(name) },
})
Object.defineProperty(globalThis, 'document', { configurable: true, value: { activeElement: null, body: { style: { overflow: 'auto' } }, ...listen(documentListeners) } })
Object.defineProperty(globalThis, 'window', { configurable: true, value: listen(windowListeners) })

try {
  for (const closeDisabled of [false, true]) {
    const hooks = harness()
    const { ModelsDrawer } = load('src/components/models/ModelsDrawer.tsx', {
      react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node }, '../ui': { Button: 'ui-button' },
      '../navigation/useAccessibleDialog': { hasAccessibleDialogAbove: () => false },
    })
    let closes = 0
    const render = () => { const tree = hooks.render(() => ModelsDrawer({
      title: 'Compare models', labelId: 'drawer-fixture', closeDisabled, onClose: () => { closes++ },
      children: jsx.jsx('textarea', { 'aria-label': 'Comparison prompt' }, null),
    })); hooks.flush(); return tree }
    assert.ok(find(render(), (node) => node.type === 'textarea'), 'The drawer renders its field')
    assert.equal(document.body.style.overflow, 'hidden')
    const escape = (extra: Record<string, unknown>) => {
      const handled = { prevented: false, stopped: false }
      const keydown = windowListeners.get('keydown')
      assert.ok(keydown, 'The drawer listens for keys while open')
      keydown({ key: 'Escape', keyCode: 27, isComposing: false, metaKey: false, ctrlKey: false, shiftKey: false,
        preventDefault() { handled.prevented = true }, stopPropagation() { handled.stopped = true }, ...extra })
      return handled
    }
    assert.deepEqual(escape({ isComposing: true, keyCode: 229 }), { prevented: false, stopped: false }, 'Escape that cancels an IME candidate is left to the input')
    assert.equal(closes, 0, 'Escape during IME composition does not close the drawer')
    assert.deepEqual(escape({ keyCode: 229 }), { prevented: false, stopped: false }, 'A legacy 229 Escape is left to the input')
    assert.equal(closes, 0, 'A legacy 229 Escape does not close the drawer')
    assert.deepEqual(escape({}), { prevented: true, stopped: true }, 'Ordinary Escape is still handled by the drawer')
    assert.equal(closes, closeDisabled ? 0 : 1, closeDisabled ? 'A blocked drawer still ignores Escape' : 'Ordinary Escape still closes the drawer')
    hooks.cleanup()
    assert.equal(windowListeners.size, 0, 'Closing the drawer removes its key listener')
    assert.equal(documentListeners.size, 0, 'Closing the drawer removes its focus listener')
    assert.equal(document.body.style.overflow, 'auto')
  }
} finally {
  if (originalDocument) Object.defineProperty(globalThis, 'document', originalDocument)
  else delete (globalThis as any).document
  if (originalWindow) Object.defineProperty(globalThis, 'window', originalWindow)
  else delete (globalThis as any).window
}
console.log('Model drawers stay open while Escape cancels IME composition and still close on ordinary Escape.')
