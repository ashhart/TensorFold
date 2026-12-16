import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

const hook = harness()
hook.hooks.useCallback = (callback: unknown) => hook.hooks.useRef(callback).current
const listeners = new Map<string, Set<(event: any) => void>>()
const windowFixture = {
  addEventListener: (name: string, callback: any) => { if (!listeners.has(name)) listeners.set(name, new Set()); listeners.get(name)!.add(callback) },
  removeEventListener: (name: string, callback: any) => { listeners.get(name)?.delete(callback) },
  dispatchEvent: (event: any) => { for (const callback of [...(listeners.get(event.type) ?? [])]) callback(event); return true },
}
const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')
Object.defineProperty(globalThis, 'window', { configurable: true, value: windowFixture })
const builds: string[] = []
const api = {
  buildExport: async (threadId: string) => { builds.push(threadId); return { json: `bundle ${threadId}`, bundle: { thread: { title: threadId }, stats: { messages: 0, toolCalls: 0, diffs: 0, denied: 0, errors: 0 }, redactionReport: [] } } },
  saveExport: async () => ({ saved: false }),
}
try {
  const { ExportPanel } = load('src/components/ExportPanel.tsx', {
    react: hook.hooks, 'react/jsx-runtime': jsx, clsx: (...classes: string[]) => classes.filter(Boolean).join(' '),
    '../lib/ipc': { api }, '../lib/icons': { Icon: () => null },
  })
  const render = () => hook.render(() => ExportPanel())
  const open = (threadId: string) => { windowFixture.dispatchEvent({ type: 'vontra:export', detail: { threadId } }); render(); hook.flush() }
  const keydown = (extra: Record<string, unknown>) => windowFixture.dispatchEvent({ type: 'keydown', key: 'Escape', keyCode: 27, isComposing: false, ...extra })
  const keyListeners = () => listeners.get('keydown')?.size ?? 0

  render(); hook.flush()
  assert.equal(keyListeners(), 0, 'A closed export panel does not listen for keys')
  open('first-run')
  await settle()
  const opened = render()
  assert.ok(opened, 'The export panel opens')
  assert.ok(find(opened, (node) => node.type === 'button' && text(node) === 'esc'), 'The header offers esc to close')
  keydown({ isComposing: true, keyCode: 229 })
  assert.ok(render(), 'An Escape that cancels IME composition leaves the panel open')
  keydown({ keyCode: 229 })
  assert.ok(render(), 'A legacy 229 Escape leaves the panel open')
  keydown({ key: 'Enter', keyCode: 13 })
  assert.ok(render(), 'Other keys leave the panel open')
  keydown({})
  assert.equal(render(), null, 'Escape closes the export panel')
  hook.flush()
  assert.equal(keyListeners(), 0, 'Closing the panel removes its key listener')

  open('second-run')
  await settle()
  assert.equal(builds.at(-1), 'second-run')
  assert.ok(render(), 'The panel reopens for another run')
  assert.equal(keyListeners(), 1, 'Reopening listens again without a duplicate listener')
  keydown({})
  assert.equal(render(), null, 'Escape closes the reopened panel')
  hook.flush()
  hook.cleanup()
  assert.equal(keyListeners(), 0)
} finally {
  if (originalWindow) Object.defineProperty(globalThis, 'window', originalWindow)
  else delete (globalThis as any).window
}
console.log('The export panel closes on Escape, as its esc button says, and leaves IME Escape alone.')
