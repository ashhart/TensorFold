import assert from 'node:assert/strict'
import { find, harness, jsx, load } from './reading/reading-test-harness'

const names = ['window', 'document', 'localStorage'] as const
const saved = names.map((name) => Object.getOwnPropertyDescriptor(globalThis, name))
const listeners = new Map<string, Set<(event?: unknown) => void>>()
const writes: [string, string][] = []
const style = { cursor: 'crosshair', userSelect: 'text' }
const tracked = () => [...listeners.values()].reduce((sum, set) => sum + set.size, 0)
const fire = (type: string, event?: unknown) => [...(listeners.get(type) ?? [])].forEach((listener) => listener(event))
const define = (name: string, value: unknown) => Object.defineProperty(globalThis, name, { configurable: true, writable: true, value })
try {
  define('window', {
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    addEventListener: (type: string, listener: () => void) => { if (!listeners.has(type)) listeners.set(type, new Set()); listeners.get(type)!.add(listener) },
    removeEventListener: (type: string, listener: () => void) => { listeners.get(type)?.delete(listener) },
  })
  define('document', { body: { style } })
  define('localStorage', { getItem: () => null, setItem: (key: string, value: string) => { writes.push([key, value]) } })
  const state = { projects: [], rightPanelHidden: false, chatPaneOpenId: null, workPaneTabs: {}, setWorkPaneTab() {}, closeWorkPane() {} }
  const useStore = Object.assign((select: (input: typeof state) => unknown) => select(state), { getState: () => state, setState() {} })
  const mount = () => {
    const hooks = harness()
    const { ThreadPanel } = load('src/components/ThreadPanel.tsx', {
      react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
      '../lib/store': { useStore }, '../lib/icons': { Icon: 'icon' },
      '../lib/thread-workspace': { effectiveThreadCwd: () => '/workspace', effectiveThreadWorkspace: () => null, threadUsesLocalWorkspaceTools: () => true },
      '../lib/thread-changes': { changeTotals: () => ({ files: 0, additions: 0, deletions: 0 }), threadChangeTurns: () => [] },
      '../lib/work-pane': { WORK_PANE_TABS: [{ id: 'details', label: 'Details' }], resolveWorkPaneTab: () => 'details', workPaneOpen: () => true, workPaneTabsFor: () => ['details'] },
      './thread-panel/ChangesTab': { ChangesTab: 'changes-tab' }, './thread-panel/ThreadDetails': { ThreadDetails: 'thread-details' },
      './Terminal': { Terminal: 'terminal' }, './FileExplorer': { FileExplorer: 'file-explorer' }, './Preview': { Preview: 'preview' },
      './thread-panel/primitives': { workingLine: () => null }, './thread-panel/FilesChangedCard': { FilesChangedCard: 'files-changed-card' },
    })
    const render = () => { const tree = hooks.render(() => ThreadPanel({ thread: { id: 'resize-thread', kind: 'task', timeline: [] } as any, git: null, onChanged() {} })); hooks.flush(); return tree }
    const begin = (clientX: number) => find(render(), (node) => node.props?.['aria-label'] === 'Resize work pane').props.onPointerDown({ clientX, preventDefault() {} })
    const width = () => find(render(), (node) => node.type === 'aside').props.style.width
    return { hooks, render, begin, width }
  }
  const restored = () => assert.deepEqual({ ...style }, { cursor: 'crosshair', userSelect: 'text' })

  const unmount = mount()
  unmount.begin(500)
  assert.deepEqual({ ...style }, { cursor: 'col-resize', userSelect: 'none' })
  assert.equal(listeners.get('pointermove')?.size, 1)
  assert.equal(listeners.get('pointerup')?.size, 1)
  unmount.hooks.cleanup()
  assert.equal(tracked(), 0, 'Unmounting mid-drag releases every window listener')
  restored()
  unmount.hooks.cleanup()
  restored()

  const cancel = mount()
  cancel.begin(500)
  fire('pointercancel')
  assert.equal(tracked(), 0, 'Pointercancel ends the drag')
  restored()
  cancel.hooks.cleanup()

  const repeat = mount()
  repeat.begin(500)
  repeat.begin(480)
  assert.equal(listeners.get('pointermove')?.size, 1, 'A new drag replaces the previous one')
  fire('blur')
  assert.equal(tracked(), 0)
  restored()
  repeat.hooks.cleanup()

  const normal = mount()
  assert.equal(normal.width(), 440)
  normal.begin(500)
  fire('pointermove', { clientX: 0 })
  assert.equal(normal.width(), 760)
  fire('pointermove', { clientX: 1000 })
  assert.equal(normal.width(), 340)
  fire('pointermove', { clientX: 400 })
  assert.equal(normal.width(), 540)
  fire('pointerup')
  assert.deepEqual(writes, [['vontra.workPaneWidth', '540']], 'Pointerup still persists the chosen width')
  assert.equal(tracked(), 0)
  restored()
  normal.hooks.cleanup()
  assert.equal(writes.length, 1)
  console.log('Work pane resize releases window listeners and restores body styles on every termination')
} finally {
  names.forEach((name, index) => { const descriptor = saved[index]; if (descriptor) Object.defineProperty(globalThis, name, descriptor); else delete (globalThis as any)[name] })
}
