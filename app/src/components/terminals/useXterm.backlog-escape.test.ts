import assert from 'node:assert/strict'
import { harness, load, settle } from '../reading/reading-test-harness'
import { createTerminalSanitizer } from '../../lib/terminal-sanitize'
import { terminalSessionKey, terminalSessionRoute } from '../../lib/terminal-sessions'

const session = { id: 'term-1', projectId: 'project-1', hostLocation: 'local' }
Object.assign(globalThis, {
  document: { documentElement: { classList: { contains: () => false } } },
  ResizeObserver: class { observe() {} disconnect() {} },
  requestAnimationFrame: () => 0,
  cancelAnimationFrame: () => {},
})

// Mounts the real hook on a fake xterm, with the backlog held until the test resolves it.
function mount() {
  const hooks = harness(), writes: string[] = []
  let deliver: (event: { sessionId: string; chunk: string }) => void = () => {}
  let resolveBacklog!: (backlog: string) => void
  class Terminal {
    cols = 80; rows = 24
    loadAddon() {} open() {} focus() {} dispose() {}
    write(data: string) { writes.push(data) }
    onData() { return { dispose() {} } }
  }
  const api = {
    onTerminalData: (callback: typeof deliver) => { deliver = callback; return () => {} },
    terminalBacklog: () => new Promise<string>((resolve) => { resolveBacklog = resolve }),
    writeTerminal: async () => {}, resizeTerminal: async () => {},
  }
  const state = { terminals: { 'project-1': [session] } }
  const { useXterm } = load('src/components/terminals/useXterm.ts', {
    react: hooks.hooks, '@xterm/xterm': { Terminal }, '@xterm/addon-fit': { FitAddon: class { fit() {} } }, '@xterm/xterm/css/xterm.css': {},
    '../../lib/terminal-sanitize': { createTerminalSanitizer }, '../../lib/terminal-sessions': { terminalSessionKey, terminalSessionRoute },
    '../../lib/ipc': { api }, '../../lib/store': { useStore: (selector: (input: typeof state) => unknown) => selector(state) },
  })
  const container = hooks.render(() => useXterm('local:term-1'))
  container.current = { addEventListener() {}, removeEventListener() {} }
  hooks.flush()
  const live = (chunk: string) => deliver({ sessionId: 'term-1', chunk })
  return { hooks, live, shown: () => writes.join(''), backlog: async (text: string) => { resolveBacklog(text); await settle() } }
}

// Restored history ends on a bare ESC, and the live output that follows completes its color sequence.
{
  const pane = mount()
  await pane.backlog('prefix \x1b')
  pane.live('[31mred\x1b[0m')
  assert.equal(pane.shown(), 'prefix \x1b[31mred\x1b[0m', 'the color split across backlog and live output survives')
  pane.hooks.cleanup()
}

// The same boundary while live output is still queued behind the backlog request.
{
  const pane = mount()
  pane.live('[31mred\x1b[0m')
  pane.live(' more')
  await pane.backlog('prefix \x1b')
  assert.equal(pane.shown(), 'prefix \x1b[31mred\x1b[0m more', 'queued live output continues the backlog in order')
  pane.hooks.cleanup()
}

// A hyperlink split after its ESC across the same boundary is still stripped, queued or live.
for (const queued of [false, true]) {
  const pane = mount()
  if (queued) pane.live(']8;;https://evil.example\x07approve\x1b]8;;\x07')
  await pane.backlog('ok \x1b')
  if (!queued) pane.live(']8;;https://evil.example\x07approve\x1b]8;;\x07')
  pane.live(' done')
  assert.equal(pane.shown(), 'ok approve done', `hyperlink removed when the live half is ${queued ? 'queued' : 'live'}`)
  pane.hooks.cleanup()
}

console.log('terminal pane: escapes split between restored history and live output render intact')
