import assert from 'node:assert/strict'
import * as executionTarget from '../../lib/execution-target'
import * as terminalLayout from '../../lib/terminal-layout'
import * as terminalSessions from '../../lib/terminal-sessions'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const hooks = harness()
const projectId = 'fixture-project'
const launches: unknown[][] = []
const state = {
  settings: { remoteOrchestrators: [], defaultExecutionTarget: 'local', defaultOrchestratorId: null },
  projects: [{ id: projectId, executionTarget: 'local' }],
  terminals: {} as Record<string, object[]>,
  activeTerminalId: {},
  loadTerminals: async () => {},
  killTerminal: async () => {},
  listTerminalClis: async () => [],
  startTerminal: async (...args: unknown[]) => { launches.push(args) },
}
const useStore = Object.assign((select: (current: typeof state) => unknown) => select(state), { getState: () => state })
const { TerminalsTab } = load('src/components/terminals/TerminalsTab.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx,
  '../../lib/preferences/useAuthoredText': { useAuthoredText: () => (value: string) => value },
  '../../lib/store': { useStore }, '../../lib/execution-target': executionTarget,
  '../../lib/icons': { Icon: 'icon' }, '../../lib/terminal-sessions': terminalSessions,
  '../../lib/terminal-layout': terminalLayout, '../ui': { Menu: () => null }, './TerminalPane': { TerminalPane: 'terminal' },
})
const render = () => hooks.render(() => TerminalsTab({ projectId }))
const field = () => find(render(), (node) => node.type === 'input')
const key = (name: string, composing: { isComposing?: boolean; keyCode?: number } = {}) => {
  field().props.onKeyDown({ key: name, keyCode: composing.keyCode ?? 0, nativeEvent: { isComposing: composing.isComposing ?? false, keyCode: composing.keyCode ?? 0 } })
}
function openCustom(command: string) {
  const empty = find(render(), (node) => node.type?.name === 'EmptyState')
  const custom = find(empty.type(empty.props), (node) => node.type === 'button' && text(node).includes('Custom'))
  custom.props.onClick()
  field().props.onChange({ target: { value: command } })
}

render(); hooks.flush(); await settle()
openCustom('gemini ')
key('Enter', { isComposing: true })
assert.equal(launches.length, 0, 'Enter that confirms an IME candidate does not run the command')
assert.equal(field()?.props.value, 'gemini ', 'The command stays in the field while composing')
key('Enter', { keyCode: 229 })
assert.equal(launches.length, 0, 'A 229 composition Enter does not run the command')
key('Escape', { isComposing: true })
assert.ok(field(), 'Escape that dismisses an IME candidate keeps the command field open')
assert.equal(field().props.value, 'gemini ')

key('Enter')
assert.deepEqual(launches, [[projectId, 'custom:gemini', { command: 'gemini', label: 'gemini' }]], 'Enter after composition runs the command')
assert.equal(field(), undefined, 'Running the command closes the field')
openCustom('draft')
key('Escape')
assert.equal(field(), undefined, 'Escape outside composition cancels the custom command')
assert.equal(launches.length, 1)
hooks.cleanup()
console.log('Custom terminal commands wait for IME composition to finish')
