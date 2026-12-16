import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const hooks = harness()
hooks.hooks.useCallback = (callback: unknown, deps: unknown[]) => {
  const slot = hooks.hooks.useRef(null)
  if (!slot.current || deps.some((value, index) => value !== slot.current.deps[index])) slot.current = { callback, deps }
  return slot.current.callback
}
const checks: { cliPath?: string; resolve: (result: unknown) => void; reject: (error: Error) => void }[] = []
const logins: ((result: unknown) => void)[] = []
const api = {
  checkCliTransport: (request: { cliPath?: string }) => new Promise((resolve, reject) => checks.push({ cliPath: request.cliPath, resolve, reject })),
  loginCliProvider: () => new Promise((resolve) => logins.push(resolve)),
  writeClipboard: async () => ({ ok: true }),
}
const { CliProviderSetup } = load('src/components/settings/CliProviderSetup.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  '../../lib/store': { useStore: { getState: () => ({ settings: null }) } }, '../../lib/icons': { Icon: 'icon' }, '../../lib/ipc': { api },
  '../ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Segmented: 'ui-segmented' }, './shared': { AdvancedSection: 'advanced' },
})
let cliPath = '/opt/tools/co'
const provider = { id: 'cli-fixture', name: 'Codex' }
const render = () => {
  const tree = hooks.render(() => {
    const outer = CliProviderSetup({ transport: 'codex-cli', cliSubscriptionMode: 'single', cliPath, cliProfile: '', onPatch() {}, addCliProvider: async () => provider })
    const single = find(outer, (node) => node.type?.name === 'SingleSetup')
    return single.type(single.props)
  })
  hooks.flush()
  return tree
}
const shown = () => text(render())
const ready = { binaryPresent: true, loggedIn: true, detail: 'fixture-user', message: '' }
const missing = { binaryPresent: false, loggedIn: false, message: 'Synthetic: no binary at this path' }

render()
cliPath = '/opt/tools/codex'
render()
assert.deepEqual(checks.map((check) => check.cliPath), ['/opt/tools/co', '/opt/tools/codex'], 'Each path edit starts a check')
checks[1].resolve(ready)
await settle()
assert.match(shown(), /detected — signed in/)
checks[0].resolve(missing)
await settle()
assert.match(shown(), /detected — signed in/, 'A check for an earlier path does not replace the current result')
assert.doesNotMatch(shown(), /Couldn't find/)

cliPath = '/opt/tools/codex-old'
render()
cliPath = '/opt/tools/codex'
render()
checks[2].reject(new Error('Synthetic stale failure'))
await settle()
assert.match(shown(), /Looking for/, 'A stale failure does not replace the pending check')
checks[3].resolve(missing)
await settle()
assert.match(shown(), /Couldn't find \/opt\/tools\/codex on your PATH/, 'The newest check still reports a missing binary')

cliPath = '/opt/tools/codex-new'
render()
checks[4].resolve(ready)
await settle()
const connect = find(render(), (node) => node.type === 'ui-button' && node.props.icon === 'plug')
assert.ok(connect, 'The newest ready result offers Connect')
hooks.cleanup()
console.log('CLI detection reports only the check for the current binary path')
