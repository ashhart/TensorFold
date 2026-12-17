import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const hook = harness()
let connection: any = null
const clipboard: string[] = []
const api = {
  engineConnection: async () => connection,
  writeClipboard: async (value: string) => { clipboard.push(value); return { ok: true } },
}
const Button = (props: any) => jsx.jsx('button', props, undefined)
const { EngineApiPanel } = load('src/components/models/EngineApiPanel.tsx', {
  react: hook.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api }, '../ui': { Button },
  '../../lib/store': { useStore: { getState: () => ({ setView: () => {} }) } },
  '../../lib/engine': { useEngine: () => ({ snapshot: { status: { model: 'local-model' } } }) },
  '../../lib/learning': { useLearning: () => ({ snapshot: null }) },
  '../../lib/engine-workspace': { engineBaseUrl: () => 'http://127.0.0.1:8080/v1', engineCurl: () => 'curl request' },
  '../../lib/desktop-mode': { changeDesktopMode: async () => {} },
  '../onboarding/AgentConnectCard': { AgentConnectCard: () => null },
})
const render = () => hook.render(() => EngineApiPanel({ onModels: () => {} }))
const button = (label: string) => find(render(), (node) => node.type === Button && text(node) === label)
const alert = () => { const node = find(render(), (item) => item.props?.role === 'alert'); return node ? text(node) : '' }
const copy = async (label: string) => { const control = button(label); assert.ok(control, `${label} is shown`); control.props.onClick(); await settle() }

render(); hook.flush()
await copy('Copy API key')
assert.equal(alert(), 'A live desktop connection is required; load a model and try copying again.', 'A failed key copy names the connection')
assert.doesNotMatch(alert(), /URL/, 'A failed key copy does not blame the URL')
await copy('Copy authenticated request')
assert.equal(alert(), 'A live desktop connection is required; load a model and try copying again.')
connection = { apiKey: 'local-key' }
await copy('Copy API key')
assert.equal(alert(), '', 'A successful key copy clears the error')
assert.deepEqual(clipboard, ['local-key'])
api.writeClipboard = async () => ({ ok: false })
await copy('Copy URL')
assert.equal(alert(), 'The URL could not be copied; try again after loading a model.', 'A failed URL copy still names the URL')
hook.cleanup()
console.log('A failed API key copy explains the missing connection instead of the URL.')
