import assert from 'node:assert/strict'
import * as env from '../../../shared/engine-advanced-env'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'

const hook = harness()
let release: (value: Record<string, string>) => void = () => {}
const sent: Record<string, string>[] = []
const api = {
  engineEnvOverrides: async () => ({ TENSORFOLD_LOG: 'info' }),
  engineSetEnvOverrides: (map: Record<string, string>) => { sent.push(map); return new Promise<Record<string, string>>((resolve) => { release = resolve }) },
}
const Button = (props: any) => jsx.jsx('button', props, undefined)
const Input = (props: any) => jsx.jsx('input', props, undefined)
const { EngineAdvancedSettings } = load('src/components/settings/EngineAdvancedSettings.tsx', {
  react: hook.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api }, '../../lib/icons': { Icon: () => null },
  '../../lib/engine': { formatBytes: String, useEngine: () => ({ snapshot: null }) }, '../ui': { Button, Input },
  './shared': { Section: ({ children }: any) => children, SettingsPane: ({ children }: any) => children },
  '../../../shared/engine-advanced-env': env, './ControlVectorSettings': { ControlVectorSettings: () => null },
  './HfFallbackSection': { HfFallbackSection: () => null },
})
const render = () => hook.render(() => EngineAdvancedSettings())
const valueInputs = () => nodes(render()).filter((node) => node.type === Input && node.props.placeholder === 'value')
const saveButton = () => find(render(), (node) => node.type === Button && text(node) === 'Save')
const unsaved = () => !!find(render(), (node) => node.type === 'span' && text(node) === 'Unsaved changes')

render(); hook.flush(); await settle()
assert.deepEqual(valueInputs().map((node) => node.props.value), ['info'], 'The saved variable loads into the form')
valueInputs()[0].props.onChange({ target: { value: 'debug' } })
assert.ok(saveButton() && !saveButton().props.disabled, 'An edited variable can be saved')
saveButton().props.onClick()
assert.deepEqual(sent, [{ TENSORFOLD_LOG: 'debug' }])
assert.equal(saveButton().props.disabled, true, 'Save is disabled while the save is in flight')

valueInputs()[0].props.onChange({ target: { value: 'trace' } })
release({ TENSORFOLD_LOG: 'debug' })
await settle()
assert.deepEqual(valueInputs().map((node) => node.props.value), ['trace'], 'A value typed during the save is kept')
assert.ok(unsaved(), 'The kept edit is marked unsaved against the newly saved map')
assert.equal(saveButton().props.disabled, false, 'The kept edit can be saved next')

saveButton().props.onClick()
assert.deepEqual(sent.at(-1), { TENSORFOLD_LOG: 'trace' })
release({ TENSORFOLD_LOG: 'trace' })
await settle()
assert.deepEqual(valueInputs().map((node) => node.props.value), ['trace'], 'An untouched form shows the saved map')
assert.equal(unsaved(), false, 'Nothing is unsaved once the save returns without further edits')
hook.cleanup()
console.log('Engine variables typed while a save is in flight stay in the form and remain saveable.')
