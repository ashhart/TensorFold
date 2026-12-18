import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

const hooks = harness()
const created: any[] = []
const state: any = {
  automations: [], settings: { activeProviderId: null, activeProviderAccountId: null, activeModel: null, providers: [] },
  createAutomation: async (draft: any) => { created.push(draft); return { id: `automation-${created.length}`, ...draft } },
}
const useStore = Object.assign((select: (current: any) => unknown) => select(state), { getState: () => state })
const { Automations } = load('src/components/Automations.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  '../lib/store': { useStore }, '../lib/icons': { Icon: 'icon' }, '../lib/format': { relativeTime: () => 'now' },
  './ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Segmented: 'ui-segmented', Toggle: 'ui-toggle' },
  '../lib/provider-accounts': { accountLabel: () => null, modelDisplayName: (_provider: unknown, model: string) => model },
  '../lib/automation-model-select': { modelChoiceValue: () => '', parseModelChoice: () => null, resolveModelSelect: () => ({}) },
  '../lib/automation-intent': { parseAutomationIntent: (text: string) => ({ name: text, prompt: text, scheduleKind: 'manual', mode: 'chat', deliverTo: 'inbox' }) },
  '../../shared/automation-time': { automationTimeZones: () => [], dailyAutomationPreview: () => '', deviceAutomationTimeZone: () => 'UTC', normalizeAutomationTimeZone: (zone: string) => zone },
})
const render = () => hooks.render(() => Automations())
const field = () => find(render(), (node) => node.type === 'ui-input' && typeof node.props.onKeyDown === 'function')
const key = (name: string, composing: { isComposing?: boolean; keyCode?: number } = {}) => field().props.onKeyDown({ key: name, keyCode: composing.keyCode ?? 0, nativeEvent: { isComposing: composing.isComposing ?? false, keyCode: composing.keyCode ?? 0 } })

field().props.onChange({ target: { value: '毎朝九時に受信箱をまと' } })
key('Enter', { isComposing: true })
await settle()
assert.deepEqual([...created], [], 'Enter that confirms an IME candidate does not create an automation')
assert.equal(field().props.value, '毎朝九時に受信箱をまと', 'The description stays in the field while composing')
key('Enter', { keyCode: 229 })
await settle()
assert.deepEqual([...created], [], 'A 229 composition Enter does not create an automation')

field().props.onChange({ target: { value: '毎朝九時に受信箱をまとめる' } })
key('Enter')
await settle()
assert.equal(created.length, 1, 'Enter after composition builds one automation draft')
assert.equal(created[0].prompt, '毎朝九時に受信箱をまとめる')
assert.equal(created[0].enabled, false, 'A built draft still starts disabled for review')
console.log('The automation builder waits for IME composition before creating a draft')
