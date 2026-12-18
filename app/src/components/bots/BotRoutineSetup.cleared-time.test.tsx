import assert from 'node:assert/strict'
import * as routines from '../../../shared/personal-routines'
import * as catalog from '../../../shared/connector-catalog'
import * as trust from '../../../shared/provider-trust'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'

const empty = { sources: [] }
const settings = { uiPreferences: { locale: 'en' }, providers: [{ id: 'local-provider', kind: 'local', source: 'tensorfold' }],
  email: { sources: [{ id: 'inbox', label: 'Work inbox', enabled: true }] }, slack: empty, discord: empty, mattermost: empty, matrix: empty, googlechat: empty, whatsapp: empty, calendar: empty, documents: empty }
const created: any[] = [], views: unknown[] = []
const state = { settings, createAutomation: async (config: any) => { created.push(config); return { id: `routine-${created.length}` } }, updateAutomation: async () => {}, runAutomation: async () => {}, setView: (view: unknown) => { views.push(view) } }
const useStore = Object.assign((selector: (input: typeof state) => unknown) => selector(state), { getState: () => state })
const hooks = harness()
const { BotRoutineSetup } = load('src/components/bots/BotRoutineSetup.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../shared/personal-routines': routines, '../../../shared/connector-catalog': catalog,
  '../../../shared/provider-trust': trust, '../../lib/store': { useStore }, '../ui': { Button: 'button', Input: 'input' },
})
const bot = { id: 'bot-1', name: 'Briefer', providerId: 'local-provider', providerAccountId: null, model: 'local-model' }
let closed = 0
const render = () => { const tree = hooks.render(() => BotRoutineSetup({ bot, onClose: () => { closed++ } })); hooks.flush(); return tree }
const control = (test: (node: any) => boolean) => { const node = find(render(), test); assert.ok(node, 'control is rendered'); return node }
const save = async () => { control((node) => node.type === 'button' && text(node) === 'Save disabled').props.onClick(); await settle() }

control((node) => node.props?.type === 'checkbox').props.onChange({ target: { checked: true } })
control((node) => node.props?.type === 'time').props.onChange({ target: { value: '' } })
await save()
assert.deepEqual([...created], [], 'A cleared daily time does not save a midnight routine')
assert.equal(closed, 0)
const alert = nodes(render()).find((node) => node.props?.role === 'alert')
assert.ok(alert, 'The invalid time is reported')
assert.match(text(alert), /Choose a valid daily time\./)

control((node) => node.props?.type === 'time').props.onChange({ target: { value: '07:30' } })
await save()
assert.equal(created.length, 1)
assert.equal(created[0].atHour, 7); assert.equal(created[0].atMinute, 30); assert.equal(created[0].enabled, false)
assert.equal(closed, 1); assert.deepEqual(views, [{ name: 'automations' }])
console.log('PASS a cleared routine time is refused instead of saved as midnight; a chosen time still saves')
