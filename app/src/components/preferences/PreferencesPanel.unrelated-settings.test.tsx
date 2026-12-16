import * as languages from '../../../shared/languages'
import { authoredText, interfaceLanguages } from '../../lib/preferences/language-packs'
import assert from 'node:assert/strict'
import { find, harness, jsx, load } from '../reading/reading-test-harness'
import { normalizeUiPreferences, DEFAULT_UI_PREFERENCES, UI_SCALES } from '../../lib/preferences/model'
import { translate } from '../../lib/preferences/catalogue'

const hooks = harness()
const state: any = { settings: { uiPreferences: { ...DEFAULT_UI_PREFERENCES }, desktopMode: 'full' }, saveSettings: async () => {} }
const useStore = Object.assign((select: any) => select(state), { getState: () => state })
const { PreferencesPanel } = load('src/components/preferences/PreferencesPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/store': { useStore }, '../../lib/preferences/model': { normalizeUiPreferences, DEFAULT_UI_PREFERENCES, UI_SCALES },
  '../../lib/preferences/catalogue': { translate }, '../settings/shared': { Section: 'section' }, '../../../shared/languages': languages,
  '../../lib/preferences/language-packs': { authoredText, interfaceLanguages },
})
const render = () => { const tree = hooks.render(() => PreferencesPanel({})); hooks.flush(); return tree }
const select = (tree: unknown, value: string) => find(tree, (node) => node.type === 'select' && node.props.value === value)
render()
select(render(), 'en').props.onChange({ target: { value: 'es' } })
select(render(), 'comfortable').props.onChange({ target: { value: 'compact' } })
state.settings = { ...state.settings, desktopMode: 'minimal' }
render()
let tree = render()
assert.ok(select(tree, 'es'), 'Changing another setting, such as the desktop mode, keeps the unsaved language choice')
assert.ok(select(tree, 'compact'), 'and the other unsaved preference edits')
state.settings = { ...state.settings, uiPreferences: { ...DEFAULT_UI_PREFERENCES, chatScale: UI_SCALES[UI_SCALES.length - 1] } }
render()
tree = render()
assert.ok(select(tree, 'en'), 'a change to the saved preferences still replaces the draft')
assert.ok(select(tree, 'comfortable'))
console.log('PASS an unrelated settings change keeps unsaved interface preference edits')
