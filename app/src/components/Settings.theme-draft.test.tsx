import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'
import { createSettingsDraftPersistence } from '../lib/settings-draft'

const hooks = harness()
const palette = (ink: string) => ({ bg: '#ffffff', ink })
const saves: any[] = []
const state: any = {
  settings: { theme: 'light', preset: 'paper', light: palette('#111111'), dark: palette('#eeeeee'), marker: 'saved' },
  saveSettings: async (next: any) => { saves.push(next); state.settings = { ...next }; return state.settings },
  purgeLocalMemory: async () => ({}), setView() {}, updateStatus: null, checkForUpdates: async () => {}, openUpdateDownload() {},
}
const useStore = Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state })
const groups = [{ id: 'ai', label: 'AI & Models', sections: [{ id: 'models', label: 'Models & Accounts', desc: 'Sources', icon: 'cpu' }] }]
const placeholder = () => null, ModelsSettings = () => null
const imports: Record<string, unknown> = {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../lib/store': { SETTINGS_SECTION_REQUEST_EVENT: 'settings-section', useStore, consumeSettingsSection: () => null },
  '../lib/update-safety': { registerUpdatePreparationBlocker: () => () => {} }, '../lib/settings-draft': { createSettingsDraftPersistence },
  '../lib/icons': { Icon: placeholder }, './ui': { Button: 'button' },
  './settings/shared': { ALL_SETTINGS_SECTIONS: groups[0].sections, SETTINGS_GROUPS: groups, groupOfSection: () => groups[0], Section: placeholder, SettingsPane: placeholder },
}
for (const name of ['WorkspaceBackupPanel', 'ThemePanel', 'SkillsCommands', 'RuntimeSettings', 'OrchestratorSettings', 'VoiceSettings', 'ModelsSettings', 'SecuritySettings', 'ConnectorsSettings', 'PersonaSettings', 'ReadinessSettings', 'AppSettings', 'ModelFoldersSettings', 'EngineAdvancedSettings', 'PhoneSettings']) {
  const directory = name === 'WorkspaceBackupPanel' ? 'workspace-backup/' : ['ThemePanel', 'SkillsCommands'].includes(name) ? '' : 'settings/'
  imports[`./${directory}${name}`] = { [name]: name === 'ModelsSettings' ? ModelsSettings : placeholder }
}
for (const name of ['useProviderSettings', 'useConnectorSources', 'useBotConnectors', 'useRemoteSecurity']) imports[`./settings/${name}`] = { [name]: () => ({}) }
Object.assign(globalThis, { window: { addEventListener() {}, removeEventListener() {} }, localStorage: { getItem: () => null, setItem() {} } })

const { Settings } = load('src/components/Settings.tsx', imports)
const render = () => { hooks.render(() => Settings({ initialSection: 'models' })); hooks.flush(); return hooks.render(() => Settings({ initialSection: 'models' })) }
const ctx = () => { const node = find(render(), (item) => item.type === ModelsSettings); assert.ok(node, 'models section'); return node.props.ctx }
const button = (label: string) => find(render(), (item) => item.type === 'button' && text(item) === label)

ctx().setDraft((draft: any) => ({ ...draft, marker: 'typed' }))
assert.ok(button('Save draft'), 'the unsaved edit opens the draft banner')
await state.saveSettings({ ...state.settings, theme: 'dark', preset: 'custom', dark: palette('#abcdef') })
assert.equal(ctx().draft.marker, 'typed', 'An appearance change keeps the unsaved edit in the draft')
button('Save draft').props.onClick(); await settle()
const saved = saves.at(-1)
assert.deepEqual([saved.theme, saved.preset, saved.dark, saved.marker], ['dark', 'custom', palette('#abcdef'), 'typed'],
  'Saving the draft keeps an appearance change made while it had unsaved edits')
assert.equal(button('Save draft'), undefined, 'the saved draft closes its banner')

await state.saveSettings({ ...state.settings, marker: 'changed elsewhere', theme: 'system' })
assert.deepEqual([ctx().draft.marker, ctx().draft.theme], ['changed elsewhere', 'system'], 'A clean draft still follows every saved setting')
console.log('PASS saving a settings draft keeps an appearance change made while it was open')
