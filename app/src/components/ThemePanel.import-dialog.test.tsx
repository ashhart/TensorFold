import assert from 'node:assert/strict'
import { find, harness, jsx, load, text } from './reading/reading-test-harness'

// Theme import uses an in-app dialog instead of window.prompt (which Electron does not provide).
const hooks = harness(), saves: any[] = []
const palette = { accent: '#123456', bg: '#ffffff' }
const state: any = { settings: { theme: 'light', preset: 'tensorfold', light: { ...palette }, dark: { ...palette }, pointerCursors: false, doomTodos: true }, resolvedTheme: 'light', saveSettings: async (next: any) => { saves.push(next); state.settings = next } }
const promptCalls: unknown[] = []
Object.assign(globalThis, { window: { prompt: (...args: unknown[]) => { promptCalls.push(args); return null } } })
const { ThemePanel, parseThemePalette } = load('src/components/ThemePanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string, params?: Record<string, unknown>) => source.replace(/\{(\w+)\}/g, (_, key) => String(params?.[key] ?? '')) },
  '../lib/store': { useStore: (select: (input: any) => unknown) => select(state) },
  '../lib/theme': { swatchTextColor: () => '#000' }, '../lib/highlight': { highlight: (value: string) => value },
  '../lib/icons': { Icon: 'icon' }, './ui': { Menu: 'menu', MenuItem: 'menu-item', Segmented: 'segmented', Toggle: 'toggle' },
  '../../shared/theme-presets': { PRESETS: { tensorfold: { light: palette, dark: palette } }, PRESET_LABELS: { tensorfold: 'TensorFold' } },
})
const render = () => { const tree = hooks.render(() => ThemePanel()); hooks.flush(); return tree }
const dialog = (tree: unknown) => find(tree, (node) => node.props?.role === 'dialog')
const buttonIn = (tree: unknown, label: string) => find(tree, (node) => node.type === 'button' && text(node) === label)

assert.equal(parseThemePalette('{"accent":"#abcdef"}')?.accent, '#abcdef')
for (const bad of ['', 'not json', '[]', '{"accent":1}', 'null']) assert.equal(parseThemePalette(bad), null, bad)

let tree = render()
assert.equal(dialog(tree), undefined)
const card = find(tree, (node) => typeof node.props?.onImport === 'function')
card.props.onImport()
tree = render()
assert.equal(promptCalls.length, 0, 'window.prompt is never used')
assert.match(text(dialog(tree)), /Paste light theme JSON/)
assert.equal(buttonIn(dialog(tree), 'Import').props.disabled, true, 'Import stays disabled until the text is a palette')
find(dialog(tree), (node) => node.type === 'textarea').props.onChange({ target: { value: 'not json' } })
tree = render()
assert.equal(buttonIn(dialog(tree), 'Import').props.disabled, true)
find(dialog(tree), (node) => node.type === 'textarea').props.onChange({ target: { value: '{"accent":"#abcdef"}' } })
tree = render()
buttonIn(dialog(tree), 'Import').props.onClick()
tree = render()
assert.equal(dialog(tree), undefined, 'the dialog closes after Import')
assert.equal(saves.at(-1)?.light.accent, '#abcdef')
assert.equal(saves.at(-1)?.preset, 'custom')

card.props.onImport()
tree = render()
buttonIn(dialog(tree), 'Cancel').props.onClick()
tree = render()
assert.equal(dialog(tree), undefined)
assert.equal(saves.length, 1, 'Cancel applies nothing')
console.log('PASS theme import uses an in-app dialog and applies only a valid pasted palette')
