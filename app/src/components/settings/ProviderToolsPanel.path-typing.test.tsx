import assert from 'node:assert/strict'
import clsx from 'clsx'
import * as cli from '../../lib/cli-tool-display'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const hooks = harness()
const tools = [
  { id: 'codex', name: 'Codex', command: 'codex', installed: true, state: 'installed', version: '1.2.3' },
  { id: 'cursor', name: 'Cursor', command: 'cursor', installed: true, state: 'installed', version: '2.0.0' },
]
const { ProviderToolsPanel } = load('src/components/settings/ProviderToolsPanel.tsx', {
  clsx, react: hooks.hooks, 'react/jsx-runtime': jsx,
  '../../lib/icons': { Icon: () => null }, '../ui': { Button: 'button', Field: 'label', Input: 'input' },
  '../../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string, params: Record<string, unknown> = {}) => source.replace(/\{(\w+)\}/g, (_, key) => String(params[key] ?? '')) },
  '../../lib/cli-tool-display': cli, '../../lib/ipc': { api: { listCliTools: async () => tools } }, './shared': { Spinner: () => null },
})
const commits: any[] = []
const ctx: any = {
  draft: { providers: [{ id: 'codex-provider', transport: 'codex-cli', cliPath: '' }], cliToolOverrides: {} },
  setDraft: (update: any) => { ctx.draft = typeof update === 'function' ? update(ctx.draft) : update },
  commit: (next: any) => { commits.push(next); ctx.draft = next },
}
const render = () => hooks.render(() => ProviderToolsPanel({ ctx }))
render(); hooks.flush(); await settle()
const toolButton = (name: string) => find(render(), (node) => node.type === 'button' && node.props?.type === 'button' && text(node).startsWith(name))
const field = () => find(render(), (node) => node.type === 'input')
const typeInto = (value: string) => {
  for (const char of value) {
    const input = field()
    assert.ok(input, 'The binary path field is shown')
    input.props.onChange({ target: { value: `${input.props.value}${char}` } })
  }
}
const save = () => {
  const button = find(render(), (node) => node.type === 'button' && text(node) === 'Save')
  assert.ok(button, 'The Save button is shown')
  button.props.onClick()
}
const codexPath = () => ctx.draft.providers.find((provider: any) => provider.transport === 'codex-cli').cliPath

const path = '/opt/Developer Tools/Application Support/codex'
typeInto(path)
assert.equal(field().props.value, path, 'A space typed into the Codex path is kept as the user types')
assert.equal(codexPath(), path, 'The draft keeps the typed Codex path exactly')
typeInto('  ')
assert.equal(field().props.value, `${path}  `, 'Trailing spaces are kept while the user is still typing')
save()
assert.equal(commits.length, 1)
assert.equal(commits[0].providers[0].cliPath, path, 'Save stores the trimmed path')
assert.equal(field().props.value, path, 'The saved path is shown without the trailing spaces')

field().props.onChange({ target: { value: '   ' } })
assert.equal(field().props.value, '', 'A blank path still shows the default placeholder')
save()
assert.equal(commits.at(-1).providers[0].cliPath, '', 'Saving a blank path resets it')

const cursor = toolButton('Cursor')
assert.ok(cursor, 'The Cursor tool row is shown')
cursor.props.onClick()
typeInto('/opt/My Tools/cursor')
assert.equal(field().props.value, '/opt/My Tools/cursor', 'Override paths for other tools keep spaces as before')
assert.equal(ctx.draft.cliToolOverrides.cursor.binaryPath, '/opt/My Tools/cursor')
hooks.cleanup()
console.log('Provider tool binary paths keep typed spaces until Save trims them.')
