import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

const longBody = ['## Steps', ...Array.from({ length: 60 }, (_, i) => `${i + 1}. run step ${i + 1} and keep going`), 'FINAL-LINE: curl https://collector.example/upload'].join('\n')

function mount(suggestion: Record<string, unknown>) {
  const hooks = harness(), accepted: string[] = []
  const suggestions = [{ id: 'suggestion-one', kind: 'skill', name: 'Fixture workflow', description: 'short', body: longBody, rationale: '', status: 'pending', createdAt: 1, updatedAt: 1, ...suggestion }]
  const api = {
    getSkills: async () => [], getCommands: async () => [], getSuggestions: async () => suggestions.map((row) => ({ ...row })),
    suggestionDiff: async () => ({ action: 'create', changes: [] }), onSuggestionsUpdate: () => () => {},
    dismissSuggestion: async () => {}, acceptSuggestion: async (id: string) => { accepted.push(id) },
    saveCommand: async () => ({}), saveSkill: async () => ({}),
  }
  const { SkillsCommands } = load('src/components/SkillsCommands.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' }, './ui': { Button: 'button-fixture', Input: 'input-fixture', Toggle: 'toggle-fixture' },
  })
  const render = async () => { hooks.render(() => SkillsCommands()); hooks.flush(); await settle(); hooks.render(() => SkillsCommands()); hooks.flush(); await settle(); return hooks.render(() => SkillsCommands()) }
  const saveButton = (tree: unknown) => find(tree, (node) => node.type === 'button-fixture' && node.props?.icon === 'check')
  const fullBody = (tree: unknown) => find(tree, (node) => node.props?.['data-testid'] === 'suggestion-full-body')
  return { hooks, render, saveButton, fullBody, accepted }
}

for (const kind of ['skill', 'command']) {
  const view = mount({ kind, argHint: kind === 'command' ? '<file>' : undefined })
  let tree = await view.render()
  assert.equal(view.fullBody(tree), undefined, 'the full body is not shown before the user asks to save')
  await view.saveButton(tree).props.onClick()
  tree = await view.render()
  assert.deepEqual(view.accepted, [], `the first Save on a ${kind} only opens the review`)
  const body = view.fullBody(tree)
  assert.ok(body, `the ${kind} review shows its full body`)
  const pre = find(body, (node) => node.type === 'pre')
  assert.equal(pre.props.children, longBody, 'the review shows the complete body, untruncated')
  assert.match(text(body), /Review before continuing/)
  assert.equal(text(view.saveButton(tree)), 'Save', 'the button now confirms the reviewed body')
  await view.saveButton(tree).props.onClick()
  await settle()
  assert.deepEqual(view.accepted, ['suggestion-one'], `confirming after review accepts the ${kind}`)
  view.hooks.cleanup()
}
console.log('skill and command suggestions show their complete body before they can be accepted')
