import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

function mount(suggestion: Record<string, unknown>, enabled = true) {
  const hooks = harness(), skillSaves: any[] = [], commandSaves: any[] = [], accepted: string[] = []
  let skills: any[] = [{ id: 'skill-one', name: 'Fixture workflow', body: 'Original body', description: '', enabled }]
  let suggestions: any[] = [{ id: 'suggestion-one', kind: 'skill', name: 'Fixture workflow', description: '', body: 'Proposed body', rationale: '', status: 'pending', createdAt: 1, updatedAt: 1, ...suggestion }]
  const api = {
    getSkills: async () => skills.map((skill) => ({ ...skill })),
    getCommands: async () => [],
    getSuggestions: async () => suggestions.map((row) => ({ ...row })),
    suggestionDiff: async () => ({ action: 'update', changes: [{ field: 'body', before: 'Original body', after: 'Proposed body' }] }),
    onSuggestionsUpdate: () => () => {},
    dismissSuggestion: async (id: string) => { suggestions = suggestions.map((row) => row.id === id ? { ...row, status: 'dismissed' } : row) },
    acceptSuggestion: async (id: string) => { accepted.push(id) },
    saveCommand: async (input: any) => { commandSaves.push(input); return { id: 'command-one', ...input } },
    saveSkill: async (input: any) => {
      skillSaves.push(input)
      if (input.id) {
        const existing = skills.find((skill) => skill.id === input.id)
        if (!existing) throw new Error('Skill not found.')
        Object.assign(existing, input)
        return existing
      }
      if (skills.some((skill) => skill.name === input.name)) throw new Error(`A skill named "${input.name}" already exists.`)
      const created = { ...input, id: `skill-${skills.length + 1}` }
      skills = [...skills, created]
      return created
    },
  }
  const { SkillsCommands } = load('src/components/SkillsCommands.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' }, './ui': { Button: 'button-fixture', Input: 'input-fixture', Toggle: 'toggle-fixture' },
  })
  const render = async () => { hooks.render(() => SkillsCommands()); hooks.flush(); await settle(); hooks.render(() => SkillsCommands()); hooks.flush(); await settle(); return hooks.render(() => SkillsCommands()) }
  const editFirst = async () => { find(await render(), (node) => node.type === 'button' && text(node) === 'Edit first').props.onClick(); return render() }
  const editor = (tree: unknown) => find(tree, (node) => typeof node.props?.onSave === 'function')
  return { hooks, render, editFirst, editor, skillSaves, commandSaves, accepted, skills: () => skills }
}

const update = mount({ targetSkillId: 'skill-one' })
let tree = await update.editFirst()
find(tree, (node) => node.type === 'textarea').props.onChange({ target: { value: 'Edited improvement' } })
tree = await update.render()
await assert.doesNotReject(() => update.editor(tree).props.onSave(), 'Saving an edited improvement updates its target skill')
assert.equal(update.skillSaves.length, 1)
assert.equal(update.skillSaves[0].id, 'skill-one')
assert.equal(update.skillSaves[0].name, 'Fixture workflow')
assert.equal(update.skillSaves[0].body, 'Edited improvement')
assert.deepEqual(update.skills().map((skill) => [skill.id, skill.body]), [['skill-one', 'Edited improvement']])
assert.deepEqual(update.accepted, [])
assert.equal(update.editor(tree).props.title, 'Edit skill')
assert.equal('enabled' in update.skillSaves[0], false, 'A targeted update leaves the enabled state to the host')
update.hooks.cleanup()

const disabled = mount({ targetSkillId: 'skill-one' }, false)
tree = await disabled.editFirst()
find(tree, (node) => node.type === 'textarea').props.onChange({ target: { value: 'Edited while disabled' } })
tree = await disabled.render()
await disabled.editor(tree).props.onSave()
assert.equal(disabled.skillSaves.length, 1)
assert.equal(disabled.skillSaves[0].id, 'skill-one')
assert.equal('enabled' in disabled.skillSaves[0], false)
assert.deepEqual(disabled.skills().map((skill) => [skill.id, skill.body, skill.enabled]), [['skill-one', 'Edited while disabled', false]], 'Editing an improvement keeps a disabled target disabled')
disabled.hooks.cleanup()

const toggled = mount({ targetSkillId: 'skill-one' })
tree = await toggled.editFirst()
find(tree, (node) => node.type === 'toggle-fixture').props.onChange(false)
await settle()
tree = await toggled.render()
assert.equal(toggled.skills()[0].enabled, false)
find(tree, (node) => node.type === 'textarea').props.onChange({ target: { value: 'Edited after disabling' } })
tree = await toggled.render()
await toggled.editor(tree).props.onSave()
assert.deepEqual(toggled.skillSaves.map((save) => [save.id, save.body]), [['skill-one', undefined], ['skill-one', 'Edited after disabling']])
assert.deepEqual(toggled.skills().map((skill) => [skill.id, skill.body, skill.enabled]), [['skill-one', 'Edited after disabling', false]], 'A target disabled while its editor is open stays disabled')
toggled.hooks.cleanup()

const renamed = mount({ targetSkillId: 'skill-one' })
tree = await renamed.editFirst()
find(tree, (node) => node.type === 'input-fixture' && String(node.props.placeholder).startsWith('Name')).props.onChange({ target: { value: 'Renamed workflow' } })
tree = await renamed.render()
await renamed.editor(tree).props.onSave()
assert.deepEqual(renamed.skills().map((skill) => [skill.id, skill.name]), [['skill-one', 'Renamed workflow']])
renamed.hooks.cleanup()

const fresh = mount({ name: 'Fresh workflow' })
tree = await fresh.editFirst()
assert.equal(fresh.editor(tree).props.title, 'New skill')
await fresh.editor(tree).props.onSave()
assert.equal('id' in fresh.skillSaves[0], false, 'A new skill suggestion stays an ID-less create')
assert.equal(fresh.skillSaves[0].enabled, true, 'A new skill from a suggestion is still created enabled')
assert.deepEqual(fresh.skills().map((skill) => skill.name), ['Fixture workflow', 'Fresh workflow'])
fresh.hooks.cleanup()

const command = mount({ kind: 'command', name: 'fixture-command', argHint: '' })
tree = await command.editFirst()
await command.editor(tree).props.onSave()
assert.equal(command.commandSaves.length, 1)
assert.equal(command.commandSaves[0].prompt, 'Proposed body')
assert.equal(command.skillSaves.length, 0)
command.hooks.cleanup()

const gone = mount({ targetSkillId: 'skill-removed' })
tree = await gone.editFirst()
await assert.rejects(() => gone.editor(tree).props.onSave(), /Skill not found/)
assert.equal(gone.skills().length, 1, 'A deleted target is refused, not recreated')
gone.hooks.cleanup()
console.log('Edit first on a skill improvement saves the existing skill id and keeps its enabled state; new suggestions still create')
