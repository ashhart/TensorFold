import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, text } from '../reading/reading-test-harness'

const provider = { id: 'provider-one', name: 'Provider one', models: ['model-a'], defaultAccountId: null }
const state = { settings: { uiPreferences: { locale: 'en' }, providers: [provider], agentPresets: [], reasoningEffort: undefined }, projects: [{ id: 'project-one' }] }
const useStore = Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state })
const hooks = harness()
const helpers = {
  FAN_OUT_OPTIONS: [], FILE_TOOL_VERB: {}, Avatar: 'avatar', isActiveRunState: () => false, seatModelChoice: () => '',
  ROLE_PROFILES: [{ id: 'builder', name: 'builder', role: 'Engineer', lane: 'development', label: 'Builder' }],
  availableSeatName: (name: string) => name, modelChoiceValue: (...parts: unknown[]) => parts.join('|'), parseModelChoice: () => null,
  pickProvider: (providers: (typeof provider)[]) => ({ provider: providers[0], providerAccountId: null, model: 'model-a' }),
}
const { RoomAgentsSection } = load('src/components/rooms/RoomAgentsSection.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '), '../../lib/store': { useStore },
  '../../lib/format': { basename: (value: string) => value, relativeTime: () => '' }, '../../lib/icons': { Icon: 'icon' }, '../../lib/fileicon': { FileGlyph: 'file-glyph' },
  '../ui': { Button: 'button', Input: 'input' }, '../../lib/policy': { allowedProviders: (providers: unknown[]) => providers, projectDefaultModel: () => ({ providerId: 'provider-one', model: 'model-a' }) },
  '../../lib/provider-accounts': { accountLabel: () => null, modelDisplayName: (_: unknown, model: string) => model, providerAccountChoices: (item: typeof provider) => [{ id: null, models: item.models }], providerModelGroups: () => [] },
  '../../lib/room-agent-tree': { buildRoomAgentTree: () => [] }, './helpers': helpers, '../ReasoningEffortSelect': { ReasoningEffortSelect: 'effort-select', effortForModel: (value: unknown) => value },
})
const room = { id: 'room-one', projectId: 'project-one', events: [], seats: [{ id: 'seat-one', name: 'planner', role: 'Planner', providerId: 'provider-one', model: 'model-a' }] }
const tree = hooks.render(() => RoomAgentsSection({ room, providers: [provider], tickets: [], running: false, adding: true, setAdding: () => {}, setSeats: () => {} }))
const addSeat = find(tree, (node) => typeof node.type === 'function' && node.type.name === 'AddSeat')
assert.ok(addSeat, 'the Add agent form is shown')

const added: { name: string }[] = []
const onAdd = (seat: { name: string }) => { added.push(seat) }
const render = () => { const view = hooks.render(() => addSeat.type({ ...addSeat.props, onAdd })); hooks.flush(); return view }
const nameInput = (view: unknown) => find(view, (node) => node.type === 'input' && node.props.placeholder === 'Name (e.g. architect)')
const addButton = (view: unknown) => find(view, (node) => node.type === 'button' && text(node) === 'Add agent')

for (const typed of ['planner', 'Planner', ' PLANNER ']) {
  nameInput(render()).props.onChange({ target: { value: typed } })
  const view = render()
  assert.equal(addButton(view).props.disabled, true, `Add agent is disabled for "${typed}", which names an agent already in the room`)
  addButton(view).props.onClick()
  assert.deepEqual(added, [], `no second agent named "${typed}" is added`)
  assert.ok(nodes(view).some((node) => node.props?.role === 'alert' && /already in this room/.test(text(node))), 'the form says why')
}

nameInput(render()).props.onChange({ target: { value: 'reviewer' } })
const view = render()
assert.equal(addButton(view).props.disabled, false)
assert.equal(nodes(view).some((node) => node.props?.role === 'alert'), false)
addButton(view).props.onClick()
assert.deepEqual(added.map((seat) => seat.name), ['reviewer'], 'an agent with a new name is still added')
console.log('A room cannot get two agents with the same name')
