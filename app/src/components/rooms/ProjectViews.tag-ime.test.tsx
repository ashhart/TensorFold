import assert from 'node:assert/strict'
import * as projectTags from '../../lib/project-tags'
import { find, harness, jsx, load, text } from '../reading/reading-test-harness'

const page = harness(), editor = harness()
let active = page
// Hook calls go to the harness of the component being rendered; the page and the editor keep separate state.
const react: any = { ...page.hooks }
for (const name of ['useState', 'useRef', 'useMemo', 'useId', 'useEffect']) react[name] = (...args: unknown[]) => (active.hooks as any)[name](...args)
const updates: unknown[] = []
const saves: unknown[] = []
const project = { id: 'project-fixture', name: 'Fixture', tags: ['work'], cwd: '/fixture/project', updatedAt: 1 }
const state: any = {
  projects: [project], rooms: [], tickets: [], threads: [], settings: { tagColors: {}, providers: [] },
  createRoom() {}, openRoom() {}, archiveItem() {}, newThread() {}, newChat() {}, openThread() {},
  updateProject: async (id: string, patch: unknown) => { updates.push([id, patch]) },
  saveSettings: async (next: unknown) => { saves.push(next) },
}
const useStore = Object.assign((select: (current: any) => unknown) => select(state), { getState: () => state })
const { ProjectView } = load('src/components/rooms/ProjectViews.tsx', {
  react, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  '../../lib/store': { useStore }, '../../lib/format': { relativeTime: () => 'now', shortPath: (value: string) => value }, '../../lib/ipc': { api: {} },
  '../../lib/icons': { Icon: 'icon' }, '../ui': { Button: 'ui-button', Segmented: 'ui-segmented', Toggle: 'ui-toggle' },
  '../Board': { Board: 'board' }, '../FileExplorer': { FileExplorer: 'files' }, '../MemoryEntries': { MemoryEntries: 'memory' }, '../ProjectSkills': { ProjectSkills: 'skills' },
  '../../lib/policy': { allowedProviders: () => [] }, '../../lib/provider-accounts': { providerAccountChoices: () => [] }, '../../lib/project-tags': projectTags,
  './helpers': { Avatar: 'avatar', ROOM_STATE_LABEL: {} }, '../terminals/TerminalsTab': { TerminalsTab: 'terminals' },
})
const tagEditor = find(page.render(() => ProjectView({ id: project.id })), (node) => node.type?.name === 'ProjectTagEditor')
assert.ok(tagEditor, 'The project header renders the tag editor')
active = editor
const render = () => editor.render(() => tagEditor.type(tagEditor.props))
const field = () => find(render(), (node) => node.type === 'input')
const key = (name: string, composing: { isComposing?: boolean; keyCode?: number } = {}) => field().props.onKeyDown({ key: name, keyCode: composing.keyCode ?? 0, nativeEvent: { isComposing: composing.isComposing ?? false, keyCode: composing.keyCode ?? 0 } })
const open = () => find(render(), (node) => node.type === 'button' && text(node) === 'Tag').props.onClick()

open()
field().props.onChange({ target: { value: 'ねこ' } })
key('Enter', { isComposing: true })
assert.deepEqual(updates, [], 'Enter that confirms an IME candidate does not add the half-composed tag')
assert.equal(field()?.props.value, 'ねこ', 'The tag field stays open with its text')
key('Escape', { isComposing: true })
assert.equal(field()?.props.value, 'ねこ', 'Escape that dismisses an IME candidate keeps the tag field')
key('Enter', { keyCode: 229 })
assert.deepEqual(updates, [], 'A 229 composition Enter does not add the tag')

field().props.onChange({ target: { value: '猫' } })
key('Enter')
assert.deepEqual(updates, [[project.id, { tags: ['work', '猫'] }]], 'Enter after composition adds the finished tag')
assert.equal(field(), undefined, 'Adding the tag closes the field')
open()
field().props.onChange({ target: { value: 'draft' } })
key('Escape')
assert.equal(field(), undefined, 'Escape outside composition cancels the tag')
assert.equal(updates.length, 1)
console.log('Project tags wait for IME composition before adding or cancelling')
