import assert from 'node:assert/strict'
import { find, harness, jsx, load } from './reading/reading-test-harness'

const noop = () => {}
const state: any = {
  threads: [], projects: [], rooms: [], tickets: [], automations: [], jobs: [], pinnedThreadIds: [],
  status: {}, approvals: {}, roomStatus: {}, terminals: {}, activeTerminalId: {},
  view: { name: 'home' }, projectTagFilter: 'all', assistantSource: null, settings: null,
  setAssistantSource: noop, setView: noop, loadTerminals: noop, newTask: noop, newChat: noop, setProjectTagFilter: noop,
  newThread: noop, openNewProject: noop, openProject: noop, renameProject: noop, updateProject: noop, archiveItem: noop,
  createRoom: noop, startTerminal: noop, openTerminal: noop, toggleSidebar: noop, saveSettings: noop,
}
const storage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')

function mount(saved: string | null) {
  const hooks = harness(), writes: [string, string][] = []
  const getItem = (key: string) => key === 'vontra.collapsedProjects' ? saved : null
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, writable: true, value: { getItem, setItem: (key: string, value: string) => { writes.push([key, value]) } } })
  const { Sidebar } = load('src/components/Sidebar.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/store': { useStore: Object.assign((selector: (input: any) => unknown) => selector(state), { getState: () => state }) },
    '../lib/preferences/hooks': { useUiText: () => (key: string) => key },
    './search/search-events': { requestConversationSearch: noop },
    '../lib/ipc': { api: { platform: 'linux' } },
    '../lib/icons': { Icon: 'icon' },
    '../lib/engine': { useEngine: () => ({ snapshot: null }) },
    '../lib/engine-visibility': { engineManagementVisible: () => false },
    './ui': { IconButton: 'icon-button' },
    '../lib/format': { basename: (value: string) => value },
    '../lib/project-tags': { collectTags: () => [], hasUntaggedProjects: () => false, projectMatchesTag: () => true, UNTAGGED_FILTER: 'untagged' },
    '../lib/thread-row': { compactAge: () => '', groupThreads: () => [], threadDiffStats: () => null, threadPlace: () => '', threadRowState: () => 'idle' },
    '../lib/thread-workspace': { effectiveThreadCwd: () => '', effectiveThreadWorkspace: () => null },
    '../lib/terminal-sessions': { terminalSessionKey: () => '' },
    './sidebar/constants': { NEEDS_ATTENTION: new Set() },
    './sidebar/primitives': { NavRow: 'nav-row', SectionTitle: 'section-title' },
    './sidebar/rows': { ThreadRow: 'thread-row' },
    './sidebar/ProjectsSection': { ProjectsSection: 'projects-section' },
    './sidebar/MoreSection': { MoreSection: 'more-section' },
    './sidebar/EngineChip': { EngineChip: 'engine-chip' },
    './sidebar/UpdatePrompt': { UpdatePrompt: 'update-prompt' },
    './sidebar/useBranches': { useBranches: () => ({}) },
  })
  const render = () => { const tree = hooks.render(() => Sidebar()); hooks.flush(); return tree }
  return { hooks, render, writes }
}
const collapsedFor = (saved: string | null) => {
  const sidebar = mount(saved)
  let tree: any
  assert.doesNotThrow(() => { tree = sidebar.render() }, `Saved collapsed projects ${saved} must not stop the sidebar rendering`)
  assert.ok(find(tree, (node) => node.type === 'aside'))
  assert.ok(find(tree, (node) => node.type === 'input' && node.props.id === 'sidebar-search'))
  const collapsed = find(tree, (node) => node.type === 'projects-section').props.collapsed
  assert.ok(collapsed instanceof Set)
  sidebar.hooks.cleanup()
  return [...collapsed]
}

try {
  for (const saved of ['{"legacy":true}', '42', 'true', '"project-one"', '{', null]) assert.deepEqual(collapsedFor(saved), [])
  assert.deepEqual(collapsedFor('["project-one","project-two","project-one"]'), ['project-one', 'project-two'])
  assert.deepEqual(collapsedFor('["project-one",17,null]'), ['project-one'])
} finally {
  if (storage) Object.defineProperty(globalThis, 'localStorage', storage)
  else delete (globalThis as any).localStorage
}
console.log('Wrong-shaped saved sidebar preferences fall back to no collapsed projects; valid ids still collapse')
