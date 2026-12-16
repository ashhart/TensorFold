import assert from 'node:assert/strict'

const globals = globalThis as any
globals.localStorage = { getItem: () => null, setItem() {}, removeItem() {} }
globals.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} })
globals.addEventListener = () => {}; globals.removeEventListener = () => {}; globals.window = globals
await (await import('../../browser-demo-bootstrap')).prepareBrowserDemo()
const { api } = await import('../../ipc')
const { useStore } = await import('../index')
const settings = await api.getSettings()
const ran: string[] = []
const thread = (id: string, hostId?: string) => ({ id, title: 'Synthetic', kind: 'chat', cwd: '', providerId: null, model: null, status: 'running', createdAt: 1, updatedAt: 1, timeline: [], apiMessages: [], ...(hostId ? { orchestratorHostId: hostId } : {}) })
useStore.setState({
  settings: { ...settings, theme: 'light' },
  projects: [{ id: 'project', name: 'Project' } as any], tickets: [],
  threads: [thread('local'), thread('projected', 'synthetic-host')] as any,
  view: { name: 'thread', id: 'local' },
  addProject: async (name: string) => { ran.push(`project ${name}`) },
  createRoom: async (_projectId: string, name: string) => { ran.push(`room ${name}`) },
  createTicket: async (ticket: { title: string }) => { ran.push(`ticket ${ticket.title}`) },
  saveSettings: async (next: { theme: string }) => { ran.push(`theme ${next.theme}`) },
} as any)
const settle = () => new Promise<void>(resolve => setTimeout(resolve, 0))
const actions = [
  { kind: 'create_project', payload: { name: 'Made' } },
  { kind: 'create_room', payload: { name: 'Made' } },
  { kind: 'create_kanban', payload: { title: 'Made' } },
  { kind: 'open_view', payload: { view: 'settings' } },
]
let n = 0
const add = (threadId: string, appAction: unknown, hostId?: string) => {
  const id = `item-${++n}`
  useStore.getState().applyEvent({ runId: 'synthetic-run', threadId, type: 'item_add', item: { id, kind: 'message', role: 'assistant', text: '', appAction }, ...(hostId ? { orchestratorHostId: hostId } : {}) } as any)
  return id
}

// what the agent on this machine asks for still happens
for (const action of actions) add('local', action)
await settle()
assert.deepEqual(ran, ['project Made', 'room Made', 'ticket Made'])
assert.equal(useStore.getState().view.name, 'settings')

// the same requests from a remote Orchestrator's agent are shown in its thread and run nothing here
ran.length = 0
useStore.setState({ view: { name: 'thread', id: 'projected' } } as any)
for (const action of actions) add('projected', action, 'synthetic-host')
await settle()
assert.deepEqual(ran, [], 'a projected thread creates nothing in this app')
assert.deepEqual(useStore.getState().view, { name: 'thread', id: 'projected' }, 'and does not move its view')
assert.equal(useStore.getState().threads.find((t) => t.id === 'projected')!.timeline.length, actions.length, 'the items themselves are still shown')

// a setting it proposes cannot be applied; the same proposal in a local thread can
const proposal = { kind: 'change_setting', payload: { key: 'theme', value: 'dark' } }
const remoteItem = add('projected', proposal, 'synthetic-host')
await useStore.getState().resolveAppAction('projected', remoteItem, 'apply')
assert.deepEqual(ran, [], 'a projected thread changes no setting of this app')
const localItem = add('local', proposal)
await useStore.getState().resolveAppAction('local', localItem, 'apply')
assert.deepEqual(ran, ['theme dark'])
console.log('PASS app-control actions run for this machine\'s agent only; a remote Orchestrator\'s are shown and never applied')
