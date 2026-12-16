import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import * as queue from '../shared/queue'
import * as remoteHost from '../shared/remote-host'
import * as proxyState from '../shared/proxy-state'

const hosted = (id: string, orchestratorId: string | null): any => ({
  id, name: 'Project', cwd: '', mode: 'solo', createdAt: 1, updatedAt: 2,
  executionTarget: orchestratorId ? 'orchestrator' : 'local', orchestratorId,
})

// Mounts the real projects slice on a minimal store; only the host calls are fakes.
function mount(project: any, api: Record<string, (...args: any[]) => Promise<any>>) {
  const { projectsSlice } = load('src/lib/store/slices/projectsSlice.ts', {
    '../../ipc': { api }, '../shared/queue': queue, '../shared/remote-host': remoteHost, '../shared/proxy-state': proxyState,
  })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  state = { ...projectsSlice(set, () => state), projects: [project], threads: [], rooms: [], tickets: [], view: { name: 'home' }, notice: null, settings: null }
  return { state: () => state, project: () => state.projects.find((item: any) => item.id === project.id) }
}

// Moving a project from an Orchestrator to this Mac archives the host copy, which pushes a tombstone mid-switch.
{
  const store = mount(hosted('p-move', 'host-a'), {
    deleteRemoteOrchestratorProject: async (hostId: string, id: string) => {
      const tombstone = { ...hosted(id, hostId), archivedAt: 5 }
      store.state().applyProjectUpdate(tombstone)
      return tombstone
    },
    setProjectExecutionTarget: async (id: string) => hosted(id, null),
  })
  await store.state().updateProject('p-move', { executionTarget: 'local' })
  assert.equal(store.state().notice, null, 'the old host tombstone is not reported as an id collision')
  assert.equal(store.project()?.executionTarget, 'local', 'the moved project stays listed on this Mac')
}

// A live record from another origin is still refused and reported.
{
  const store = mount(hosted('p-clash', null), {})
  store.state().applyProjectUpdate({ ...hosted('p-clash', 'host-b'), name: 'Other' })
  assert.equal(store.project()?.name, 'Project')
  assert.match(store.state().notice?.message ?? '', /id collision for p-clash/)
}

// A tombstone from the project's own origin still removes it.
{
  const store = mount(hosted('p-gone', 'host-c'), {})
  store.state().applyProjectUpdate({ ...hosted('p-gone', 'host-c'), archivedAt: 9 })
  assert.equal(store.project(), undefined)
  assert.equal(store.state().notice, null)
}

console.log('projects: moving a project off an Orchestrator reports no id collision')
