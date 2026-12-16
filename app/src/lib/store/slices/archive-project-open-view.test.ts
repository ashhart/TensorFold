import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { enqueueWorkspaceMutation } from '../shared/queue'
import { owningRemoteHostIdForTicket, projectRecordHostId, remoteHostIdForRoom, remoteHostIdForThread } from '../shared/remote-host'
import { archiveOriginHostId, mergeArchiveSnapshots, mergeThreadLists } from '../shared/merge'
import { clearPendingAgentEvents, mergeOriginBoundRecords, projectedHostId, projectedProjectHostId, projectionOriginsMatch, removeProjectOwnedProxyState } from '../shared/proxy-state'

const empty = () => ({ projects: [], threads: [], rooms: [], tickets: [] })
const project = { id: 'project-a', name: 'Project A', cwd: '/work/a', createdAt: 1, updatedAt: 1 }
const other = { id: 'project-b', name: 'Project B', cwd: '/work/b', createdAt: 1, updatedAt: 1 }
const thread = (id: string, projectId: string) => ({ id, title: id, kind: 'task', projectId, cwd: '/work', status: 'idle', apiMessages: [], timeline: [], createdAt: 1, updatedAt: 1 })
const room = (id: string, projectId: string) => ({ id, projectId, name: id, problem: '', seats: [], events: [], finalText: '', state: 'ready', createdAt: 1, updatedAt: 1 })

// Mounts the real archives slice on a minimal store; only the host calls are fakes.
function mount(view: unknown) {
  const api = { archiveItem: async () => empty(), getArchives: async () => empty() }
  const { archivesSlice } = load('src/lib/store/slices/archivesSlice.ts', {
    '../../ipc': { api }, '../shared/queue': { enqueueWorkspaceMutation },
    '../shared/remote-host': { owningRemoteHostIdForTicket, projectRecordHostId, remoteHostIdForRoom, remoteHostIdForThread },
    '../shared/merge': { archiveOriginHostId, mergeArchiveSnapshots, mergeThreadLists },
    '../shared/proxy-state': { clearPendingAgentEvents, mergeOriginBoundRecords, projectedHostId, projectedProjectHostId, projectionOriginsMatch, removeProjectOwnedProxyState },
    '../shared/model-policy': { runErrorMessage: (error: any) => String(error?.message ?? error) },
  })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  state = {
    ...archivesSlice(set, () => state), settings: { remoteOrchestrators: [] }, archives: empty(), notice: null, view,
    projects: [project, other], threads: [thread('thread-a', 'project-a'), thread('thread-b', 'project-b')],
    rooms: [room('room-a', 'project-a')], tickets: [], status: {}, approvals: {}, roomStatus: {}, roomLive: {}, terminals: {}, activeTerminalId: {},
  }
  return () => state
}

async function viewAfterArchivingProjectA(view: unknown) {
  const state = mount(view)
  await state().archiveItem('project', 'project-a')
  assert.deepEqual(state().projects.map((item: { id: string }) => item.id), ['project-b'])
  assert.deepEqual(state().threads.map((item: { id: string }) => item.id), ['thread-b'])
  return state().view
}

// Archiving a project from the sidebar while one of its threads or rooms is open leaves that removed record.
assert.deepEqual(await viewAfterArchivingProjectA({ name: 'thread', id: 'thread-a' }), { name: 'projects' })
assert.deepEqual(await viewAfterArchivingProjectA({ name: 'room', id: 'room-a' }), { name: 'projects' })
assert.deepEqual(await viewAfterArchivingProjectA({ name: 'project', id: 'project-a', tab: 'board' }), { name: 'projects' })

// Views outside the archived project stay where they are.
assert.deepEqual(await viewAfterArchivingProjectA({ name: 'thread', id: 'thread-b' }), { name: 'thread', id: 'thread-b' })
assert.deepEqual(await viewAfterArchivingProjectA({ name: 'home' }), { name: 'home' })

console.log('archives: archiving a project leaves its open thread or room')
