import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { enqueueWorkspaceMutation } from '../shared/queue'
import { owningRemoteHostIdForTicket, projectRecordHostId, remoteHostIdForRoom, remoteHostIdForThread } from '../shared/remote-host'
import { archiveOriginHostId, mergeArchiveSnapshots, mergeThreadLists } from '../shared/merge'
import { clearPendingAgentEvents, mergeOriginBoundRecords, projectedHostId, projectedProjectHostId, projectionOriginsMatch, removeProjectOwnedProxyState } from '../shared/proxy-state'

const empty = () => ({ projects: [], threads: [], rooms: [], tickets: [] })
const project = { id: 'project-a', name: 'Project A', cwd: '/work/a', createdAt: 1, updatedAt: 1 }
const thread = (id: string, hostId: string | null = null, extra = {}) => ({ id, title: id, kind: 'task', projectId: 'project-a', cwd: '/work', status: 'idle', apiMessages: [], timeline: [], createdAt: 1, updatedAt: 1, ...(hostId ? { orchestratorHostId: hostId } : {}), ...extra })
const room = (id: string, hostId: string | null = null) => ({ id, projectId: 'project-a', name: id, problem: '', seats: [], events: [], finalText: '', state: 'ready', createdAt: 1, updatedAt: 1, ...(hostId ? { orchestratorHostId: hostId } : {}) })
const ticket = (id: string, hostId: string | null = null) => ({ id, projectId: 'project-a', roomId: null, title: id, status: 'todo', createdAt: 1, updatedAt: 1, ...(hostId ? { orchestratorHostId: hostId } : {}) })
const ids = (items: { id: string }[]) => items.map((item) => item.id).sort()

// Mounts the real archives slice; the fake host lists only this machine's records, as threads:get does.
function mount(kind: 'thread' | 'room' | 'ticket') {
  const archived = { ...empty(), [`${kind}s`]: [kind === 'thread' ? thread('old-thread', null, { archivedAt: 5 }) : kind === 'room' ? { ...room('old-room'), archivedAt: 5 } : { ...ticket('old-ticket'), archivedAt: 5 }] }
  const api = {
    getArchives: async () => empty(), restoreItem: async () => undefined, getProjects: async () => [project],
    getThreads: async () => [thread('local-thread'), ...(kind === 'thread' ? [thread('old-thread')] : [])],
    getRooms: async () => [room('local-room'), ...(kind === 'room' ? [room('old-room')] : [])],
    getTickets: async () => [ticket('local-ticket'), ...(kind === 'ticket' ? [ticket('old-ticket')] : [])],
  }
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
    ...archivesSlice(set, () => state), settings: { remoteOrchestrators: [] }, archives: archived, notice: null, view: { name: 'home' },
    projects: [project],
    threads: [thread('local-thread'), thread('deleted-thread'), thread('remote-thread', 'host-1'), thread('local-thread', 'host-1')],
    rooms: [room('local-room'), room('remote-room', 'host-1')],
    tickets: [ticket('local-ticket'), ticket('remote-ticket', 'host-1')],
  }
  return () => state
}

// Restoring a local item keeps the remote Orchestrator's threads, rooms and tickets, which the host never lists.
for (const kind of ['thread', 'room', 'ticket'] as const) {
  const state = mount(kind)
  await state().restoreItem(kind, `old-${kind}`)
  assert.deepEqual(ids(state().threads), kind === 'thread' ? ['local-thread', 'old-thread', 'remote-thread'] : ['local-thread', 'remote-thread'])
  assert.deepEqual(ids(state().rooms), kind === 'room' ? ['local-room', 'old-room', 'remote-room'] : ['local-room', 'remote-room'])
  assert.deepEqual(ids(state().tickets), kind === 'ticket' ? ['local-ticket', 'old-ticket', 'remote-ticket'] : ['local-ticket', 'remote-ticket'])
  assert.equal(state().threads.find((item: any) => item.id === 'remote-thread').orchestratorHostId, 'host-1')
  assert.deepEqual(state().archives[`${kind}s`], [])
  assert.equal(state().notice, null)
}

console.log('archives: restoring a local item keeps remote Orchestrator records')
