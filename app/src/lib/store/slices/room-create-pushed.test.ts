import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { enqueueRoomMutation, enqueueWorkspaceMutation } from '../shared/queue'
import { owningRemoteHostIdForTicket, remoteHostIdForRoom } from '../shared/remote-host'
import { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision } from '../shared/proxy-state'

const hostRoom = (id: string) => ({ id, projectId: 'project-1', name: 'Planning', problem: '', seats: [], events: [], finalText: '', state: 'created', createdAt: 5, updatedAt: 5 })

// Mounts the real rooms slice; the host reply is a fake that, like remote:createRoom, pushes room:update first.
function mount(hostId: string | null, pushFirst: boolean) {
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  const create = async (room: any) => {
    if (pushFirst) state.applyRoomUpdate(room)
    return room
  }
  const api = {
    createRoom: async (_projectId: string, name: string) => create({ ...hostRoom('room-new'), name }),
    createRemoteOrchestratorRoom: async (host: string, _projectId: string, name: string) => create({ ...hostRoom('room-new'), name, orchestratorHostId: host }),
  }
  const { roomsSlice } = load('src/lib/store/slices/roomsSlice.ts', {
    '../../ipc': { api }, '../shared/queue': { enqueueRoomMutation, enqueueWorkspaceMutation },
    '../shared/remote-host': { owningRemoteHostIdForTicket, remoteHostIdForProject: () => hostId, remoteHostIdForRoom },
    '../shared/model-policy': { defaultRoomSeats: () => [], roomProblemFromTicket: () => '', runErrorMessage: (e: any) => String(e?.message ?? e) },
    '../shared/merge': { mergeRoomSnapshot: () => { throw new Error('not used') } },
    '../shared/proxy-state': { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision },
  })
  const older = { ...hostRoom('room-old'), updatedAt: 1 }
  state = { ...roomsSlice(set, () => state), projects: [{ id: 'project-1' }], rooms: [older], view: { name: 'project', id: 'project-1' }, notice: null }
  return () => state
}

// A room created on an Orchestrator is listed once, although its room:update push arrived before the reply.
{
  const store = mount('orch-1', true)
  const room = await store().createRoom('project-1', 'Planning')
  assert.deepEqual(store().rooms.map((item: any) => item.id), ['room-new', 'room-old'], 'The new room is not listed twice')
  assert.equal(store().rooms[0].orchestratorHostId, 'orch-1')
  assert.deepEqual(store().view, { name: 'room', id: room.id })
  assert.equal(store().notice, null)
}

// Controls: without an early push, local and remote creates still put the new room first and open it.
for (const hostId of [null, 'orch-1']) {
  const store = mount(hostId, false)
  await store().createRoom('project-1', '')
  assert.deepEqual(store().rooms.map((item: any) => item.id), ['room-new', 'room-old'])
  assert.equal(store().rooms[0].name, 'New room')
  assert.deepEqual(store().view, { name: 'room', id: 'room-new' })
}

console.log('rooms: a created room is listed once when its room:update push lands before the reply')
