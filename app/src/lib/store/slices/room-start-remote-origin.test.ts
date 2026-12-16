import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { enqueueRoomMutation, enqueueWorkspaceMutation } from '../shared/queue'
import { owningRemoteHostIdForTicket, remoteHostIdForProject, remoteHostIdForRoom } from '../shared/remote-host'
import { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision } from '../shared/proxy-state'

const hostRoom = (id: string, state = 'running') => ({ id, projectId: 'project-1', name: 'Room', problem: 'Fix it', seats: [], events: [], finalText: '', state, createdAt: 1, updatedAt: 2 })

// Mounts the real rooms slice on a minimal store; only the host calls are fakes.
function mount(room: any, start: (hostId: string | null) => Promise<any>) {
  const calls: string[] = []
  const api = {
    startRoom: () => { calls.push('local start'); return start(null) },
    startRemoteOrchestratorRoom: (hostId: string) => { calls.push(`remote start ${hostId}`); return start(hostId) },
    steerRoom: async () => { calls.push('local steer'); return { id: 'steer-local', createdAt: 3 } },
    steerRemoteOrchestratorRoom: async (hostId: string) => { calls.push(`remote steer ${hostId}`); return { id: 'steer-remote', createdAt: 3 } },
  }
  const { roomsSlice } = load('src/lib/store/slices/roomsSlice.ts', {
    '../../ipc': { api }, '../shared/queue': { enqueueRoomMutation, enqueueWorkspaceMutation },
    '../shared/remote-host': { owningRemoteHostIdForTicket, remoteHostIdForProject, remoteHostIdForRoom },
    '../shared/model-policy': { defaultRoomSeats: () => [], roomProblemFromTicket: () => '', runErrorMessage: (e: any) => String(e?.message ?? e) },
    '../shared/merge': { mergeRoomSnapshot: () => { throw new Error('not used') } },
    '../shared/proxy-state': { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision },
  })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  state = { ...roomsSlice(set, () => state), rooms: [room], notice: null }
  return { calls, state: () => state, room: () => state.rooms.find((item: any) => item.id === room.id) }
}

// A remote start installs the host's room record, which comes back without the Orchestrator it lives on.
{
  const store = mount({ ...hostRoom('room-r', 'idle'), orchestratorHostId: 'orch-1' }, async () => ({ ok: true, room: hostRoom('room-r') }))
  await store.state().startRoom('room-r', 'Fix it')
  assert.deepEqual(store.calls, ['remote start orch-1'])
  assert.equal(store.room().orchestratorHostId, 'orch-1', 'The started room keeps its Orchestrator')
  assert.equal(store.room().state, 'running')
  store.state().applyRoomEvent({ roomId: 'room-r', type: 'status', state: 'done', orchestratorHostId: 'orch-1' })
  assert.equal(store.room().state, 'done', 'Later host events for the room are applied')
  assert.equal(store.state().notice, null, 'No id collision is reported')
  await store.state().steerRoom('room-r', 'Also check the tests')
  assert.deepEqual(store.calls, ['remote start orch-1', 'remote steer orch-1'], 'Later actions still go to the Orchestrator')
}

// A failed remote start marks the room failed and shows why, instead of leaving it queued.
{
  const store = mount({ ...hostRoom('room-f', 'idle'), orchestratorHostId: 'orch-1' }, async () => { throw new Error('Synthetic Orchestrator refusal') })
  await store.state().startRoom('room-f', 'Fix it')
  assert.equal(store.room().state, 'failed', 'The failed start is not left queued')
  assert.equal(store.state().roomStatus['room-f'], 'failed')
  assert.match(store.room().events.at(-1)?.text ?? '', /Synthetic Orchestrator refusal/)
  assert.equal(store.state().notice, null, 'The error is not dropped as an id collision')
}

// Controls: local rooms start locally and are stored as returned.
{
  const store = mount(hostRoom('room-l', 'idle'), async () => ({ ok: true, room: hostRoom('room-l') }))
  await store.state().startRoom('room-l', 'Fix it')
  assert.deepEqual(store.calls, ['local start'])
  assert.deepEqual(store.room(), hostRoom('room-l'))
  const failing = mount(hostRoom('room-lf', 'idle'), async () => { throw new Error('Synthetic local failure') })
  await failing.state().startRoom('room-lf', 'Fix it')
  assert.equal(failing.room().state, 'failed')
}

console.log('rooms: a remote room start keeps its Orchestrator origin on success and failure')
