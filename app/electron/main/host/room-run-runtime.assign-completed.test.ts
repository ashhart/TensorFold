import assert from 'node:assert/strict'
import os from 'node:os'
import { randomUUID } from 'node:crypto'
import { createWorkspaceRuntimeIpc } from './workspace-runtime-ipc'

async function assignAfter(status: 'completed' | 'ready') {
  const store: any = {
    subAgents: [],
    projects: [{ id: 'p1', name: 'P', cwd: os.tmpdir(), workspace: null, archivedAt: null }],
    rooms: [{ id: 'room-1', projectId: 'p1', name: 'Room', problem: '', state: 'idle', archivedAt: null,
      seats: [{ id: 's1', name: 'Builder', role: 'builder', providerId: 'p-local', providerAccountId: null, model: 'm1' }],
      events: [], memory: [], finalText: '', createdAt: 1, updatedAt: 1 }],
    tickets: [{ id: 't1', projectId: 'p1', roomId: 'room-1', title: 'Implement login form', body: '', type: 'task',
      status, priority: 'medium', tags: [], risk: 'low', assignee: status === 'completed' ? 'Builder' : null,
      runState: status === 'completed' ? 'done' : null, evidence: [], order: 1, createdAt: 1, updatedAt: 1 }],
    settings: { providers: [{ id: 'p-local', name: 'Local', kind: 'local', models: ['m1'] }], autoCompact: false, temperature: 0.2, reasoningEffort: 'medium' },
  }
  const started: string[] = []
  let runDeps: any = null
  const base: Record<string, any> = {
    store, randomUUID, handle: () => {}, requireSecurityRole: () => {}, auditEvent: async () => {}, auditPreview: (s: string) => s,
    roomAborters: new Map(), aborters: new Map(),
    workspaceMutationGuard: { reserveStart: () => ({ addWorkspaceKeys: () => {}, release: () => {} }) },
    ensureRoomWorktree: async () => os.tmpdir(), claimJob: () => ({ id: 'job-1', kind: 'room' }), patchJob: (job: any) => job,
    ensureRoomSupervisorMission: () => ({ id: 'm-1' }), buildRoomSupervisorJobMetadata: () => ({}),
    roomWorkerBudget: () => ({ maxActive: 2, maxStarts: 4 }), patchRoomSupervisorJob: (job: any) => job,
    ticketsForRoom: (room: any) => store.tickets.filter((t: any) => t.roomId === room.id),
    runtimeProvider: (p: any) => p, roomTicketConflictBlockers: () => [], ticketFileRefs: () => [],
    normalizeStringList: (v: any, d: any) => (Array.isArray(v) ? v : d), activeJob: () => null, parkRoomIfWorkRemains: () => false,
    startTicketWork: async (input: any) => { started.push(input.ticketId); return { id: 'thread-1' } },
    runRoom: (deps: any) => { runDeps = deps; return Promise.resolve() },
  }
  const ctx = new Proxy(base, { get: (target, prop: string) => (prop in target ? target[prop] : () => undefined) })
  const api = createWorkspaceRuntimeIpc(ctx as any)
  assert.equal((await api.startRoomRun('room-1', 'build the feature')).ok, true)
  const message = await runDeps.onAssign({ seat: 'Planner', target: 'Builder', text: 'Builder Implement login form' })
  return { message, started, ticket: store.tickets[0] }
}

const done = await assignAfter('completed')
assert.deepEqual(done.started, [], 'an ASSIGN never restarts a completed ticket')
assert.match(done.message, /no open ticket title matched/)
assert.equal(done.ticket.status, 'completed')
const open = await assignAfter('ready')
assert.deepEqual(open.started, ['t1'], 'an open ticket named in an ASSIGN still starts')
console.log('PASS room-run-runtime: a supervisor ASSIGN does not reopen a completed ticket')
