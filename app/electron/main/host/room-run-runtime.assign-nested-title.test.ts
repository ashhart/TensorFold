import assert from 'node:assert/strict'
import os from 'node:os'
import { randomUUID } from 'node:crypto'
import { createWorkspaceRuntimeIpc } from './workspace-runtime-ipc'

const ticket = (id: string, title: string, order: number) => ({
  id, projectId: 'p1', roomId: 'room-1', title, body: '', type: 'task', status: 'ready', priority: 'medium', tags: [], risk: 'low',
  assignee: null, runState: null, evidence: [], order, createdAt: 1, updatedAt: 1,
})

async function assign(titles: string[], text: string) {
  const store: any = {
    subAgents: [],
    projects: [{ id: 'p1', name: 'P', cwd: os.tmpdir(), workspace: null, archivedAt: null }],
    rooms: [{ id: 'room-1', projectId: 'p1', name: 'Room', problem: '', state: 'idle', archivedAt: null,
      seats: [{ id: 's1', name: 'Builder', role: 'builder', providerId: 'p-local', providerAccountId: null, model: 'm1' }],
      events: [], memory: [], finalText: '', createdAt: 1, updatedAt: 1 }],
    tickets: titles.map((title, index) => ticket(`t${index + 1}`, title, index + 1)),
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
  const message = await runDeps.onAssign({ seat: 'Planner', target: 'Builder', text })
  return { message: String(message ?? ''), started }
}

const nested = await assign(['Add auth', 'Add auth tests'], 'Builder Add auth tests')
assert.deepEqual(nested.started, ['t2'], 'an ASSIGN naming "Add auth tests" starts it, not an ambiguity notice')
assert.doesNotMatch(nested.message, /matches 2 open tickets/)
const reversed = await assign(['Add auth tests', 'Add auth'], 'Builder: please take add auth tests next.')
assert.deepEqual(reversed.started, ['t1'], 'board order and letter case do not change the pick')

const both = await assign(['Add auth', 'Add auth tests'], 'Builder Add auth, then Add auth tests')
assert.deepEqual(both.started, [], 'a text that names both tickets on their own stays ambiguous')
assert.match(both.message, /matches 2 open tickets \("Add auth", "Add auth tests"\)/)
const shorter = await assign(['Add auth', 'Add auth tests'], 'Builder Add auth')
assert.deepEqual(shorter.started, ['t1'], 'the shorter title still starts when only it is named')
console.log('PASS room-run-runtime: an ASSIGN naming a ticket whose title contains another ticket title starts it')
