// Run: node electron/main/host/room-supervisor-helpers.archived-ticket.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as jobs from '../../agent/jobs'
import * as tickets from '../../agent/tickets'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./room-supervisor-helpers.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const ticket = (id: string, status: string, extra: Record<string, unknown> = {}) => ({ id, projectId: 'project-1', roomId: 'room-1',
  title: id, body: '', type: 'task', status, priority: 'medium', effort: 'small', tags: [], parentId: null, assignee: null,
  dependsOn: [], order: 1, createdAt: 1, updatedAt: 1, ...extra })

function helpersFor(boardTickets: unknown[]) {
  const store: any = { jobs: [], tickets: boardTickets }
  const modules: Record<string, unknown> = {
    'node:crypto': { randomUUID }, '../../agent/jobs': jobs, '../../agent/tickets': tickets,
    '../state': { store }, './persistence': { persistJobs() {}, persistRooms() {} },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
    return modules[id]
  }, module, module.exports)
  return module.exports.createRoomSupervisorHelpers({
    terminalJobStates: new Set(['completed', 'failed', 'cancelled', 'dead_letter']), jobLeaseOwner: 'synthetic-owner',
    roomWorkerSleepWakeMs: 60_000, emitRoom() {}, emitJob() {}, activeRoomTicketWorkers: () => 0, touchRoomSupervisorMission() {},
    finishRoomSupervisorMission() {}, patchJob: (job: unknown) => job,
  })
}
const room = () => ({ id: 'room-1', projectId: 'project-1', name: 'Synthetic room', state: 'running', seats: [], events: [] }) as any

const archived = helpersFor([ticket('done', 'completed'), ticket('dropped', 'ready', { archivedAt: 5 }), ticket('other-room', 'ready', { roomId: 'room-2' })])
assert.deepEqual(archived.ticketsForRoom(room()).map((t: any) => t.id), ['done'], 'an archived ticket is not one of the room tickets')
const finished = room()
assert.equal(archived.parkRoomIfWorkRemains(null, finished, null), false, 'only archived work left does not park the room')
assert.equal(finished.state, 'running')
assert.equal(finished.events.length, 0, 'no sleep notice is posted')
const gate = tickets.roomFinalGateBlockers({ tickets: archived.ticketsForRoom(room()), lastCodeChangeAt: 0, greenEvidenceAt: 0 })
assert.ok(!gate.some((line: string) => /still open/.test(line)), 'an archived ticket does not hold the final gate')

const open = helpersFor([ticket('done', 'completed'), ticket('live', 'ready'), ticket('dropped', 'ready', { archivedAt: 5 })])
const parked = room()
assert.equal(open.parkRoomIfWorkRemains(null, parked, null), true, 'live open work still parks the room')
assert.equal(parked.state, 'waiting_user')
assert.match(parked.events[0].text, /1 room ticket left/, 'only the live ticket is counted')
console.log('PASS room supervisor: archived tickets do not hold or park a room')
