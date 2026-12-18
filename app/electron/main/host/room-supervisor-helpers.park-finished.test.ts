// Run: node electron/main/host/room-supervisor-helpers.park-finished.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as jobs from '../../agent/jobs'
import * as tickets from '../../agent/tickets'
import type { Job } from '../../agent/types'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./room-supervisor-helpers.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

function park(finish: (store: any, id: string) => void) {
  const room: any = { id: 'room-1', projectId: 'project-1', name: 'Synthetic room', state: 'running', seats: [], events: [] }
  const ticket = { id: 'ticket-1', projectId: 'project-1', roomId: 'room-1', title: 'Open work', body: '', type: 'task', status: 'ready',
    priority: 'medium', effort: 'small', tags: [], parentId: null, assignee: null, dependsOn: [], order: 1, createdAt: 1, updatedAt: 1 }
  const store: any = { jobs: [] as Job[], tickets: [ticket] }
  const queued = jobs.enqueueJob(store.jobs, { kind: 'room', owner: 'room:room-1', projectId: 'project-1', roomId: 'room-1' })
  store.jobs = jobs.claimJobLease(queued.jobs, queued.job.id, 'synthetic-owner').jobs
  finish(store, queued.job.id)
  const missionOutcomes: string[] = []
  const modules: Record<string, unknown> = {
    'node:crypto': { randomUUID }, '../../agent/jobs': jobs, '../../agent/tickets': tickets,
    '../state': { store }, './persistence': { persistJobs() {}, persistRooms() {} },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
    return modules[id]
  }, module, module.exports)
  const helpers = module.exports.createRoomSupervisorHelpers({
    terminalJobStates: new Set(['completed', 'failed', 'cancelled', 'dead_letter']), jobLeaseOwner: 'synthetic-owner',
    roomWorkerSleepWakeMs: 60_000, emitRoom() {}, emitJob() {}, activeRoomTicketWorkers: () => 1, touchRoomSupervisorMission() {},
    finishRoomSupervisorMission: (_job: unknown, outcome: string) => missionOutcomes.push(outcome),
    patchJob: (job: Job | null, patch: jobs.JobPatch) => {
      if (!job) return null
      const result = jobs.updateJob(store.jobs, job.id, patch)
      if (result.job) store.jobs = result.jobs
      return result.job ?? job
    },
  })
  const parked = helpers.parkRoomIfWorkRemains(store.jobs[0], room, null)
  return { parked, room, job: store.jobs[0] as Job, missionOutcomes }
}

const deadLettered = park((store, id) => { store.jobs = jobs.deadLetterJob(store.jobs, id, 'Moved to dead letter by user.').jobs })
assert.equal(deadLettered.parked, true)
assert.equal(deadLettered.room.state, 'waiting_external', 'the room still parks with its remaining tickets')
assert.equal(deadLettered.job.status, 'dead_letter', 'a dead-lettered room job is not revived as paused')
assert.equal(deadLettered.job.nextWakeAt ?? null, null, 'a finished room job gets no wake time')
assert.deepEqual(deadLettered.missionOutcomes, [])

const running = park(() => {})
assert.equal(running.parked, true)
assert.equal(running.job.status, 'paused')
assert.equal(typeof running.job.nextWakeAt, 'number')
assert.deepEqual(running.missionOutcomes, ['paused'])
console.log('PASS room supervisor: parking a room never moves its finished job back to paused')
