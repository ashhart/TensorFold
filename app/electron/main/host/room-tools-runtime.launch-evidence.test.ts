import assert from 'node:assert/strict'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { roomTicketConflictBlockers, ticketFileRefs } from '../../agent/tickets'
import { createRoomTools, type RoomToolScope } from './room-tools-runtime'

const ticket: any = { id: 't1', projectId: 'p1', roomId: 'room-1', title: 'Build the thing', body: '', type: 'task',
  status: 'ready', priority: 'medium', tags: [], risk: 'low', assignee: null, runState: null, evidence: [], order: 1,
  createdAt: 1, updatedAt: 1 }
const room: any = { id: 'room-1', projectId: 'p1', name: 'Room', seats: [{ id: 's1', name: 'Builder', role: 'builder', providerId: 'p-local', model: 'm1' }] }
let attempts = 0
const base: Record<string, unknown> = {
  path, randomUUID, store: { tickets: [ticket], rooms: [room], projects: [] },
  normalizeStringList: (value: unknown, fallback: string[]) => (Array.isArray(value) ? value.filter((item) => typeof item === 'string') : fallback),
  roomTicketConflictBlockers, ticketFileRefs, activeJob: () => null,
  startTicketWork: async () => {
    attempts++
    if (attempts === 1) throw new Error('worker spawn failed')
    return { id: 'thread-2' }
  },
}
const ctx = new Proxy(base, { get: (target, prop: string) => (prop in target ? target[prop] : () => undefined) })
const scope = {
  reasoningEffort: 'medium', seatEfforts: new Map(), roomTickets: () => [ticket], room,
  resolveTicket: () => ({ ticket }), findTicket: () => ticket, hasMeaningfulEvidence: () => false,
  touchSupervisor: () => {}, activeTicketWorkerCount: () => 0, workerBudget: { maxActive: 2, maxStarts: 4 },
  workerStarts: 0, lastCodeChangeAt: 0, greenEvidenceAt: 0, scheduleAutomaticReviewAfterBuild: async () => {},
} as unknown as RoomToolScope
const tools = createRoomTools(ctx as any, scope)

const failed = await tools.start_ticket_work({ id: 't1', phase: 'build', paths: ['src/a.ts'] }, 'Builder')
assert.match(failed, /launch failed/)
assert.deepEqual(ticket.evidence, [], 'a failed launch leaves no path reservation on the ticket')
assert.equal(ticket.status, 'ready')

const started = await tools.start_ticket_work({ id: 't1', phase: 'build', paths: ['src/a.ts'] }, 'Builder')
assert.match(started, /thread-2/)
assert.deepEqual(ticket.evidence.map((item: any) => item.ref), ['src/a.ts'], 'the retry reserves each path once')
console.log('PASS room-tools-runtime: a failed worker launch also rolls back its path reservations')
