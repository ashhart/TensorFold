import assert from 'node:assert/strict'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { normalizeTicketCapabilities } from '../../agent/tickets'
import { createRoomTools, type RoomToolScope } from './room-tools-runtime'

const make = (status: string, assignee: string | null): any => ({ id: 't1', projectId: 'p1', roomId: 'room-1',
  title: 'Implement login form', body: '', type: 'task', status, priority: 'medium', tags: [], risk: 'low', assignee,
  runState: status === 'completed' ? 'done' : null, evidence: [], order: 1, createdAt: 1, updatedAt: 1 })

function claim(ticket: any, seat: string) {
  const room: any = { id: 'room-1', projectId: 'p1', name: 'Room', seats: [{ id: 's1', name: 'Builder', role: 'builder' }] }
  const emitted: unknown[] = []
  const base: Record<string, unknown> = {
    path, randomUUID, normalizeTicketCapabilities, store: { tickets: [ticket], rooms: [room], projects: [] }, emitTicket: (t: unknown) => emitted.push(t),
    normalizeStringList: (value: unknown, fallback: string[]) => (Array.isArray(value) ? value : fallback),
  }
  const ctx = new Proxy(base, { get: (target, prop: string) => (prop in target ? target[prop] : () => undefined) })
  const scope = { room, roomTickets: () => [ticket], resolveTicket: () => ({ ticket }), findTicket: () => ticket } as unknown as RoomToolScope
  return createRoomTools(ctx as any, scope).claim_ticket({ title: 'Implement login form' }, seat).then((reply: string) => ({ reply, emitted }))
}

for (const assignee of ['Builder', null]) {
  const done = make('completed', assignee)
  const { reply, emitted } = await claim(done, 'Builder')
  assert.equal(done.status, 'completed', `a completed ticket (assignee ${assignee}) is not reopened by a claim`)
  assert.equal(done.assignee, assignee)
  assert.match(reply, /already completed/)
  assert.equal(emitted.length, 0, 'nothing is persisted or emitted')
}

const open = make('ready', null)
const claimed = await claim(open, 'Builder')
assert.equal(open.status, 'in_progress', 'an open ticket is still claimed')
assert.equal(open.assignee, 'Builder')
assert.match(claimed.reply, /You claimed "Implement login form"/)

const taken = make('ready', 'Reviewer')
assert.match((await claim(taken, 'Builder')).reply, /Already claimed by Reviewer/)
assert.equal(taken.status, 'ready')
console.log('PASS room-tools-runtime: claim_ticket does not reopen a completed ticket')
