import assert from 'node:assert/strict'
import { runRoom } from './rooms.ts'

const provider = (id: string): any => ({ id, name: id, baseUrl: 'http://local/v1', apiKey: '', kind: 'local', models: [] })
const seat = (id: string, name: string, providerId: string, model: string): any => ({ id, name, role: name, providerId, providerAccountId: null, model })
const project: any = { id: 'p1', name: 'P', cwd: '/synthetic-root/room', workspace: null }

async function planRoom(reply: string) {
  const room: any = {
    id: 'room-plan', name: 'Room', problem: '', seats: [seat('s1', 'Planner', 'pA', 'mA')], deliberationEffort: 'quick', mode: 'plan',
    events: [], memory: [], memorySummary: '', state: 'queued', finalText: '', seatHeartbeats: {}, collaborationMode: 'huddle', tickets: [],
  }
  const chat = async function* () { yield { type: 'content' as const, text: reply } }
  const events: any[] = []
  await runRoom({ room, project, providers: [provider('pA')], problem: 'Plan the migration', temperature: 0.2, reasoningEffort: 'medium', emit: (e) => events.push(e), signal: new AbortController().signal, maxTurns: 3, chat: chat as any })
  return { room, events }
}

const planned = await planRoom('Plan:\n1. Snapshot the old table.\n2. Backfill the new column.\n3. Switch reads.\nACTION: FINAL Three-step migration plan above.')
assert.equal(planned.room.state, 'complete', 'a FINAL whose message enumerates the plan completes the plan room')
assert.equal(planned.events.filter((e) => e.type === 'final').length, 1)
assert.equal(planned.room.finalText, 'Three-step migration plan above.')
const savedFinal = planned.room.events.find((e: any) => e.kind === 'final')
assert.match(savedFinal.text, /1\. Snapshot[\s\S]*2\. Backfill[\s\S]*3\. Switch reads/, 'the recorded final keeps the enumerated plan')

const vague = await planRoom('We should migrate carefully.\nACTION: FINAL Migrate carefully.')
assert.notEqual(vague.room.state, 'complete', 'a FINAL without enumerated steps is still blocked')
assert.ok(vague.room.events.some((e: any) => e.kind === 'check' && /ordered plan/.test(e.text)))

const echoed = await planRoom('1. Snapshot the table.\nACTION: FINAL 1. Snapshot the table.')
assert.notEqual(echoed.room.state, 'complete', 'prose that repeats the ACTION text is one step, not two')
assert.equal(echoed.events.filter((e) => e.type === 'final').length, 0, 'no final is emitted for a one-step plan')
assert.equal(echoed.room.finalText, '')
assert.ok(!echoed.room.events.some((e: any) => e.kind === 'final'), 'no final event is recorded')
assert.ok(echoed.room.events.some((e: any) => e.kind === 'check' && /ordered plan/.test(e.text)), 'the gate names the missing plan')
console.log('PASS plan-mode rooms gate FINAL on the same final message the transcript records')
