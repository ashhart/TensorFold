import assert from 'node:assert/strict'
import { runRoom } from './rooms.ts'

const provider = (id: string): any => ({ id, name: id, baseUrl: 'http://local/v1', apiKey: '', kind: 'local', models: [] })
const seat = (id: string, name: string, providerId: string, model: string): any => ({ id, name, role: name, providerId, providerAccountId: null, model })
const room: any = {
  id: 'room1', projectId: 'p1', name: 'Room', problem: '', deliberationEffort: 'quick',
  seats: [seat('s1', 'Planner', 'pA', 'mA'), seat('s2', 'Builder', 'pB', 'mB')],
  events: [], memory: [], memorySummary: '', state: 'queued', finalText: '', seatHeartbeats: {},
  collaborationMode: 'balanced', createdAt: 0, updatedAt: 0,
}

// The room contract asks seats to cite "RE: #<id>" when they answer; a plain SPEAK answer must link back too.
async function run() {
  const events: any[] = []
  const chat = async function* (p: any) {
    if (p.model === 'mA') { yield { type: 'content' as const, text: 'Quick check.\nACTION: ASK Builder which cache should we use?' }; return }
    const ref = p.messages.map((m: any) => m.content).join('\n').match(/ASK, to Builder #([\w-]{8})/)?.[1]
    assert.ok(ref, 'the addressed ask carries a visible ref id')
    yield { type: 'content' as const, text: `A Map cache is enough here.\nACTION: SPEAK Use the Map cache RE: #${ref}` }
  }
  await runRoom({
    room, project: { id: 'p1', name: 'P', cwd: '/srv/room', workspace: null } as any, providers: [provider('pA'), provider('pB')],
    problem: 'Pick a cache', temperature: 0.2, reasoningEffort: 'medium', emit: (e: any) => events.push(e),
    signal: new AbortController().signal, maxTurns: 4, chat: chat as any,
  } as any)

  const ask = events.find((e) => e.type === 'event' && e.item?.kind === 'ask' && e.item?.seat === 'Planner')
  const answer = events.find((e) => e.type === 'event' && e.item?.kind === 'speak' && e.item?.seat === 'Builder')
  assert.ok(ask, 'the ask is on the timeline')
  assert.ok(answer, 'the SPEAK answer is on the timeline')
  assert.equal(answer.item.replyTo, ask.item.id)
  assert.equal(answer.item.target, 'all')
  console.log('rooms: a SPEAK answer citing RE: #<id> links to its ask')
}

run().catch((error) => { console.error(error); process.exit(1) })
