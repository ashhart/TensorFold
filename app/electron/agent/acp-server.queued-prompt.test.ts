import assert from 'node:assert/strict'
import { createAcpAgentHandlers, type AcpTurnDeps } from './acp-server'

const client = { notify: () => {}, request: async () => ({ outcome: { outcome: 'cancelled' } }) } as any
const tick = () => new Promise((resolve) => setTimeout(resolve, 10))

function harness() {
  const started: string[] = []
  const release = new Map<string, () => void>()
  let active = 0
  let maxActive = 0
  const handlers = createAcpAgentHandlers({
    cwd: '/repo',
    runTurn: async (turn: AcpTurnDeps) => {
      started.push(turn.promptText)
      maxActive = Math.max(maxActive, ++active)
      await new Promise<void>((resolve) => release.set(turn.promptText, resolve))
      active--
    },
  })
  const send = (sessionId: string, text: string) => handlers.prompt({ sessionId, prompt: [{ type: 'text', text }] } as any, client)
  return { handlers, started, release, send, maxActive: () => maxActive }
}

{
  const h = harness()
  const { sessionId } = await h.handlers.newSession({ cwd: '/repo' } as any)
  const one = h.send(sessionId, 'one')
  await tick()
  const two = h.send(sessionId, 'two')
  const three = h.send(sessionId, 'three')
  await tick()
  h.release.get('one')!()
  await tick()
  assert.deepEqual(h.started, ['one', 'three'], 'the third prompt replaces the queued second one')
  h.release.get('three')!()
  assert.deepEqual(await Promise.all([one, two, three]), [{ stopReason: 'cancelled' }, { stopReason: 'cancelled' }, { stopReason: 'end_turn' }])
  assert.equal(h.maxActive(), 1, 'turns on one session never overlap')
}

{
  const h = harness()
  const { sessionId } = await h.handlers.newSession({ cwd: '/repo' } as any)
  const one = h.send(sessionId, 'one')
  await tick()
  const two = h.send(sessionId, 'two')
  await tick()
  await h.handlers.cancel({ sessionId } as any)
  h.release.get('one')!()
  assert.deepEqual(await two, { stopReason: 'cancelled' }, 'session/cancel reaches the prompt still waiting for its turn')
  assert.deepEqual(h.started, ['one'])
  assert.deepEqual(await one, { stopReason: 'cancelled' })
  assert.equal(h.handlers.sessions.get(sessionId)!.inFlight, null)
}
