import assert from 'node:assert/strict'
import { runOpenCodeTurn, type OpenCodeEvent, type OpenCodeStreamChunk, type OpenCodeTransport } from './opencode-engine'

function transport(script: OpenCodeEvent[], aborted: string[]): OpenCodeTransport {
  return {
    async createSession() { return 'ses_1' },
    async postPromptAsync() {},
    async abort(id) { aborted.push(id) },
    async *events() { for (const event of script) yield event },
  }
}

async function collect(gen: AsyncGenerator<OpenCodeStreamChunk>): Promise<OpenCodeStreamChunk[]> {
  const out: OpenCodeStreamChunk[] = []
  for await (const chunk of gen) out.push(chunk)
  return out
}

const connected: OpenCodeEvent = { type: 'server.connected', properties: {} }
const delta: OpenCodeEvent = { type: 'session.next.text.delta', properties: { sessionID: 'ses_1', delta: 'partial answer' } }

const aborted: string[] = []
const seen: OpenCodeStreamChunk[] = []
await assert.rejects(async () => { for await (const chunk of runOpenCodeTurn({ transport: transport([connected, delta], aborted), prompt: 'hi' })) seen.push(chunk) },
  /event stream ended before the turn completed/, 'a stream that closes before session.idle is not a finished turn')
assert.deepEqual(seen.map((chunk) => chunk.type), ['resume_cursor', 'content'], 'the partial text was still relayed')
assert.deepEqual(aborted, ['ses_1'], 'the unfinished server turn is interrupted')

const idle: OpenCodeEvent = { type: 'session.idle', properties: { sessionID: 'ses_1' } }
const done = await collect(runOpenCodeTurn({ transport: transport([connected, delta, idle], []), prompt: 'hi' }))
assert.equal(done.filter((chunk) => chunk.type === 'content').length, 1, 'a turn that reaches session.idle still completes')

const controller = new AbortController()
controller.abort()
await collect(runOpenCodeTurn({ transport: transport([connected, delta], []), prompt: 'hi', signal: controller.signal }))
console.log('opencode stream end: ok')
