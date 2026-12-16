import assert from 'node:assert/strict'
import { PROVIDER_MAX_TOOL_CALLS, PROVIDER_TOOL_ARGUMENTS_MAX_CHARS, streamJsonCompletion } from './openai-stream'

const reply = (toolCalls: unknown[]) => new Response(JSON.stringify({
  choices: [{ message: { content: '', tool_calls: toolCalls }, finish_reason: 'tool_calls' }],
}), { headers: { 'content-type': 'application/json' } })
const call = (index: number, args = '{}') => ({ id: `call_${index}`, type: 'function', function: { name: 'read_file', arguments: args } })

async function collect(res: Response) {
  const out: any[] = []
  for await (const chunk of streamJsonCompletion(res)) out.push(chunk)
  return out
}

await assert.rejects(collect(reply(Array.from({ length: PROVIDER_MAX_TOOL_CALLS + 1 }, (_, i) => call(i)))),
  /too many tool calls/, 'a JSON reply cannot carry more tool calls than a streamed one')
const half = 'x'.repeat(PROVIDER_TOOL_ARGUMENTS_MAX_CHARS / 2 + 1)
await assert.rejects(collect(reply([call(0, half), call(1, half)])),
  /arguments exceeded the safety limit/, 'a JSON reply cannot carry more argument text than a streamed one')

const allowed = await collect(reply(Array.from({ length: PROVIDER_MAX_TOOL_CALLS }, (_, i) => call(i))))
assert.equal(allowed.find((chunk) => chunk.type === 'tool_calls')?.toolCalls.length, PROVIDER_MAX_TOOL_CALLS, 'the limit itself is allowed')
console.log('openai-stream JSON tool-call limit tests passed')
