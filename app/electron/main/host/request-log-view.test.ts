// Run: node node_modules/jiti/lib/jiti-cli.mjs electron/main/host/request-log-view.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseRequestLog, readRequestLog } from './request-log-view'

const request = (id: string, model = 'qwen3.5-2b') => JSON.stringify({ type: 'request', id, body: { model, messages: [] } })
const reply = (id: string, text: string, extra: Record<string, unknown> = {}) => JSON.stringify({
  type: 'reply', id, status: 200, stream: true, finish_reason: 'stop', text, reasoning: null,
  usage: { prompt_tokens: 12, cached_tokens: 4, completion_tokens: 2 },
  timings: { queue_ms: 1.5, ttft_ms: 120, decode_tps: 44.2 }, truncated: false, ...extra,
})

// --- a request and its reply join by id, with the fields the server wrote ---
const joined = parseRequestLog([request('chatcmpl-a'), reply('chatcmpl-a', 'hi there')].join('\n'))
assert.equal(joined.entries.length, 1)
assert.equal(joined.entries[0].id, 'chatcmpl-a')
assert.equal(joined.entries[0].model, 'qwen3.5-2b')
assert.equal(joined.entries[0].status, 200)
assert.equal(joined.entries[0].stream, true)
assert.equal(joined.entries[0].finishReason, 'stop')
assert.equal(joined.entries[0].text, 'hi there')
assert.equal(joined.entries[0].promptTokens, 12)
assert.equal(joined.entries[0].cachedTokens, 4)
assert.equal(joined.entries[0].completionTokens, 2)
assert.equal(joined.entries[0].ttftMs, 120)
assert.equal(joined.entries[0].decodeTps, 44.2)
assert.equal(joined.truncated, false)

// --- the newest reply for an id wins ---
const replaced = parseRequestLog([request('chatcmpl-a'), reply('chatcmpl-a', 'first'), reply('chatcmpl-a', 'second')].join('\n'))
assert.equal(replaced.entries.length, 1)
assert.equal(replaced.entries[0].text, 'second')

// --- a request with no reply yet is still listed, as pending ---
const pending = parseRequestLog([request('chatcmpl-a'), request('chatcmpl-b')].join('\n'))
assert.equal(pending.entries.length, 2)
assert.equal(pending.entries[1].id, 'chatcmpl-b')
assert.equal(pending.entries[1].status, 0)

// --- torn, malformed and unknown-type lines are skipped, not thrown on ---
const torn = parseRequestLog([request('chatcmpl-a'), '{"type":"reply","id":"chatcmpl-a",', reply('chatcmpl-a', 'kept'), '{"type":"other","id":"chatcmpl-z"}', ''].join('\n'))
assert.equal(torn.entries.length, 1, 'a torn line must not add or replace an entry')
assert.equal(torn.entries[0].text, 'kept')
// Negative control: a reply with no id is not a record the view may show.
assert.equal(parseRequestLog('{"type":"reply","status":200,"text":"nameless"}').entries.length, 0)

// --- the entry cap keeps the newest lines and reports truncation ---
const many = parseRequestLog([1, 2, 3, 4, 5].map(n => [request(`chatcmpl-${n}`), reply(`chatcmpl-${n}`, `text-${n}`)].join('\n')).join('\n'), 2)
assert.equal(many.entries.length, 2)
assert.equal(many.truncated, true)
assert.deepEqual(many.entries.map(entry => entry.id), ['chatcmpl-4', 'chatcmpl-5'])

// --- a refusal carries its message and no text or usage ---
const refused = parseRequestLog([request('chatcmpl-a'), JSON.stringify({ type: 'reply', id: 'chatcmpl-a', status: 400, error: 'prompt is too long' })].join('\n'))
assert.equal(refused.entries[0].status, 400)
assert.equal(refused.entries[0].error, 'prompt is too long')
assert.equal(refused.entries[0].text, '')
assert.equal(refused.entries[0].promptTokens, null)

// --- a missing file is a readable false with a reason, never a throw ---
const missing = await readRequestLog('/nonexistent/tensorfold/request-log.jsonl')
assert.equal(missing.read, false)
assert.equal(missing.path, '/nonexistent/tensorfold/request-log.jsonl')
assert.ok(missing.reason && missing.reason.length > 0)
assert.deepEqual(missing.entries, [])

// --- the channel registers through the trusted-sender gate, never ipcMain.handle ---
const source = readFileSync(join(process.cwd(), 'electron/main/host/request-log-ipc.ts'), 'utf8')
assert.ok(source.includes("handle('requestLog:read'"), 'the channel goes through the trusted handle() helper')
assert.ok(!source.includes('ipcMain.handle'), 'no channel bypasses the trusted-sender gate')

console.log('request-log-view: all assertions passed')
