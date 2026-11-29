// Run: node node_modules/jiti/lib/jiti-cli.mjs electron/main/host/request-log-view.test.ts
import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile, mkdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseRequestLog, readRequestLog } from './request-log-view'
import type { RequestLogEntry } from '../../../shared/request-log-view'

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

// --- a bare body (TENSORFOLD_REQUEST_LOG without _REPLIES) is still a request, not noise ---
const bare = parseRequestLog([JSON.stringify({ model: 'qwen3.5-2b', messages: [], prompt: 'hi' }), JSON.stringify({ model: 'lfm2', messages: [] })].join('\n'))
assert.equal(bare.entries.length, 2, 'bare request bodies are listed')
assert.equal(bare.entries[0].model, 'qwen3.5-2b')
assert.equal(bare.entries[1].status, 0)

// --- a typed request whose id the server could not name is listed, not dropped ---
const anonymous = parseRequestLog(JSON.stringify({ type: 'request', id: null, body: { model: 'glm', messages: [] } }))
assert.equal(anonymous.entries.length, 1)
assert.equal(anonymous.entries[0].model, 'glm')

// --- torn, malformed and unknown-type lines are skipped, not thrown on ---
const torn = parseRequestLog([request('chatcmpl-a'), '{"type":"reply","id":"chatcmpl-a",', reply('chatcmpl-a', 'kept'), '{"type":"other","id":"chatcmpl-z"}', '', 'null', '[]', '123'].join('\n'))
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

// --- a finished reply may also carry an error beside its text (request_log.zig does) ---
const warned = parseRequestLog([request('chatcmpl-a'), reply('chatcmpl-a', 'partial', { error: 'client went away' })].join('\n'))
assert.equal(warned.entries[0].text, 'partial')
assert.equal(warned.entries[0].error, 'client went away')

const dir = await mkdtemp(join(tmpdir(), 'tf-request-log-'))
try {
  // --- missing file: readable false with a reason, never a throw ---
  const missing = await readRequestLog(join(dir, 'absent.jsonl'))
  assert.equal(missing.read, false)
  assert.match(missing.reason ?? '', /does not exist/)
  assert.deepEqual(missing.entries, [])

  // --- a directory is refused rather than opened ---
  await mkdir(join(dir, 'folder'))
  const directory = await readRequestLog(join(dir, 'folder'))
  assert.equal(directory.read, false)

  // --- an empty file reads as zero entries ---
  const empty = join(dir, 'empty.jsonl')
  await writeFile(empty, '')
  const emptyRead = await readRequestLog(empty)
  assert.equal(emptyRead.read, true)
  assert.equal(emptyRead.truncated, false)
  assert.deepEqual(emptyRead.entries, [])

  // --- a whole small file keeps its first record too ---
  const small = join(dir, 'small.jsonl')
  const smallText = [request('chatcmpl-a'), reply('chatcmpl-a', 'one'), request('chatcmpl-b'), reply('chatcmpl-b', 'two')].join('\n') + '\n'
  await writeFile(small, smallText)
  const smallRead = await readRequestLog(small, { maxBytes: smallText.length })
  assert.equal(smallRead.read, true)
  assert.equal(smallRead.truncated, false)
  assert.deepEqual(smallRead.entries.map(entry => entry.text), ['one', 'two'])

  // --- a bounded tail drops the torn first record, keeps the newest whole one, and says truncated ---
  const large = join(dir, 'large.jsonl')
  await writeFile(large, smallText)
  const newestRecord = reply('chatcmpl-b', 'two')
  const ids = (entries: RequestLogEntry[]) => entries.map(entry => entry.id)
  const tailRead = await readRequestLog(large, { maxBytes: newestRecord.length + 8 })
  assert.equal(tailRead.read, true)
  assert.equal(tailRead.truncated, true, 'a tail window means earlier records were dropped')
  assert.deepEqual(ids(tailRead.entries), ['chatcmpl-b'], 'the newest record survives and the window stops once its request is back')
  assert.equal(tailRead.entries[0].model, 'qwen3.5-2b', 'the widened entry recovers the request model reply-only parsing would lose')

  // --- a record wider than the window widens it instead of reporting an empty log ---
  const wide = join(dir, 'wide.jsonl')
  const wideText = JSON.stringify({ type: 'request', id: 'chatcmpl-wide', body: { model: 'glm', messages: [], prompt: 'x'.repeat(200_000) } }) + '\n' + reply('chatcmpl-wide', 'wide reply') + '\n'
  await writeFile(wide, wideText)
  const widened = await readRequestLog(wide, { maxBytes: 1024 })
  assert.equal(widened.read, true)
  assert.deepEqual(ids(widened.entries), ['chatcmpl-wide'], 'a record wider than the window is still shown')
  assert.equal(widened.entries[0].text, 'wide reply')
  assert.equal(widened.entries[0].model, 'glm', 'a reply in the tail widens the window until its request is recovered')

  // --- every window boundary keeps a suffix of the file's records, always including the newest ---
  const boundary = join(dir, 'boundary.jsonl')
  await writeFile(boundary, smallText)
  for (let maxBytes = 1; maxBytes <= smallText.length; maxBytes += 1) {
    const read = await readRequestLog(boundary, { maxBytes })
    assert.equal(read.read, true)
    const kept = ids(read.entries).join(',')
    assert.ok(['', 'chatcmpl-a', 'chatcmpl-b', 'chatcmpl-a,chatcmpl-b'].includes(kept), `window ${maxBytes} kept ${kept}, which is not a suffix of the file's records`)
    if (read.entries.length > 0) assert.equal(read.entries.at(-1)?.id, 'chatcmpl-b', `window ${maxBytes} kept ${kept} without the newest record`)
  }

  // --- the reader asks for at most the requested entries ---
  const capped = await readRequestLog(small, { limit: 1 })
  assert.equal(capped.entries.length, 1)
  assert.equal(capped.entries[0].id, 'chatcmpl-b')
  assert.equal(capped.truncated, true)
} finally {
  await rm(dir, { recursive: true, force: true })
}

// --- the channel registers through the trusted-sender gate, never ipcMain.handle ---
const source = await readFile(join(dirname(fileURLToPath(import.meta.url)), 'request-log-ipc.ts'), 'utf8')
assert.ok(source.includes("handle('requestLog:read'"), 'the channel goes through the trusted handle() helper')
assert.ok(!source.includes('ipcMain.handle'), 'no channel bypasses the trusted-sender gate')

console.log('request-log-view: all assertions passed')
