/** The native side of the page: the hash, the WebSocket protocol, the hand-over and what the badge may say. */
import { strict as assert } from 'node:assert'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { admitModel, parseGguf } from '../../pocket/gguf.js'
import { Tokenizer } from '../../pocket/tokenizer.js'
import {
  NativeBridge, badgeFor, compareReplies, firstDifference, recordedReply, relay, tokenSha256,
} from '../../pocket/verify_bridge.js'
import { NoServer, recordedServer } from './fake_page.mjs'
import { tinyModel } from './tiny_model.mjs'

const native = JSON.parse(readFileSync(new URL('native_replies.json', import.meta.url), 'utf8'))
const [whole] = native.models.f32
const URL_HERE = 'ws://127.0.0.1:8080/v1/responses'

/** A WebSocket class that answers any request with exactly these frames. */
const playing = (frames, sent = []) => class {
  constructor() { setTimeout(() => this.onopen()) }
  send(data) {
    sent.push(JSON.parse(data))
    for (const frame of frames) setTimeout(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
  close() { this.closed = true }
}

test('the hash is SHA-256 of the decimal ids joined by commas', async () => {
  const ids = [1, 22, 333]
  assert.equal(await tokenSha256(ids), createHash('sha256').update('1,22,333').digest('hex'))
  assert.equal(await tokenSha256(whole.token_ids), whole.token_sha256)
  assert.deepEqual([firstDifference(ids, ids), firstDifference(ids, [1, 2]), firstDifference(ids, [1, 22])], [-1, 1, 2])
})

test('reads a recorded reply frame by frame', async () => {
  const sent = []
  const bridge = await NativeBridge.open(URL_HERE, { WebSocket: playing(native.transcript, sent) })
  let text = ''
  const reply = await bridge.generate('the one', 3, { onText: (delta) => { text += delta } })
  const request = { type: 'response.create', input: 'the one', temperature: 0, max_output_tokens: 3, store: false }
  assert.deepEqual(sent, [{ ...request, return_token_ids: true }])
  assert.deepEqual(reply.ids, whole.token_ids.slice(0, 3))
  assert.equal(reply.promptTokens, whole.prompt_tokens)
  assert.equal(text, native.transcript.at(-1).response.output[0].content[0].text)
})

test('refuses a reply whose hash is not that of its ids, a refusal, and a closed socket', async () => {
  const frames = structuredClone(native.transcript)
  frames.at(-1).response.tensorfold.token_ids[0] += 1
  const open = (WebSocket) => NativeBridge.open(URL_HERE, { WebSocket })
  await assert.rejects((await open(playing(frames))).generate('x', 3), /does not match its own token ids/)
  delete frames.at(-1).response.tensorfold
  await assert.rejects((await open(playing(frames))).generate('x', 3), /sent no token ids/)
  await assert.rejects((await open(recordedServer([]))).generate('x', 3), /refused: nothing recorded/)
  const failed = { type: 'response.failed', response: { error: { message: 'out of memory' } } }
  await assert.rejects((await open(playing([failed]))).generate('x', 3), /failed: out of memory/)
  await assert.rejects(open(NoServer), /no native server answered/)
  const quiet = await open(playing([]))
  const waiting = quiet.generate('x', 3)
  quiet.socket.onclose({ code: 1006, reason: '' })
  await assert.rejects(waiting, /closed the socket \(1006\)/)
})

test('stopping closes the socket and gives the reason', async () => {
  const stopper = new AbortController()
  const bridge = await NativeBridge.open(URL_HERE, { WebSocket: playing([]) })
  const waiting = bridge.generate('x', 3, { signal: stopper.signal })
  stopper.abort(new Error('stopped'))
  await assert.rejects(waiting, /^Error: stopped$/)
  assert.ok(bridge.socket.closed)
})

test('a request on a socket the server has closed fails instead of waiting', async () => {
  const bridge = await NativeBridge.open(URL_HERE, { WebSocket: playing([]) })
  for (const state of [2, 3]) {
    bridge.socket.readyState = state
    await assert.rejects(bridge.generate('x', 3), /closed the connection/)
  }
})

test('a reply is exact only for the same prompt, ids and hash', async () => {
  const reply = { ids: [5, 6], sha256: await tokenSha256([5, 6]), promptTokens: 4 }
  assert.deepEqual(await compareReplies(4, [5, 6], reply), { state: 'exact', tokens: 2 })
  assert.equal((await compareReplies(3, [5, 6], reply)).state, 'unknown')
  for (const [ids, at] of [[[5, 7], 1], [[5], 1], [[5, 6, 7], 2]]) {
    const check = await compareReplies(4, ids, reply)
    assert.deepEqual([check.state, check.at], ['different', at])
  }
})

test('a recorded reply stands in only for its own model file, prompt and length', async () => {
  const recording = { ...whole, native: 'native 1 on linux', model_sha256: 'aa' }
  const reply = await recordedReply(recording, 'aa', whole.input, 3)
  const ids = whole.token_ids.slice(0, 3)
  assert.deepEqual(reply, { ids, sha256: await tokenSha256(ids), promptTokens: 4, recordedFrom: 'native 1 on linux' })
  assert.equal((await recordedReply(recording, 'aa', whole.input, 64)).sha256, whole.token_sha256)
  for (const [known, hash, input, count] of [
    [recording, 'bb', whole.input, 3], [recording, 'aa', 'the on', 3], [recording, 'aa', whole.input, 65],
    [null, 'aa', whole.input, 3],
  ]) {
    assert.equal(await recordedReply(known, hash, input, count), null)
  }
  assert.equal((await compareReplies(4, [ids[0], 1], reply)).reason, 'token 2 differs: a result is wrong')
})

test('a relayed reply has the tokens of the whole native reply', async () => {
  const tokenizer = new Tokenizer(admitModel(parseGguf(tinyModel())).vocabulary)
  const prompt = tokenizer.encode(whole.input)
  const engine = { generate: async (_, count, { until }) => {
    const at = whole.token_ids.findIndex((_id, i) => until(whole.token_ids.slice(0, i + 1)))
    return at < 0 ? whole.token_ids.slice(0, count) : whole.token_ids.slice(0, at + 1)
  } }
  const bridge = await NativeBridge.open(URL_HERE, { WebSocket: recordedServer(native.models.f32) })
  const { ids, handoff } = await relay({ engine, bridge, tokenizer, prompt, count: whole.count, wanted: 20 })
  assert.deepEqual([handoff, await tokenSha256(ids)], [20, whole.token_sha256])
  const split = (reply) => ({ ...reply, prompt_tokens: reply.prompt_tokens + 1 })
  const other = await NativeBridge.open(URL_HERE, { WebSocket: recordedServer(native.models.f32, split) })
  const request = { engine, bridge: other, tokenizer, prompt, count: whole.count, wanted: 20 }
  await assert.rejects(relay(request), /split that text differently/)
  const never = { ...tokenizer, textFor: () => null }
  const alone = await relay({ engine, bridge, tokenizer: never, prompt, count: whole.count, wanted: 20 })
  assert.deepEqual([alone.handoff, alone.ids], [null, whole.token_ids])
})

test('the badge is green only for a native match with nothing against it', () => {
  const exact = { state: 'exact', tokens: 9 }
  const different = { state: 'different', reason: 'token 3 differs' }
  const unknown = { state: 'unknown', reason: 'another file' }
  for (const [level, results] of [
    ['exact', { wasm: exact, webgpu: exact, relayed: exact, gpu: exact }],
    ['exact', { wasm: exact }],
    ['recorded', { wasm: exact, webgpu: exact, gpu: exact, native: { recordedFrom: 'native 1' } }],
    ['different', { wasm: different, native: { recordedFrom: 'native 1' } }],
    ['different', { wasm: exact, webgpu: different, gpu: exact }],
    ['different', { wasm: exact, relayed: different }],
    ['different', { wasm: exact, webgpu: exact, gpu: { state: 'different', reason: 'GPU state' } }],
    ['local', { wasm: unknown, webgpu: unknown, gpu: exact }],
    ['local', { gpu: exact }],
    ['none', { wasm: unknown }],
    ['none', {}],
  ]) {
    assert.equal(badgeFor(results).level, level, JSON.stringify(results))
  }
  assert.equal(badgeFor({ wasm: exact }).detail, 'WebAssembly = native, 9 tokens, same SHA-256')
})
