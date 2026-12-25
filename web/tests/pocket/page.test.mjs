/** The whole page: pocket.js on the elements of index.html, with the fake GPU and a recorded native server. */
import { strict as assert } from 'node:assert'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { Pocket } from '../../pocket/pocket.js'
import { tokenSha256 } from '../../pocket/verify_bridge.js'
import { fakeGpu } from './fake_gpu.mjs'
import { NoServer, fakeDocument, fakeFetch, pageFile, recordedServer } from './fake_page.mjs'
import { tinyModel } from './tiny_model.mjs'

const native = JSON.parse(readFileSync(new URL('native_replies.json', import.meta.url), 'utf8'))
const [whole] = native.models.f32
const LANES = ['wasm', 'webgpu', 'native', 'relay']

const recorded = recordedServer(native.models.f32)

async function open({ WebSocket = recorded, gpu = fakeGpu(), model = tinyModel(), fetch } = {}) {
  const document = fakeDocument()
  const location = { origin: 'http://127.0.0.1:8099' }
  const page = new Pocket({ document, location, fetch: fetch ?? fakeFetch(model), gpu, WebSocket })
  await page.start()
  const at = (id) => document.getElementById(id)
  Object.assign(at('prompt'), { value: whole.input })
  Object.assign(at('count'), { value: String(whole.count) })
  Object.assign(at('handoff'), { value: '20' })
  return { page, at }
}

test('all four lanes give the native tokens and the badge says so', async () => {
  const { page, at } = await open()
  assert.equal(at('run').disabled, false)
  await page.run()
  assert.deepEqual(LANES.map((lane) => at(`${lane}-hash`).textContent), LANES.map(() => whole.token_sha256))
  assert.equal(at('badge').dataset.level, 'exact')
  assert.equal(at('badge-detail').textContent, 'WebAssembly, WebGPU, Relay = native, 64 tokens, same SHA-256')
  assert.equal(at('badge-hash').textContent, whole.token_sha256)
  for (const check of ['arithmetic', 'rows', 'state', 'wasm', 'webgpu', 'relay']) {
    assert.equal(at(`check-${check}`).dataset.state, 'exact', check)
  }
  for (const lane of ['wasm', 'webgpu', 'native']) assert.equal(at(`${lane}-text`).textContent, whole.text, lane)
  assert.equal(at('relay-head').textContent + at('relay-text').textContent, whole.text)
  assert.deepEqual([at('run').disabled, at('stop').disabled, at('file').disabled], [false, true, false])
})

test('one different native token turns the badge red', async () => {
  const change = (reply) => {
    const token_ids = reply.token_ids.with(-1, 300)
    return { ...reply, token_ids, token_sha256: createHash('sha256').update(token_ids.join()).digest('hex') }
  }
  const { page, at } = await open({ WebSocket: recordedServer(native.models.f32, change) })
  await page.run()
  assert.equal(at('badge').dataset.level, 'different')
  assert.match(at('badge-detail').textContent, /WebAssembly: token 64 differs/)
})

test('a server with another model gives no parity claim', async () => {
  const change = (reply) => ({ ...reply, prompt_tokens: 7 })
  const { page, at } = await open({ WebSocket: recordedServer(native.models.f32, change), gpu: null })
  await page.run()
  assert.equal(at('badge').dataset.level, 'none')
  assert.match(at('badge-detail').textContent, /read 7 prompt tokens and this page 4/)
})

test('without a server the page still compares its two engines, and claims no more', async () => {
  const { page, at } = await open({ WebSocket: NoServer })
  await page.run()
  assert.deepEqual([at('badge').dataset.level, at('badge-title').textContent], ['local', 'LOCAL ONLY'])
  assert.equal(at('lane-relay').dataset.state, 'skipped')
})

/** The page's files with a recording of native's reply to the test model, which `change` can falsify. */
function withRecording(change = (recording) => recording) {
  const model = tinyModel()
  const model_sha256 = createHash('sha256').update(model).digest('hex')
  const recording = JSON.stringify(change({ ...whole, native: 'a test server', model_sha256 }))
  const files = fakeFetch(model)
  return async (name) => (name === 'recorded.json' ? { ok: true, text: async () => recording } : files(name))
}

test('without a server a recorded native reply counts, and the badge says it is a recording', async () => {
  const { page, at } = await open({ WebSocket: NoServer, fetch: withRecording() })
  await page.run()
  assert.deepEqual([at('badge').dataset.level, at('badge-title').textContent], ['recorded', 'MATCHES A RECORDING'])
  const same = 'WebAssembly, WebGPU = the reply recorded from a test server, 64 tokens, same SHA-256'
  assert.equal(at('badge-detail').textContent, `${same}. No server replied.`)
  assert.match(at('native-note').textContent, /^no native server answered .*, so this is the reply recorded from a /)
  assert.deepEqual([at('native-text').textContent, at('native-hash').textContent], [whole.text, whole.token_sha256])
  assert.deepEqual([at('lane-native'), at('lane-relay')].map((lane) => lane.dataset.state), ['recorded', 'skipped'])
})

test('a reply that differs from the recording is not exact, and a live reply is used before a recording', async () => {
  const change = (recording) => ({ ...recording, token_ids: recording.token_ids.with(9, 300) })
  const alone = await open({ WebSocket: NoServer, fetch: withRecording(change), gpu: null })
  await alone.page.run()
  assert.equal(alone.at('badge-detail').textContent, 'WebAssembly: token 10 differs: a result is wrong')
  const live = await open({ fetch: withRecording(change), gpu: null })
  await live.page.run()
  assert.equal(live.at('badge').dataset.level, 'exact')
})

test('the recording that ships has the hash native gave and fits the page as it opens', async () => {
  const recording = JSON.parse(pageFile('recorded.json'))
  assert.equal(await tokenSha256(recording.token_ids), recording.token_sha256)
  const at = (id) => fakeDocument().getElementById(id).value
  assert.equal(at('prompt'), recording.input)
  assert.ok(Number(at('count')) <= recording.token_ids.length)
})

test('without WebGPU the WebAssembly reply still counts', async () => {
  const { page, at } = await open({ gpu: null })
  await page.run()
  assert.equal(at('badge-detail').textContent, 'WebAssembly, Relay = native, 64 tokens, same SHA-256')
  assert.match(at('webgpu-note').textContent, /no WebGPU adapter/)
})

for (const [what, shader, from, to, reason] of [
  ['rounds wrongly', 'forward.wgsl', 'let tie = (m.x & 0x3ffu) == 0x200u;', 'let tie = false;',
    /GPU arithmetic: [\d,]+ of 16,384/],
  ['gets two words of all quantized rows wrong', 'wgsl/quant.wgsl', '- 2u - op.bits;', '- 1u - op.bits;',
    /GPU rows: 294,564 of 294,566/],
]) {
  test(`a GPU that ${what} runs no reply and turns the badge red`, async () => {
    const files = fakeFetch(tinyModel())
    const fetch = async (name) => {
      const file = await files(name)
      return name === shader ? { ...file, text: async () => (await file.text()).replace(from, to) } : file
    }
    const { page, at } = await open({ fetch })
    await page.run()
    assert.equal(at('badge').dataset.level, 'different')
    assert.match(at('badge-detail').textContent, reason)
    assert.equal(at('webgpu-hash').textContent, '')
  })
}

test('stopping ends the run and claims nothing', async () => {
  const { page, at } = await open({ gpu: null })
  Object.assign(at('count'), { value: '240' })
  const running = page.run()
  at('stop').handlers.click()
  await running
  assert.deepEqual([at('badge').dataset.level, at('badge-title').textContent], ['none', 'STOPPED'])
  assert.equal(at('run').disabled, false)
})

test('says what is wrong with a request or a file', async () => {
  const { page, at } = await open({ gpu: null })
  for (const [id, value, message] of [
    ['prompt', '', /Type a prompt/], ['count', '1', /2 or more/], ['handoff', '0', /1 or more/],
    ['count', '4000', /do not fit the context of 256/], ['server', 'ws://example.com/v1/responses', /only connects to/],
  ]) {
    const before = at(id).value
    at(id).value = value
    await page.run()
    assert.match(at('message').textContent, message)
    at(id).value = before
  }
  const missing = await open({ model: null, fetch: fakeFetch() })
  assert.match(missing.at('model').textContent, /no pocket\.gguf/)
  assert.equal(missing.at('run').disabled, true)
  at('file').files = [{ name: 'notes.txt', arrayBuffer: async () => new ArrayBuffer(64) }]
  await at('file').handlers.change({ target: at('file') })
  assert.equal(at('run').disabled, true)
})

test('the page loads nothing from another site and allows no inline code', () => {
  const html = pageFile('index.html')
  assert.doesNotMatch(html, /https?:\/\/(?!127\.0\.0\.1)/)
  assert.doesNotMatch(html, /<style|\sstyle=|\son[a-z]+=|<script(?![^>]*\ssrc=)/)
  const policy = /http-equiv="Content-Security-Policy"\s+content="([^"]*)"/.exec(html)[1]
  assert.match(policy, /default-src 'none'/)
  assert.doesNotMatch(policy, /'unsafe-inline'|'unsafe-eval'/)
  for (const name of ['pocket.js', 'pocket.css', 'verify_bridge.js', 'wasm_engine.js', 'webgpu_engine.js']) {
    assert.doesNotMatch(pageFile(name), /https?:\/\/(?!127\.0\.0\.1)/, name)
  }
})
