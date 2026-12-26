/** Records native's replies for the tests, and for the page if pocket.gguf is there. Takes the server's path. */
import { execFileSync, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { admitModel, parseGguf } from '../../pocket/gguf.js'
import { Tokenizer } from '../../pocket/tokenizer.js'
import { NativeBridge, relay } from '../../pocket/verify_bridge.js'
import { GOLDEN_MODELS, QUANT_MODELS, pairedCharacter, tinyModel } from './tiny_model.mjs'

const ORIGIN = 'http://127.0.0.1:8099'
const COUNT = 64
const HANDOFF = 20
const PAGE_PROMPT = 'Once upon a time'
const PAGE_COUNT = 256
const TEXTS = [
  '', ' ', '  ', 'the', ' the', 'the one', 'then she', 'abc  bc', 'tthhee', 'a\nb\tc', 'on\u2581the', '<s>', '</s> the',
  '<unk>', '<0x41>', 'caf\u00e9 \u00e9t\u00e9', 'A \u{1f600} the', '\u4e2d\u6587', '\u0000then', 'an a an',
  `the ${pairedCharacter(4)}`,
]
// Token a comes before token b: the cancelling model gives them opposite values.
const PROMPTS = ['the one', `nasbo ${pairedCharacter(9)}${pairedCharacter(30)} then she \u00e9 \u{1f600}`]

class FromPage extends WebSocket {
  constructor(url) {
    super(url, { headers: { origin: ORIGIN } })
  }
}

async function freePort() {
  const server = createServer()
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  const { port } = server.address()
  await new Promise((resolve) => server.close(resolve))
  return port
}

/** Serves `file` with the native build, runs `work` with an open bridge and the port, then stops the server. */
async function serving(native, home, file, work) {
  const port = await freePort()
  const model = join(home, 'model.gguf')
  writeFileSync(model, file)
  const flags = ['serve', model, '--host', '127.0.0.1', '--port', String(port), '--allowed-origin', ORIGIN]
  const env = { ...process.env, HOME: home, TENSORFOLD_NO_LIVE: '1' }
  const child = spawn(native, flags, { env, stdio: ['ignore', 'ignore', 'pipe'] })
  let log = ''
  child.stderr.on('data', (data) => { log += data })
  const over = new Promise((resolve) => child.once('exit', resolve))
  try {
    for (let tries = 0; ; tries++) {
      const options = { WebSocket: FromPage }
      const bridge = await NativeBridge.open(`ws://127.0.0.1:${port}/v1/responses`, options).catch(() => null)
      if (bridge) return await work(bridge, port)
      if (tries > 100 || child.exitCode !== null) throw new Error(`the server did not start: ${log.slice(-800)}`)
      await new Promise((resolve) => setTimeout(resolve, 200))
    }
  } finally {
    child.kill()
    await over
  }
}

async function ask(bridge, input, count) {
  let text = ''
  const reply = await bridge.generate(input, count, { onText: (delta) => { text += delta } })
  return { input, count, prompt_tokens: reply.promptTokens, token_sha256: reply.sha256, text, token_ids: reply.ids }
}

/** The raw frames of one short reply, as the server sends them. */
function transcript(port, input, count) {
  return new Promise((resolve, reject) => {
    const socket = new FromPage(`ws://127.0.0.1:${port}/v1/responses`)
    const frames = []
    const request = { type: 'response.create', input, temperature: 0, max_output_tokens: count, store: false }
    socket.onopen = () => socket.send(JSON.stringify({ ...request, return_token_ids: true }))
    socket.onerror = reject
    socket.onmessage = ({ data }) => {
      frames.push(JSON.parse(data))
      if (!/^response\.(completed|incomplete|failed)$/.test(frames.at(-1).type)) return
      socket.close()
      resolve(frames)
    }
  })
}

async function encodings(port) {
  const out = {}
  for (const text of TEXTS) {
    const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions/render`, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: text }] }),
    })
    const { prompt_token_ids: ids } = await response.json()
    if (ids) out[text] = ids
  }
  return out
}

/** An engine that repeats a recorded reply, so what native is asked to continue never depends on our engines. */
const replay = (ids) => ({
  generate: async (prompt, count, { until }) => {
    const at = ids.findIndex((_, i) => until(ids.slice(0, i + 1)))
    return ids.slice(0, at + 1)
  },
})

const oneLine = (_, ids) => `[${ids.replace(/\s+/g, ' ')}]`

function save(url, value) {
  writeFileSync(url, `${JSON.stringify(value, null, 1).replace(/\[\s+(\d[\d,\s]*?)\s+\]/g, oneLine)}\n`)
}

const native = process.argv[2]
const prepared = new URL('../../pocket/pocket.gguf', import.meta.url)
const home = mkdtempSync(join(tmpdir(), 'pocket-record-'))
const recorded = { native: execFileSync(native, ['--version'], { encoding: 'utf8' }).trim(), models: {} }
try {
  for (const [name, recipe] of Object.entries(GOLDEN_MODELS)) {
    const file = tinyModel(recipe)
    const tokenizer = new Tokenizer(admitModel(parseGguf(file)).vocabulary)
    await serving(native, home, file, async (bridge, port) => {
      const replies = []
      for (const prompt of PROMPTS) replies.push(await ask(bridge, prompt, COUNT))
      if (name === 'f32') {
        recorded.encodings = await encodings(port)
        recorded.transcript = await transcript(port, PROMPTS[0], 3)
        const recorder = { generate: async (input, count) => {
          replies.push(await ask(bridge, input, count))
          const { prompt_tokens: promptTokens, token_ids: ids } = replies.at(-1)
          return { promptTokens, ids }
        } }
        const engine = replay(replies[0].token_ids)
        const prompt = tokenizer.encode(PROMPTS[0])
        await relay({ engine, bridge: recorder, tokenizer, prompt, count: COUNT, wanted: HANDOFF })
      }
      recorded.models[name] = replies
    })
  }
  const quantized = JSON.parse(readFileSync(new URL('native_quant.json', import.meta.url), 'utf8'))
  for (const [name, replies] of Object.entries(quantized.models)) {
    await serving(native, home, tinyModel(QUANT_MODELS[name]), async (bridge) => {
      for (const { input, count, token_ids } of replies) {
        if ((await ask(bridge, input, count)).token_ids.join() === token_ids.join()) continue
        throw new Error(`${name}: the server and native_quant.json differ after ${JSON.stringify(input)}`)
      }
    })
  }
  save(new URL('native_replies.json', import.meta.url), recorded)
  if (existsSync(prepared)) {
    const file = readFileSync(prepared)
    const model_sha256 = createHash('sha256').update(file).digest('hex')
    const { text, ...reply } = await serving(native, home, file, (bridge) => ask(bridge, PAGE_PROMPT, PAGE_COUNT))
    const source = `${recorded.native} on ${process.platform} ${process.arch}`
    save(new URL('../../pocket/recorded.json', import.meta.url), { native: source, model_sha256, ...reply })
  }
} finally {
  rmSync(home, { recursive: true })
}
