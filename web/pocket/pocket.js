/** The page: loads one model, runs it here and on the native server, and shows what each comparison proved. */
import { admitModel, parseGguf } from './gguf.js'
import { arithmeticCases, countDifferent } from './self_test.js'
import { Tokenizer } from './tokenizer.js'
import { NativeBridge, badgeFor, compareReplies, recordedReply, relay, tokenSha256 } from './verify_bridge.js'
import { WasmEngine } from './wasm_engine.js'
import { WebGpuEngine } from './webgpu_engine.js'
import { checkRows } from './wgsl/rows_check.js'

const LANES = ['wasm', 'webgpu', 'native', 'relay']
const CHECKS = ['arithmetic', 'rows', 'state', 'wasm', 'webgpu', 'relay']
const count = (value) => value.toLocaleString('en')

/** A check the GPU has to pass before its replies count. `of` names the words and what they should equal. */
function gpuCheck(name, total, wrong, of) {
  const text = `${count(total - wrong)} of ${count(total)} ${of}`
  return { state: wrong === 0 ? 'exact' : 'different', text, reason: `${name}: ${text}` }
}

export class Pocket {
  constructor({ document, location, fetch, gpu, WebSocket }) {
    this.at = (id) => document.getElementById(id)
    this.location = location
    this.fetch = fetch
    this.gpu = gpu
    this.WebSocket = WebSocket
  }

  /** Wires the controls and loads the model beside the page, if `prepare_model.py` has put one there. */
  async start() {
    this.at('controls').addEventListener('submit', (event) => {
      event.preventDefault()
      this.run()
    })
    this.at('stop').addEventListener('click', () => this.stopper?.abort(new Error('stopped')))
    this.at('file').addEventListener('change', async ({ target }) => {
      const [file] = target.files
      if (file) await this.load(file.name, () => file.arrayBuffer())
    })
    this.at('command').textContent = `tensorfold-native serve pocket.gguf --allowed-origin ${this.location.origin}`
    this.recording = this.#source('recorded.json').then(JSON.parse).catch(() => null)
    await this.load('pocket.gguf', async () => {
      const response = await this.fetch('pocket.gguf')
      if (!response.ok) throw new Error('There is no pocket.gguf here. Run prepare_model.py, or open a prepared file.')
      return response.arrayBuffer()
    })
  }

  async #source(name) {
    const response = await this.fetch(name)
    if (!response.ok) throw new Error(`${name} did not load (${response.status})`)
    return response.text()
  }

  /** Keeps a run and a file load from overlapping. */
  #lock(locked) {
    this.at('file').disabled = locked
    this.at('run').disabled = locked || !this.model
  }

  async load(name, read) {
    this.model = null
    this.#lock(true)
    this.at('model').textContent = `Loading ${name}`
    this.at('model-hash').textContent = ''
    this.#reset()
    try {
      if (!globalThis.crypto?.subtle) throw new Error('Open this page from http://127.0.0.1, so it can hash.')
      const bytes = new Uint8Array(await read())
      const model = admitModel(parseGguf(bytes))
      this.tokenizer = new Tokenizer(model.vocabulary)
      this.wasm = await WasmEngine.create(model, await this.#source('kernels.wat'))
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
      const size = `${model.layers.length} layers, ${count(model.parameters)} parameters`
      this.at('model').textContent = `${name}: llama, ${size}, context ${count(model.context)}`
      this.modelHash = Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('')
      this.at('model-hash').textContent = this.modelHash
      await this.#openGpu(model)
      this.model = model
    } catch (error) {
      this.at('model').textContent = error.message
    }
    this.#lock(false)
  }

  /** Opens the GPU and checks its integer-built doubles and its quantized rows before any reply counts. */
  async #openGpu(model) {
    this.webgpu?.close()
    this.webgpu = null
    try {
      const shader = await Promise.all(['forward.wgsl', 'wgsl/quant.wgsl'].map((name) => this.#source(name)))
      const webgpu = await WebGpuEngine.create(model, shader.join('\n'), this.gpu)
      const cases = arithmeticCases(this.wasm.kernels)
      const { length } = cases.expected
      const wrong = countDifferent(cases.expected, await webgpu.compute(cases.inputs))
      const rows = await checkRows(webgpu, JSON.parse(await this.#source('wgsl/native_rows.json')))
      this.gpuChecks = {
        arithmetic: gpuCheck('GPU arithmetic', length, wrong, "result words equal WebAssembly's"),
        rows: gpuCheck('GPU rows', rows.total, rows.wrong, "words of quantized rows equal native's"),
      }
      this.webgpu = webgpu
    } catch (error) {
      const failed = { state: 'idle', text: error.message }
      this.gpuChecks = { arithmetic: failed, rows: failed }
    }
    this.gpuCheck = Object.values(this.gpuChecks).find(({ state }) => state !== 'exact') ?? this.gpuChecks.arithmetic
  }

  #reset() {
    for (const lane of LANES) {
      this.#lane(lane, 'idle')
      this.at(`${lane}-text`).textContent = this.at(`${lane}-hash`).textContent = ''
    }
    this.at('relay-head').textContent = ''
    for (const check of CHECKS) this.#check(check, 'idle', 'not run')
    this.at('message').textContent = ''
    this.#badge({ level: 'none', title: 'NO PARITY CLAIM', detail: 'Nothing has been compared yet.' })
  }

  #lane(name, state, note = '') {
    this.at(`lane-${name}`).dataset.state = state
    this.at(`${name}-note`).textContent = note
  }

  #check(name, state, text) {
    this.at(`check-${name}`).dataset.state = state
    this.at(`check-${name}-text`).textContent = text
  }

  #badge({ level, title, detail }, hash = '') {
    this.at('badge').dataset.level = level
    this.at('badge-title').textContent = title
    this.at('badge-detail').textContent = detail
    this.at('badge-hash').textContent = hash
  }

  /** The request the controls describe, or a thrown reason it cannot run. */
  #request() {
    const text = this.at('prompt').value
    const tokens = Number(this.at('count').value)
    const wanted = Number(this.at('handoff').value)
    if (text === '') throw new Error('Type a prompt first.')
    if (!/^ws:\/\/(127\.0\.0\.1|localhost)(:\d+)?\//.test(this.at('server').value)) {
      throw new Error('This page only connects to ws://127.0.0.1 or ws://localhost.')
    }
    if (!Number.isInteger(tokens) || tokens < 2) throw new Error('Tokens must be a whole number, 2 or more.')
    if (!Number.isInteger(wanted) || wanted < 1) throw new Error('The hand-over must be a whole number, 1 or more.')
    const prompt = this.tokenizer.encode(text)
    const { context } = this.model
    if (prompt.length + tokens > context) {
      throw new Error(`${prompt.length} prompt tokens and ${tokens} new ones do not fit the context of ${context}.`)
    }
    return { text, prompt, tokens, wanted: Math.min(wanted, tokens - 1) }
  }

  async run() {
    this.#reset()
    let request
    try {
      request = this.#request()
    } catch (error) {
      this.at('message').textContent = error.message
      return
    }
    this.stopper = new AbortController()
    this.#lock(true)
    this.at('stop').disabled = false
    this.#badge({ level: 'running', title: 'COMPARING', detail: 'Running the same prompt on each engine.' })
    const results = { gpu: this.gpuCheck.state === 'idle' ? null : this.gpuCheck }
    for (const [name, { state, text }] of Object.entries(this.gpuChecks)) this.#check(name, state, text)
    try {
      await this.#compare(request, results, this.stopper.signal)
      this.#badge(badgeFor(results), results.native?.sha256)
    } catch (error) {
      const stopped = this.stopper.signal.aborted
      this.#badge({ level: 'none', title: stopped ? 'STOPPED' : 'NO PARITY CLAIM', detail: error.message })
    }
    this.#lock(false)
    this.at('stop').disabled = true
  }

  /** Runs `work` as one lane. A lane that fails says why and the others go on; a stop ends the whole run. */
  async #attempt(lane, signal, work) {
    this.#lane(lane, 'running', 'running')
    try {
      const began = performance.now()
      const ids = await work()
      const spent = Math.max(1, Math.round(performance.now() - began))
      const rate = Math.round((1000 * ids.length) / spent)
      this.#lane(lane, 'done', `${count(ids.length)} tokens in ${count(spent)} ms, ${count(rate)} tok/s`)
      this.at(`${lane}-hash`).textContent = await tokenSha256(ids)
      return ids
    } catch (error) {
      this.#lane(lane, 'failed', error.message)
      signal.throwIfAborted()
      return null
    }
  }

  #local(lane, engine, { prompt, tokens }, signal) {
    const reply = []
    let shown = 0
    const show = () => { this.at(`${lane}-text`).textContent = this.tokenizer.decode(reply) }
    return this.#attempt(lane, signal, async () => {
      const ids = await engine.generate(prompt, tokens, {
        signal,
        onToken: (id) => {
          reply.push(id)
          if (performance.now() - shown < 50) return
          shown = performance.now()
          show()
        },
      })
      show()
      return ids
    })
  }

  async #compare(request, results, signal) {
    const { text, prompt, tokens } = request
    const wasm = await this.#local('wasm', this.wasm, request, signal)
    let webgpu = null
    if (this.webgpu && this.gpuCheck.state === 'exact') {
      webgpu = await this.#local('webgpu', this.webgpu, request, signal)
      if (wasm && webgpu) await this.#compareState(results)
    } else {
      this.#lane('webgpu', 'skipped', this.webgpu ? 'its arithmetic is wrong here' : this.gpuCheck.text)
    }
    let bridge = null
    const onText = (delta) => { this.at('native-text').textContent += delta }
    try {
      await this.#attempt('native', signal, async () => {
        bridge = await NativeBridge.open(this.at('server').value, { WebSocket: this.WebSocket })
        results.native = await bridge.generate(text, tokens, { onText, signal })
        return results.native.ids
      })
      const live = results.native !== undefined
      if (!live && !await this.#useRecording(request, results)) return
      for (const [name, ids] of [['wasm', wasm], ['webgpu', webgpu]]) {
        if (!ids) continue
        results[name] = await compareReplies(prompt.length, ids, results.native)
        this.#showParity(name, results[name])
      }
      if (live) await this.#relay(request, bridge, results, signal)
    } finally {
      bridge?.close()
    }
  }

  /** Puts native's recorded reply in the native lane when no server gave one; false if none fits this request. */
  async #useRecording({ text, tokens }, results) {
    this.#lane('relay', 'skipped', 'needs the native server')
    const native = await recordedReply(await this.recording, this.modelHash, text, tokens)
    if (!native) return false
    results.native = native
    const why = this.at('native-note').textContent
    this.#lane('native', 'recorded', `${why}, so this is the reply recorded from ${native.recordedFrom}`)
    this.at('native-text').textContent = this.tokenizer.decode(native.ids)
    this.at('native-hash').textContent = native.sha256
    return true
  }

  /** Every K/V value, the last logits and the last FP64 results, WebGPU against WebAssembly. */
  async #compareState(results) {
    const expected = this.wasm.snapshot()
    const wrong = countDifferent(expected, await this.webgpu.snapshot())
    const total = expected.length
    const text = `${count(total - wrong)} of ${count(total)} words of K/V rows, logits and shares are equal`
    results.gpu = { state: wrong === 0 ? 'exact' : 'different', reason: `GPU state: ${text}` }
    this.#check('state', results.gpu.state, text)
  }

  #showParity(name, check) {
    const text = check.state === 'exact' ? `${count(check.tokens)} tokens, same SHA-256` : check.reason
    this.#check(name, check.state === 'unknown' ? 'idle' : check.state, text)
  }

  async #relay({ prompt, tokens, wanted }, bridge, results, signal) {
    const engine = this.webgpu && this.gpuCheck.state === 'exact' ? this.webgpu : this.wasm
    const head = []
    let handoff = null
    const ids = await this.#attempt('relay', signal, async () => {
      const run = await relay({
        engine, bridge, tokenizer: this.tokenizer, prompt, count: tokens, wanted, signal,
        onToken: (id) => {
          head.push(id)
          this.at('relay-head').textContent = this.tokenizer.decode(head)
        },
        onText: (delta) => { this.at('relay-text').textContent += delta },
      })
      handoff = run.handoff
      return run.ids
    })
    if (!ids) return
    if (handoff === null) {
      this.#check('relay', 'idle', 'the reply ended before a token where it could hand over')
      return
    }
    this.at('relay-text').textContent = this.tokenizer.decode(ids.slice(handoff), true)
    results.relayed = await compareReplies(prompt.length, ids, results.native)
    this.#showParity('relay', results.relayed)
    if (results.relayed.state === 'exact') {
      this.#check('relay', 'exact', `${handoff} tokens here, ${ids.length - handoff} on the server, same SHA-256`)
    }
  }
}

if (typeof document !== 'undefined') {
  const { location, fetch, navigator, WebSocket } = globalThis
  new Pocket({ document, location, fetch: fetch.bind(globalThis), gpu: navigator.gpu, WebSocket }).start()
}
