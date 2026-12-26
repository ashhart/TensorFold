/** Runs an admitted llama model token by token on the f64 WebAssembly kernels. */
import { cosSin, ropeFrequencies } from './exact_math.js'
import { floatBits } from './gguf.js'
import { assemble } from './wat.js'
import { BLOCKS, repack } from './wgsl/quant.js'

const PAGE = 65536

export class WasmEngine {
  /** `source` is the text of kernels.wat. */
  static async create(model, source) {
    const { instance } = await WebAssembly.instantiate(assemble(source))
    return new WasmEngine(model, instance.exports)
  }

  constructor(model, kernels) {
    this.model = model
    this.kernels = kernels
    this.end = PAGE
    const put = (data) => {
      const at = this.#place(Math.ceil(data.byteLength / 4))
      new Uint8Array(kernels.memory.buffer, at, data.byteLength).set(
        new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      )
      return at
    }
    const load = (tensor) => {
      if (!BLOCKS[tensor.kind]) return { at: put(floatBits(tensor)) }
      const { span, codes, scales, biases } = repack(tensor.kind, tensor.bytes)
      return { span, at: put(codes), scales: put(scales), biases: put(biases) }
    }
    const { hidden, intermediate, heads, kvHeads, headDim } = model
    this.embedding = load(model.embedding)
    this.head = model.head === model.embedding ? this.embedding : load(model.head)
    this.outputNorm = load(model.outputNorm)
    this.layers = model.layers.map((layer) => Object.fromEntries(Object.entries(layer).map(([k, t]) => [k, load(t)])))
    this.kvDim = kvHeads * headDim
    this.pairs = model.ropeDims / 2
    this.frequencies = ropeFrequencies(model.ropeBase, model.ropeDims)
    this.x = this.#place(hidden)
    this.xn = this.#place(hidden)
    this.q = this.#place(heads * headDim)
    this.mixed = this.#place(heads * headDim)
    this.o = this.#place(hidden)
    this.gate = this.#place(intermediate)
    this.up = this.#place(intermediate)
    this.logits = this.#place(model.rows)
    this.trig = this.#place(model.ropeDims * 2)
    this.cache = this.end
  }

  /** Reserves `words` 32-bit words on an 8-byte boundary and grows the memory to hold them. */
  #place(words) {
    const at = this.end
    this.end = at + Math.ceil(words / 2) * 8
    const { memory } = this.kernels
    const missing = this.end - memory.buffer.byteLength
    if (missing > 0) memory.grow(Math.ceil(missing / PAGE))
    return at
  }

  /** x = row `token` of the embedding table. */
  #embed(token) {
    const { embedding: { at, span, scales, biases }, kernels: { memory: { buffer } }, model: { hidden } } = this
    const x = new Float32Array(buffer, this.x, hidden)
    const first = token * hidden
    if (span === undefined) {
      new Uint8Array(buffer).copyWithin(this.x, at + 4 * first, at + 4 * (first + hidden))
      return
    }
    const codes = new Uint8Array(buffer, at + first, hidden)
    const scale = new Float32Array(buffer, scales + (4 * first) / span, hidden / span)
    const bias = new Float32Array(buffer, biases + (4 * first) / span, hidden / span)
    for (let c = 0; c < hidden; c++) x[c] = scale[Math.floor(c / span)] * codes[c] + bias[Math.floor(c / span)]
  }

  /** out[r] = row r of `matrix` times x, rounded once to FP32. */
  #project({ at, span, scales, biases }, rows, cols, x, out) {
    if (span === undefined) this.kernels.project(at, rows, cols, x, out)
    else this.kernels.affine(at, scales, biases, span, rows, cols, x, out)
  }

  /** Empties the KV cache and sizes it for `capacity` tokens. */
  open(capacity) {
    this.end = this.cache
    this.capacity = capacity
    this.length = 0
    this.scores = this.#place(capacity * 2)
    this.keys = this.#place(this.model.layers.length * capacity * this.kvDim)
    this.values = this.#place(this.model.layers.length * capacity * this.kvDim)
  }

  /** Feeds one token; returns the greedy next token when `choose` is set. */
  step(token, choose) {
    const { kernels: k, model: m, kvDim, x, xn, q, mixed, o, gate, up } = this
    const { hidden, heads, kvHeads, headDim, eps } = m
    const position = this.length
    if (position >= this.capacity) throw new Error('the KV cache is full')
    const memory = k.memory.buffer
    const trig = new Float64Array(memory, this.trig, this.pairs * 2)
    this.frequencies.forEach((frequency, i) => trig.set(cosSin(position * frequency), 2 * i))
    this.#embed(token)
    const by = 1 / Math.sqrt(headDim)
    this.layers.forEach((layer, l) => {
      const first = l * this.capacity * kvDim * 4
      const row = first + position * kvDim * 4
      k.norm(x, layer.attnNorm.at, hidden, eps, xn)
      this.#project(layer.q, heads * headDim, hidden, xn, q)
      this.#project(layer.k, kvDim, hidden, xn, this.keys + row)
      this.#project(layer.v, kvDim, hidden, xn, this.values + row)
      k.rope(q, heads, headDim, this.pairs, this.trig)
      k.rope(this.keys + row, kvHeads, headDim, this.pairs, this.trig)
      for (let h = 0; h < heads; h++) {
        const shared = first + Math.floor(h / (heads / kvHeads)) * headDim * 4
        const at = h * headDim * 4
        const [keys, values] = [this.keys + shared, this.values + shared]
        k.attend(q + at, keys, values, kvDim * 4, position + 1, headDim, by, this.scores, mixed + at)
      }
      this.#project(layer.o, hidden, heads * headDim, mixed, o)
      k.add(x, o, hidden)
      k.norm(x, layer.ffnNorm.at, hidden, eps, xn)
      this.#project(layer.gate, m.intermediate, hidden, xn, gate)
      this.#project(layer.up, m.intermediate, hidden, xn, up)
      k.gate(gate, up, m.intermediate)
      this.#project(layer.down, hidden, m.intermediate, gate, o)
      k.add(x, o, hidden)
    })
    this.length = position + 1
    if (!choose) return undefined
    this.inverse = k.norm(x, this.outputNorm.at, hidden, eps, xn)
    this.#project(this.head, m.rows, hidden, xn, this.logits)
    const next = k.argmax(this.logits, m.choices)
    if (next < 0) throw new Error('the model produced a logit that is not finite')
    return next
  }

  /** Greedy reply of up to `count` tokens. A stop token ends it and counts, as in the server's hash. */
  async generate(prompt, count, { onToken, signal, until } = {}) {
    this.open(prompt.length + count)
    const reply = []
    let resting = performance.now()
    let next
    for (let i = 0; reply.length < count; i++) {
      next = this.step(i < prompt.length ? prompt[i] : next, i + 1 >= prompt.length)
      if (next !== undefined) {
        reply.push(next)
        onToken?.(next)
        if (this.model.vocabulary.stops.includes(next) || until?.(reply)) break
      }
      if (performance.now() - resting > 12) {
        await new Promise((resolve) => setTimeout(resolve))
        signal?.throwIfAborted()
        resting = performance.now()
      }
    }
    return reply
  }

  /** The K/V rows and last logits as FP32 bits, then the last head's shares and the last norm as FP64 bits. */
  snapshot() {
    const { length, kvDim } = this
    const words = (at, count) => new Uint32Array(this.kernels.memory.buffer, at, count)
    const rows = this.layers.flatMap((_, l) => [this.keys, this.values].map((base) => (
      words(base + l * this.capacity * kvDim * 4, length * kvDim))))
    const norm = new Uint32Array(new Float64Array([this.inverse]).buffer)
    const parts = [...rows, words(this.logits, this.model.rows), words(this.scores, 2 * length), norm]
    const out = new Uint32Array(parts.reduce((sum, part) => sum + part.length, 0))
    let used = 0
    for (const part of parts) {
      out.set(part, used)
      used += part.length
    }
    return out
  }
}
