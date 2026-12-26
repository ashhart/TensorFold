/** Runs an admitted llama model on WebGPU, several tokens per submit, with doubles built from 32-bit integers. */
import { cosSin, ropeFrequencies } from './exact_math.js'
import { floatBits } from './gguf.js'
import { BLOCKS, repack, shaderWords } from './wgsl/quant.js'

/** The members of `struct Op` in forward.wgsl, in order. */
export const OP_FIELDS = [
  'count', 'cols', 'weight', 'weight2', 'src', 'dst', 'stride', 'residual', 'heads', 'group', 'width', 'capacity',
  'scores', 'spare', 'trig', 'eps_low', 'eps_high', 'by_low', 'by_high', 'size_low', 'size_high', 'bits', 'span',
  'scales', 'biases',
]

const ENTRY_POINTS = [
  'embed', 'project', 'gate', 'norm_inverse', 'norm_apply', 'rope', 'attention_score', 'attention_top', 'attention_exp',
  'attention_total', 'attention_share', 'attention_blend', 'choose', 'self_test', 'affine_embed', 'affine_project',
  'activate', 'fp8_values', 'fp8_project',
]

const wide = (count) => Math.ceil(count / 64)

const doubleWords = (value) => [...new Uint32Array(new Float64Array([value]).buffer)]

export class WebGpuEngine {
  /** `source` is the text of forward.wgsl followed by that of wgsl/quant.wgsl. */
  static async create(model, source, gpu = globalThis.navigator?.gpu) {
    const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new Error('this browser offers no WebGPU adapter')
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits
    const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } })
    const engine = new WebGpuEngine(model, device)
    await engine.#compile(source)
    return engine
  }

  constructor(model, device) {
    this.model = model
    this.device = device
    this.fault = null
    const alignment = device.limits.minUniformBufferOffsetAlignment
    this.slot = Math.ceil((4 * OP_FIELDS.length) / alignment) * alignment
    this.frequencies = ropeFrequencies(model.ropeBase, model.ropeDims)
    device.addEventListener('uncapturederror', ({ error }) => { this.fault ??= new Error(`WebGPU: ${error.message}`) })
    device.lost.then(({ message }) => { this.fault ??= new Error(`the GPU was lost: ${message}`) })
    this.#loadWeights()
  }

  /** Frees the GPU memory; the engine cannot run afterwards. */
  close() {
    this.device.destroy()
  }

  #buffer(words, usage, what) {
    const { maxBufferSize, maxStorageBufferBindingSize } = this.device.limits
    const size = 4 * words
    if (size > Math.min(maxBufferSize, maxStorageBufferBindingSize)) {
      throw new Error(`${what} needs ${Math.ceil(size / 2 ** 20)} MiB, more than this GPU binds at once`)
    }
    return this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST })
  }

  #loadWeights() {
    const { model } = this
    const tensors = new Map()
    let words = 0
    const place = (tensor) => {
      if (!tensors.has(tensor)) {
        const count = tensor.shape.reduce((a, b) => a * b, 1)
        const { bits, span } = BLOCKS[tensor.kind] ?? {}
        const matrix = { weight: words }
        if (span === undefined) {
          words += count
        } else {
          matrix.scales = words + (count / 32) * bits
          matrix.biases = matrix.scales + count / span
          words = matrix.biases + count / span
        }
        tensors.set(tensor, { ...matrix, bits, span })
      }
      return tensors.get(tensor)
    }
    this.at = {
      embedding: place(model.embedding), head: place(model.head), outputNorm: place(model.outputNorm),
      layers: model.layers.map((layer) => Object.fromEntries(Object.entries(layer).map(([k, t]) => [k, place(t)]))),
    }
    this.weights = this.#buffer(words, GPUBufferUsage.STORAGE, 'the model')
    for (const [tensor, { weight }] of tensors) {
      const data = BLOCKS[tensor.kind] ? shaderWords(repack(tensor.kind, tensor.bytes)) : floatBits(tensor)
      this.device.queue.writeBuffer(this.weights, 4 * weight, data)
    }
  }

  async #compile(source) {
    const { device } = this
    const module = device.createShaderModule({ code: source })
    const { messages } = await module.getCompilationInfo()
    const error = messages.find((m) => m.type === 'error')
    if (error) throw new Error(`the shader does not compile, line ${error.lineNum}: ${error.message}`)
    const entry = (binding, type, hasDynamicOffset = false) => (
      { binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset } })
    this.layouts = [
      device.createBindGroupLayout({
        entries: [entry(0, 'read-only-storage'), entry(1, 'storage'), entry(2, 'uniform', true)],
      }),
      device.createBindGroupLayout({ entries: [entry(0, 'uniform', true)] }),
    ]
    const layout = device.createPipelineLayout({ bindGroupLayouts: this.layouts })
    this.pipelines = Object.fromEntries(await Promise.all(ENTRY_POINTS.map(async (entryPoint) => [
      entryPoint, await device.createComputePipelineAsync({ layout, compute: { module, entryPoint } }),
    ])))
  }

  /** Allocates the state, the position slots and the operation slots for a run of up to `capacity` tokens. */
  #open(capacity) {
    this.capacity = capacity
    this.length = 0
    let words = 0
    const place = (count) => {
      const at = words
      words += count
      return at
    }
    const { hidden, intermediate, heads, kvHeads, headDim, ropeDims, rows, layers } = this.model
    const kvDim = kvHeads * headDim
    this.kvDim = kvDim
    this.on = {
      tokens: place(capacity + 1), faults: place(1), x: place(hidden), xn: place(hidden), q: place(heads * headDim),
      mixed: place(heads * headDim), gate: place(intermediate), up: place(intermediate), logits: place(rows),
      spare: place(2 * heads),
      scores: place(2 * heads * capacity), trig: place(2 * ropeDims * capacity),
      keys: place(layers.length * capacity * kvDim), values: place(layers.length * capacity * kvDim),
    }
    this.#bind(words, this.#plan(), capacity)
    const turns = new Uint32Array(2 * ropeDims * capacity)
    for (let p = 0; p < capacity; p++) {
      turns.set(this.frequencies.flatMap((f) => cosSin(p * f).flatMap(doubleWords)), 2 * ropeDims * p)
    }
    this.device.queue.writeBuffer(this.state, 4 * this.on.trig, turns)
  }

  #bind(words, ops, positions, weights = this.weights) {
    const { device, slot } = this
    for (const buffer of this.owned ?? []) buffer.destroy()
    this.state = this.#buffer(words, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, 'the context')
    const slots = this.#buffer((ops.length * slot) / 4, GPUBufferUsage.UNIFORM, 'the plan')
    const steps = this.#buffer((positions * slot) / 4, GPUBufferUsage.UNIFORM, 'the plan')
    this.owned = [this.state, slots, steps]
    const fields = new Uint32Array((ops.length * slot) / 4)
    ops.forEach((op, i) => fields.set(OP_FIELDS.map((name) => op.fields[name] ?? 0), (i * slot) / 4))
    device.queue.writeBuffer(slots, 0, fields)
    const numbers = new Uint32Array((positions * slot) / 4)
    for (let p = 0; p < positions; p++) numbers[(p * slot) / 4] = p
    device.queue.writeBuffer(steps, 0, numbers)
    const bind = (layout, buffers) => device.createBindGroup({
      layout, entries: buffers.map((resource, binding) => ({ binding, resource })),
    })
    this.ops = ops
    this.groups = [
      bind(this.layouts[0], [
        { buffer: weights }, { buffer: this.state }, { buffer: slots, size: 4 * OP_FIELDS.length },
      ]),
      bind(this.layouts[1], [{ buffer: steps, size: 4 }]),
    ]
  }

  /** One token step as a list of dispatches, in the order zig/src/native/gguf_cpu_forward.zig computes it. */
  #plan() {
    const { model: m, at, on, capacity, kvDim } = this
    const { hidden, intermediate, heads, kvHeads, headDim } = m
    const [eps_low, eps_high] = doubleWords(m.eps)
    const [by_low, by_high] = doubleWords(1 / Math.sqrt(headDim))
    const [size_low, size_high] = doubleWords(hidden)
    const ops = []
    let last = false
    const add = (entry, groups, fields) => ops.push({ entry, groups, fields, last })
    const project = (matrix, src, cols, dst, count, more) => (
      add(matrix.span ? 'affine_project' : 'project', wide(count), { ...matrix, src, cols, dst, count, ...more }))
    const norm = ({ weight }) => {
      const fields = {
        count: hidden, src: on.x, dst: on.xn, spare: on.spare, weight, eps_low, eps_high, size_low, size_high,
      }
      add('norm_inverse', 1, fields)
      add('norm_apply', wide(hidden), fields)
    }
    add(at.embedding.span ? 'affine_embed' : 'embed', wide(hidden), {
      ...at.embedding, count: hidden, src: on.tokens, dst: on.x,
    })
    at.layers.forEach((w, l) => {
      const keys = on.keys + l * capacity * kvDim
      const values = on.values + l * capacity * kvDim
      const pairs = m.ropeDims / 2
      const head = {
        heads, group: heads / kvHeads, width: headDim, capacity, stride: kvDim, scores: on.scores, spare: on.spare,
      }
      const perScore = (position) => wide(heads * (position + 1))
      norm(w.attnNorm)
      project(w.q, on.xn, hidden, on.q, heads * headDim)
      project(w.k, on.xn, hidden, keys, kvDim, { stride: kvDim })
      project(w.v, on.xn, hidden, values, kvDim, { stride: kvDim })
      add('rope', wide(heads * pairs), { count: pairs, heads, width: headDim, trig: on.trig, dst: on.q })
      add('rope', wide(kvHeads * pairs), {
        count: pairs, heads: kvHeads, width: headDim, trig: on.trig, dst: keys, stride: kvDim,
      })
      add('attention_score', perScore, { ...head, src: on.q, dst: keys, by_low, by_high })
      add('attention_top', heads, head)
      add('attention_exp', perScore, head)
      add('attention_total', heads, head)
      add('attention_share', perScore, head)
      add('attention_blend', wide(heads * headDim), { ...head, src: values, dst: on.mixed })
      project(w.o, on.mixed, heads * headDim, on.x, hidden, { residual: 1 })
      norm(w.ffnNorm)
      if (w.gate.span || w.up.span) {
        project(w.gate, on.xn, hidden, on.gate, intermediate)
        project(w.up, on.xn, hidden, on.up, intermediate)
        add('activate', wide(intermediate), { count: intermediate, src: on.up, dst: on.gate })
      } else {
        add('gate', wide(intermediate), {
          count: intermediate, cols: hidden, weight: w.gate.weight, weight2: w.up.weight, src: on.xn, dst: on.gate,
        })
      }
      project(w.down, on.gate, intermediate, on.x, hidden, { residual: 1 })
    })
    last = true
    norm(at.outputNorm)
    project(at.head, on.xn, hidden, on.logits, m.rows)
    add('choose', 1, { count: m.choices, src: on.logits, dst: on.tokens, spare: on.faults })
    return ops
  }

  /** Records the steps from `start` to `end`; only steps from `choosing` on compute logits and choose a token. */
  #record(start, end, choosing) {
    const encoder = this.device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    for (let position = start; position < end; position++) {
      pass.setBindGroup(1, this.groups[1], [position * this.slot])
      this.ops.forEach((op, i) => {
        if (op.last && position < choosing) return
        pass.setPipeline(this.pipelines[op.entry])
        pass.setBindGroup(0, this.groups[0], [i * this.slot])
        pass.dispatchWorkgroups(typeof op.groups === 'function' ? op.groups(position) : op.groups)
      })
    }
    pass.end()
    return encoder
  }

  /** Submits, then reads `[first word, words]` ranges of the state back once the work is done. */
  async #finish(encoder, ranges) {
    const size = 4 * ranges.reduce((sum, [, words]) => sum + words, 0)
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    let to = 0
    for (const [at, words] of ranges) {
      encoder.copyBufferToBuffer(this.state, 4 * at, staging, to, 4 * words)
      to += 4 * words
    }
    this.device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const out = new Uint32Array(staging.getMappedRange()).slice()
    staging.destroy()
    if (this.fault) throw this.fault
    return out
  }

  /** Greedy reply of up to `count` tokens. A stop token ends it and counts, as in the server's hash. */
  async generate(prompt, count, { onToken, signal, until } = {}) {
    this.#open(prompt.length + count)
    this.device.queue.writeBuffer(this.state, 4 * this.on.tokens, Uint32Array.from(prompt))
    const { stops } = this.model.vocabulary
    const choosing = prompt.length - 1
    const steps = choosing + count
    const reply = []
    let batch = 2
    while (this.length < steps) {
      signal?.throwIfAborted()
      const start = this.length
      const end = Math.min(start + batch, steps)
      const from = performance.now()
      const words = await this.#finish(this.#record(start, end, choosing), [
        [this.on.faults, 1], [this.on.tokens + start + 1, end - start],
      ])
      this.length = end
      for (let position = Math.max(start, choosing); position < end; position++) {
        if (words[0] === position + 1) throw new Error('the model produced a logit that is not finite')
        const token = words[1 + position - start]
        reply.push(token)
        onToken?.(token)
        if (stops.includes(token) || until?.(reply)) {
          if (position + 1 < end) await this.#rewind(position)
          return reply
        }
      }
      const spent = performance.now() - from
      batch = Math.min(32, Math.max(1, spent < 60 ? batch * 2 : spent > 250 ? batch >> 1 : batch))
    }
    return reply
  }

  /** Runs the step at `position` again after a batch ran past the end, so the logits are that step's. */
  async #rewind(position) {
    this.length = position + 1
    await this.#finish(this.#record(position, position + 1, 0), [[this.on.faults, 1]])
  }

  /** The same words as WasmEngine's snapshot. */
  snapshot() {
    const { on, length, capacity, kvDim, model } = this
    const rows = model.layers.flatMap((_, l) => [on.keys, on.values].map((base) => (
      [base + l * capacity * kvDim, length * kvDim])))
    const shares = [on.scores + 2 * (model.heads - 1) * capacity, 2 * length]
    return this.#finish(this.device.createCommandEncoder(), [...rows, [on.logits, model.rows], shares, [on.spare, 2]])
  }

  /** Runs `self_test` on input pairs of doubles, four words each, and returns two result words for each. */
  async compute(inputs) {
    const count = inputs.length / 4
    this.#bind(6 * count, [{ entry: 'self_test', groups: wide(count), fields: { count, dst: 4 * count } }], 1)
    this.device.queue.writeBuffer(this.state, 0, inputs)
    return this.#finish(this.#record(0, 1, 0), [[4 * count, 2 * count]])
  }

  /** Runs the kernel `entry` on a matrix of its own and the input `vector`, and returns `words` result words. */
  async rows(entry, matrix, vector, fields, words) {
    const weights = this.#buffer(matrix.length, GPUBufferUsage.STORAGE, 'the matrix')
    this.device.queue.writeBuffer(weights, 0, matrix)
    const dst = vector.length
    this.#bind(dst + words, [{ entry, groups: wide(fields.count), fields: { ...fields, dst } }], 1, weights)
    this.owned.push(weights)
    this.device.queue.writeBuffer(this.state, 0, vector)
    return this.#finish(this.#record(0, 1, 0), [[dst, words]])
  }
}
