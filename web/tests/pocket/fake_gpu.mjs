/** A WebGPU device for tests: runs compute shaders through wgsl_compiler.mjs and throws on API misuse. */
import { compileWgsl } from './wgsl_compiler.mjs'

const USAGE = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 }
const NEEDS = { 'read-only-storage': USAGE.STORAGE, storage: USAGE.STORAGE, uniform: USAGE.UNIFORM }
const PAGE = 65536

export const DEFAULT_LIMITS = {
  maxBufferSize: 268435456, maxStorageBufferBindingSize: 134217728, maxUniformBufferBindingSize: 65536,
  minUniformBufferOffsetAlignment: 256, maxComputeWorkgroupsPerDimension: 65535, maxStorageBuffersPerShaderStage: 8,
}

/** Defines the constant objects a browser puts on the global scope. */
export function installGpuGlobals() {
  globalThis.GPUBufferUsage = USAGE
  globalThis.GPUShaderStage = { COMPUTE: 4 }
  globalThis.GPUMapMode = { READ: 1, WRITE: 2 }
}

function check(ok, message) {
  if (!ok) throw new Error(`WebGPU misuse: ${message}`)
}

class FakeBuffer {
  constructor(device, { size, usage }) {
    check(Number.isInteger(size) && size > 0 && size <= device.limits.maxBufferSize, `buffer size ${size}`)
    check(!(usage & USAGE.MAP_READ) || (usage & ~USAGE.COPY_DST) === USAGE.MAP_READ, 'MAP_READ goes only with COPY_DST')
    Object.assign(this, { device, size, usage, mapped: false, destroyed: false })
    this.at = device.reserve(size)
  }

  bytes(offset, size) {
    return new Uint8Array(this.device.memory.buffer, this.at + offset, size)
  }

  async mapAsync(mode, offset = 0, size = this.size - offset) {
    check(this.usage & USAGE.MAP_READ && mode === 1, 'mapAsync needs MAP_READ')
    check(offset % 8 === 0 && size % 4 === 0 && offset + size <= this.size, 'mapAsync range')
    await null
    this.mapped = true
  }

  getMappedRange(offset = 0, size = this.size - offset) {
    check(this.mapped && !this.destroyed, 'the buffer is not mapped')
    return this.bytes(offset, size).slice().buffer
  }

  unmap() {
    this.mapped = false
  }

  destroy() {
    this.destroyed = true
    this.mapped = false
  }
}

/** Finds two invocations of one dispatch that touch the same word when either writes it. */
class RaceDetector {
  constructor(words) {
    this.writer = new Int32Array(words).fill(-1)
    this.reader = new Int32Array(words).fill(-1)
    this.used = []
    this.id = 0
  }

  touch(index, writes) {
    const { writer, reader, id } = this
    const other = (seen) => seen !== -1 && seen !== id
    if (other(writer[index]) || (writes && other(reader[index]))) {
      const others = Math.max(writer[index], reader[index])
      throw new Error(`data race on state[${index}] between invocations ${id} and ${others}`)
    }
    if (writer[index] === -1 && reader[index] === -1) this.used.push(index)
    if (writes) writer[index] = id
    else if (reader[index] === -1) reader[index] = id
    else if (reader[index] !== id) reader[index] = -2
  }

  next() {
    for (const index of this.used) this.writer[index] = this.reader[index] = -1
    this.used = []
  }
}

class FakePass {
  constructor(encoder) {
    this.encoder = encoder
    this.groups = []
  }

  setPipeline(pipeline) {
    check(pipeline?.entry, 'setPipeline needs a pipeline')
    this.pipeline = pipeline
  }

  setBindGroup(index, group, offsets = []) {
    const dynamic = group.layout.entries.filter((e) => e.buffer.hasDynamicOffset)
    check(offsets.length === dynamic.length, `bind group ${index} takes ${dynamic.length} dynamic offsets`)
    const alignment = this.encoder.device.limits.minUniformBufferOffsetAlignment
    const at = new Map(dynamic.map((e, i) => [e.binding, offsets[i]]))
    this.groups[index] = group.entries.map(({ binding, resource }) => {
      const offset = (resource.offset ?? 0) + (at.get(binding) ?? 0)
      const size = resource.size ?? resource.buffer.size - offset
      check(offset % alignment === 0, `offset ${offset} is not a multiple of ${alignment}`)
      check(offset + size <= resource.buffer.size, `binding ${binding} runs past its buffer`)
      return { binding, buffer: resource.buffer, offset, size }
    })
  }

  dispatchWorkgroups(count) {
    const { pipeline, encoder } = this
    check(pipeline, 'dispatch without a pipeline')
    const most = encoder.device.limits.maxComputeWorkgroupsPerDimension
    check(Number.isInteger(count) && count >= 0 && count <= most, `dispatch of ${count}`)
    const groups = pipeline.layouts.map((layout, i) => this.groups[i] ?? check(false, `bind group ${i} is not set`))
    encoder.commands.push({ kind: 'dispatch', pipeline, count, groups })
  }

  end() {
    this.ended = true
  }
}

class FakeEncoder {
  constructor(device) {
    this.device = device
    this.commands = []
    this.pass = null
  }

  beginComputePass() {
    this.pass = new FakePass(this)
    return this.pass
  }

  copyBufferToBuffer(source, from, target, to, size) {
    check(!this.pass || this.pass.ended, 'the compute pass is still open')
    check([from, to, size].every((n) => n % 4 === 0) && size > 0, 'copy offsets and size are multiples of 4')
    check(source.usage & USAGE.COPY_SRC && target.usage & USAGE.COPY_DST, 'copy usages')
    check(from + size <= source.size && to + size <= target.size, 'the copy runs past a buffer')
    this.commands.push({ kind: 'copy', source, from, target, to, size })
  }

  finish() {
    check(!this.pass || this.pass.ended, 'the compute pass is still open')
    return this.commands
  }
}

class FakeDevice {
  /** `order` is 'forward', 'reverse' or 'race', which also reports two invocations touching one word. */
  constructor(limits, order) {
    this.limits = limits
    this.order = order
    this.memory = new WebAssembly.Memory({ initial: 1, maximum: PAGE })
    this.used = 256
    this.dispatches = 0
    this.lost = new Promise(() => {})
    this.queue = {
      writeBuffer: (buffer, offset, data) => {
        check(buffer.usage & USAGE.COPY_DST && !buffer.destroyed, 'writeBuffer needs COPY_DST')
        check(offset % 4 === 0 && data.byteLength % 4 === 0, 'writeBuffer takes multiples of 4 bytes')
        check(offset + data.byteLength <= buffer.size, 'writeBuffer runs past the buffer')
        buffer.bytes(offset, data.byteLength).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
      },
      submit: (lists) => lists.flat().forEach((command) => this.#run(command)),
    }
  }

  addEventListener() {}

  destroy() {
    this.memory = null
  }

  reserve(size) {
    const at = this.used
    this.used += Math.ceil(size / 256) * 256
    const missing = this.used - this.memory.buffer.byteLength
    if (missing > 0) this.memory.grow(Math.ceil(missing / PAGE))
    return at
  }

  createBuffer(descriptor) {
    return new FakeBuffer(this, descriptor)
  }

  createShaderModule({ code }) {
    try {
      const compiled = compileWgsl(code, { trace: this.order === 'race' })
      return { compiled, getCompilationInfo: async () => ({ messages: [] }) }
    } catch (error) {
      return { getCompilationInfo: async () => ({ messages: [{ type: 'error', lineNum: 0, message: error.message }] }) }
    }
  }

  createBindGroupLayout({ entries }) {
    const storage = entries.filter((e) => e.buffer.type !== 'uniform').length
    check(storage <= this.limits.maxStorageBuffersPerShaderStage, `${storage} storage buffers in one stage`)
    return { entries }
  }

  createPipelineLayout({ bindGroupLayouts }) {
    return { layouts: bindGroupLayouts }
  }

  async createComputePipelineAsync({ layout, compute: { module, entryPoint } }) {
    const entry = module.compiled?.entries.get(entryPoint)
    check(entry, `no entry point ${entryPoint}`)
    for (const { name, space, group, binding } of module.compiled.bindings) {
      const type = layout.layouts[group]?.entries.find((e) => e.binding === binding)?.buffer.type
      const wants = space[0] === 'uniform' ? 'uniform' : space[1] === 'read_write' ? 'storage' : 'read-only-storage'
      check(type === wants, `${name} needs a ${wants} binding, the layout has ${type}`)
    }
    return { entry, entryPoint, layouts: layout.layouts, run: this.#link(module.compiled, entryPoint) }
  }

  createBindGroup({ layout, entries }) {
    check(entries.length === layout.entries.length, 'the bind group and its layout differ in length')
    for (const { binding, resource } of entries) {
      const { type } = layout.entries.find((e) => e.binding === binding).buffer
      check(resource.buffer.usage & NEEDS[type], `binding ${binding} needs a ${type} buffer`)
      const size = resource.size ?? resource.buffer.size
      const limit = this.limits[type === 'uniform' ? 'maxUniformBufferBindingSize' : 'maxStorageBufferBindingSize']
      check(size <= limit, `binding ${binding} is ${size} bytes, above ${limit}`)
    }
    return { layout, entries }
  }

  createCommandEncoder() {
    return new FakeEncoder(this)
  }

  #link({ module, bindings }, entryPoint) {
    const host = { memory: this.memory, touch: (index, writes) => this.race.touch(index, writes) }
    for (const { name } of bindings) {
      for (const part of ['base', 'size']) {
        host[`${name}_${part}`] = new WebAssembly.Global({ value: 'i32', mutable: true }, 0)
      }
    }
    const { exports } = new WebAssembly.Instance(module, { host })
    return (groups) => {
      for (const { name, space, group, binding, size } of bindings) {
        const bound = groups[group].find((g) => g.binding === binding)
        check(!bound.buffer.destroyed, `${name} is destroyed`)
        check(space[0] !== 'uniform' || bound.size >= size, `${name} is ${bound.size} bytes, the shader reads ${size}`)
        host[`${name}_base`].value = bound.buffer.at + bound.offset
        host[`${name}_size`].value = bound.size / 4
      }
      return exports[entryPoint]
    }
  }

  #run(command) {
    if (command.kind === 'copy') {
      const { source, from, target, to, size } = command
      target.bytes(to, size).set(source.bytes(from, size))
      return
    }
    const { pipeline, count, groups } = command
    const writable = groups.flat().filter(({ buffer }) => buffer.usage & USAGE.STORAGE).map(({ buffer }) => buffer)
    check(new Set(writable).size === writable.length, 'one storage buffer is bound twice')
    const run = pipeline.run(groups)
    const total = count * pipeline.entry.size
    this.dispatches++
    if (this.order === 'race') this.race = new RaceDetector(groups[0].find((g) => g.binding === 1).size / 4)
    for (let i = 0; i < total; i++) {
      const id = this.order === 'reverse' ? total - 1 - i : i
      if (this.race) this.race.id = id
      if (pipeline.entry.params) run(id, 0, 0)
      else run()
    }
  }
}

/** A stand-in for `navigator.gpu`; `device` is the last device it made. */
export function fakeGpu({ limits = {}, order = 'forward' } = {}) {
  installGpuGlobals()
  const adapterLimits = { ...DEFAULT_LIMITS, ...limits }
  const gpu = {
    device: null,
    requestAdapter: async () => ({
      limits: adapterLimits,
      requestDevice: async ({ requiredLimits = {} } = {}) => {
        for (const [name, value] of Object.entries(requiredLimits)) {
          check(name in adapterLimits && value <= adapterLimits[name], `the adapter cannot give ${name} ${value}`)
        }
        gpu.device = new FakeDevice({ ...DEFAULT_LIMITS, ...requiredLimits }, order)
        return gpu.device
      },
    }),
  }
  return gpu
}
