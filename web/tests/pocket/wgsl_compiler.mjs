/** Type-checks the parsed WGSL subset and compiles it to WebAssembly, whose i32 matches WGSL's u32 and i32. */
import { parseWgsl } from './wgsl_parser.mjs'

const I32 = 0x7f
const WIDTH = { u32: 1, i32: 1, bool: 1, 'vec2<u32>': 2, 'vec3<u32>': 3 }
const VECTORS = { vec2u: 'vec2<u32>', vec3u: 'vec3<u32>' }

const leb = (n) => (n < 128 ? [n] : [(n & 127) | 128, ...leb(n >>> 7)])
const sleb = (n) => (n >= -64 && n < 64 ? [n & 127] : [(n & 127) | 128, ...sleb(n >> 7)])
const constant = (n) => [0x41, ...sleb(n | 0)]
const get = (i) => [0x20, ...leb(i)]
const set = (i) => [0x21, ...leb(i)]
const list = (items) => [...leb(items.length), ...items.flat()]
const section = (id, items) => {
  const body = list(items)
  return [id, ...leb(body.length), ...body]
}
const text = (s) => list([...s].map((c) => [c.charCodeAt(0)]))

const ARITHMETIC = {
  '+': [0x6a], '-': [0x6b], '*': [0x6c], '&': [0x71], '|': [0x72], '^': [0x73], '<<': [0x74],
}
const SIGNED = {
  u32: { '/': 0x6e, '%': 0x70, '>>': 0x76, '<': 0x49, '>': 0x4b, '<=': 0x4d, '>=': 0x4f },
  i32: { '/': 0x6d, '%': 0x6f, '>>': 0x75, '<': 0x48, '>': 0x4a, '<=': 0x4c, '>=': 0x4e },
}

class Compiler {
  constructor(module, trace) {
    this.module = module
    this.trace = trace
    this.structs = new Map(module.structs.map((s) => [s.name, s]))
    this.functions = new Map(module.functions.map((f, i) => [f.name, { ...f, index: i + 1 }]))
    this.bindings = new Map(module.bindings.map((b, i) => [b.name, { ...b, base: 2 * i, size: 2 * i + 1 }]))
    this.constants = new Map()
    for (const c of module.constants) this.constants.set(c.name, this.value(c.value, null))
  }

  fail(line, message) {
    throw new Error(`WGSL line ${line}: ${message}`)
  }

  width(type) {
    if (type === 'number') return 1
    if (WIDTH[type]) return WIDTH[type]
    const struct = this.structs.get(type)
    if (!struct) throw new Error(`WGSL: unknown type ${type}`)
    return struct.fields.reduce((sum, f) => sum + this.width(f.type.name), 0)
  }

  /** The first component and type of a struct field or vector member. */
  member(type, field, line) {
    const vector = /^vec([23])<(\w+)>$/.exec(type)
    if (vector) {
      const at = 'xyz'.slice(0, Number(vector[1])).indexOf(field)
      if (at < 0 || field.length !== 1) this.fail(line, `no member '${field}' on ${type}`)
      return { at, type: vector[2] }
    }
    let at = 0
    for (const f of this.structs.get(type)?.fields ?? []) {
      if (f.name === field) return { at, type: f.type.name }
      at += this.width(f.type.name)
    }
    return this.fail(line, `no member '${field}' on ${type}`)
  }

  /** Gives an untyped integer literal the type its context needs; every other pair of types must already match. */
  unify(a, b, line) {
    if (a.type === b.type) return a.type
    if (a.type === 'number' && (b.type === 'u32' || b.type === 'i32')) return b.type
    if (b.type === 'number' && (a.type === 'u32' || a.type === 'i32')) return a.type
    return this.fail(line, `${a.type} and ${b.type} do not match`)
  }

  need(value, type, line) {
    if (value.type !== type && !(value.type === 'number' && (type === 'u32' || type === 'i32'))) {
      this.fail(line, `expected ${type}, found ${value.type}`)
    }
    if (type === 'u32' && value.type === 'number' && value.negative) this.fail(line, 'a negative literal is not a u32')
    return value.code
  }

  local(scope, type) {
    const at = scope.count
    scope.count += this.width(type)
    return at
  }

  /** Address code for one storage or uniform word, trapping when it is outside the binding. */
  address(binding, index, scope, writes) {
    const at = this.local(scope, 'u32')
    const seen = this.trace && binding.name === 'state'
      ? [...get(at), ...constant(writes ? 1 : 0), 0x10, 0] : []
    return [
      ...index, ...set(at), ...get(at), 0x23, ...leb(binding.size), 0x4f, 0x04, 0x40, 0x00, 0x0b, ...seen,
      ...get(at), ...constant(2), 0x74, 0x23, ...leb(binding.base), 0x6a,
    ]
  }

  value(node, scope) {
    const { line } = node
    switch (node.kind) {
      case 'number': {
        const suffix = /^0x/.test(node.text) ? /u$/.exec(node.text)?.[0] : /[iu]$/.exec(node.text)?.[0]
        const n = Number(suffix ? node.text.slice(0, -1) : node.text)
        if (n > 0xffffffff || (!suffix && n > 0x7fffffff)) this.fail(line, 'the literal does not fit')
        return { type: suffix === 'u' ? 'u32' : suffix === 'i' ? 'i32' : 'number', code: constant(n), known: n }
      }
      case 'bool': return { type: 'bool', code: constant(node.value ? 1 : 0) }
      case 'name': return this.named(node, scope)
      case 'member': return this.read(node, scope)
      case 'index': return this.element(node, scope)
      case 'unary': return this.unary(node, scope)
      case 'binary': return this.binary(node, scope)
      case 'compare': return this.compare(node, scope)
      case 'logic': {
        const left = this.need(this.value(node.left, scope), 'bool', line)
        const right = this.need(this.value(node.right, scope), 'bool', line)
        const [yes, no] = node.op === '&&' ? [right, constant(0)] : [constant(1), right]
        return { type: 'bool', code: [...left, 0x04, I32, ...yes, 0x05, ...no, 0x0b] }
      }
      case 'call': return this.call(node, scope)
      default: return this.fail(line, `unsupported expression ${node.kind}`)
    }
  }

  named(node, scope) {
    for (let s = scope?.names; s; s = s.outer) {
      const found = s.map.get(node.name)
      if (found) {
        const code = Array.from({ length: this.width(found.type) }, (_, i) => get(found.at + i)).flat()
        return { type: found.type, code, at: found.at }
      }
    }
    const known = this.constants.get(node.name)
    return known ?? this.fail(node.line, `unknown name '${node.name}'`)
  }

  read(node, scope) {
    const binding = node.value.kind === 'name' && this.bindings.get(node.value.name)
    if (binding) {
      const { at, type } = this.member(binding.type.name, node.field, node.line)
      return { type, code: [0x23, ...leb(binding.base), 0x28, 2, ...leb(4 * at)] }
    }
    const whole = this.value(node.value, scope)
    const { at, type } = this.member(whole.type, node.field, node.line)
    const width = this.width(type)
    if (whole.at !== undefined) {
      return { type, at: whole.at + at, code: Array.from({ length: width }, (_, i) => get(whole.at + at + i)).flat() }
    }
    if (whole.parts) return { type, code: whole.parts[at] }
    return this.fail(node.line, 'take the member of a named value')
  }

  element(node, scope, writes = false) {
    const binding = node.value.kind === 'name' && this.bindings.get(node.value.name)
    if (!binding || binding.type.name !== 'array<u32>') this.fail(node.line, 'only storage arrays are indexed')
    const index = this.need(this.value(node.index, scope), 'u32', node.line)
    const address = this.address(binding, index, scope, writes)
    return { type: 'u32', address, binding, code: [...address, 0x28, 2, 0] }
  }

  unary(node, scope) {
    const v = this.value(node.value, scope)
    if (node.op === '!') return { type: 'bool', code: [...this.need(v, 'bool', node.line), 0x45] }
    if (node.op === '~' && v.type === 'u32') return { type: 'u32', code: [...v.code, ...constant(-1), 0x73] }
    if (node.op === '-' && (v.type === 'i32' || v.type === 'number')) {
      return { type: v.type, code: [...constant(0), ...v.code, 0x6b], negative: true }
    }
    return this.fail(node.line, `'${node.op}' does not take ${v.type}`)
  }

  binary(node, scope) {
    const { op, line } = node
    const left = this.value(node.left, scope)
    const right = this.value(node.right, scope)
    if (op === '<<' || op === '>>') {
      if (right.known >= 32) this.fail(line, 'a constant shift of 32 or more')
      const type = left.type === 'number' ? 'i32' : left.type
      const shift = ARITHMETIC[op] ?? [SIGNED[type]['>>']]
      return { type, code: [...left.code, ...this.need(right, 'u32', line), ...shift] }
    }
    const type = this.unify(left, right, line)
    if (type !== 'u32' && type !== 'i32') this.fail(line, `'${op}' does not take ${type}`)
    return { type, code: [...left.code, ...right.code, ...(ARITHMETIC[op] ?? [SIGNED[type][op]])] }
  }

  compare(node, scope) {
    const left = this.value(node.left, scope)
    const right = this.value(node.right, scope)
    const type = this.unify(left, right, node.line)
    if (type !== 'u32' && type !== 'i32') this.fail(node.line, `'${node.op}' does not take ${type}`)
    const code = node.op === '==' ? 0x46 : node.op === '!=' ? 0x47 : SIGNED[type][node.op]
    return { type: 'bool', code: [...left.code, ...right.code, code] }
  }

  call(node, scope) {
    const { name, line } = node
    const args = node.args.map((arg) => this.value(arg, scope))
    const single = () => (args.length === 1 ? args[0] : this.fail(line, `${name} takes one argument`))
    if (name === 'u32' || name === 'i32') {
      const v = single()
      if (!['u32', 'i32', 'bool', 'number'].includes(v.type)) this.fail(line, `${name} does not take ${v.type}`)
      return { type: name, code: v.code }
    }
    if (VECTORS[name]) {
      const parts = args.map((arg) => this.need(arg, 'u32', line))
      if (parts.length !== WIDTH[VECTORS[name]]) this.fail(line, `${name} has ${parts.length} components`)
      return { type: VECTORS[name], code: parts.flat(), parts }
    }
    if (this.structs.has(name)) {
      const { fields } = this.structs.get(name)
      if (fields.length !== args.length) this.fail(line, `${name} has ${fields.length} fields`)
      return { type: name, code: args.flatMap((arg, i) => this.need(arg, fields[i].type.name, line)) }
    }
    if (name === 'countLeadingZeros') return { type: 'u32', code: [...this.need(single(), 'u32', line), 0x67] }
    if (name === 'select' || name === 'max' || name === 'abs') return this.builtin(name, args, scope, line)
    const fn = this.functions.get(name)
    if (!fn || fn.attributes.compute) this.fail(line, `unknown function '${name}'`)
    if (fn.params.length !== args.length) this.fail(line, `${name} takes ${fn.params.length} arguments`)
    if (fn.index >= scope.index) this.fail(line, `${name} must be declared before its caller, so nothing recurses`)
    const code = args.flatMap((arg, i) => this.need(arg, fn.params[i].type.name, line))
    return { type: fn.result?.name ?? 'none', code: [...code, 0x10, ...leb(fn.index)] }
  }

  builtin(name, args, scope, line) {
    const type = this.unify(args[0], args[name === 'abs' ? 0 : 1], line)
    const kind = type === 'number' ? 'i32' : type
    const width = this.width(kind)
    const slots = args.map((arg) => this.local(scope, arg.type === 'number' ? kind : arg.type))
    const fill = args.flatMap((arg, i) => {
      const parts = this.width(arg.type)
      return [...arg.code, ...Array.from({ length: parts }, (_, k) => set(slots[i] + parts - 1 - k)).flat()]
    })
    if (name === 'select') {
      if (args[2]?.type !== 'bool') this.fail(line, 'select needs a bool')
      const pick = (k) => [...get(slots[1] + k), ...get(slots[0] + k), ...get(slots[2]), 0x1b]
      return { type: kind, code: [...fill, ...Array.from({ length: width }, (_, k) => pick(k)).flat()] }
    }
    if (name === 'max') {
      return { type: kind, code: [...fill, ...get(slots[0]), ...get(slots[1]), ...get(slots[0]), ...get(slots[1]),
        SIGNED[kind]['>'], 0x1b] }
    }
    if (kind !== 'i32') this.fail(line, 'abs is used on i32 here')
    const at = slots[0]
    const negated = [...constant(0), ...get(at), 0x6b]
    return { type: kind, code: [...fill, ...negated, ...get(at), ...get(at), ...constant(0), 0x48, 0x1b] }
  }

  declare(scope, name, type, writable, line) {
    if (scope.names.map.has(name)) this.fail(line, `'${name}' is declared twice in one scope`)
    const at = this.local(scope, type)
    scope.names.map.set(name, { type, at, writable })
    return at
  }

  block(body, scope, result) {
    const outer = scope.names
    scope.names = { map: new Map(), outer }
    const code = body.flatMap((node) => this.statement(node, scope, result))
    scope.names = outer
    return code
  }

  store(at, width) {
    return Array.from({ length: width }, (_, i) => set(at + width - 1 - i)).flat()
  }

  statement(node, scope, result) {
    const { line } = node
    switch (node.kind) {
      case 'let': case 'var': {
        const value = this.value(node.value, scope)
        const type = node.type?.name ?? (value.type === 'number' ? 'i32' : value.type)
        const code = this.need(value, type, line)
        const place = this.declare(scope, node.name, type, node.kind === 'var', line)
        return [...code, ...this.store(place, this.width(type))]
      }
      case 'assign': return this.assign(node, scope)
      case 'run': {
        const value = this.value(node.call, scope)
        if (value.type !== 'none') this.fail(line, 'the result of a call is dropped')
        return value.code
      }
      case 'return': {
        if (!node.value) return result ? this.fail(line, 'the return has no value') : [0x0f]
        return [...this.need(this.value(node.value, scope), result, line), 0x0f]
      }
      case 'if': {
        const test = this.need(this.value(node.test, scope), 'bool', line)
        const no = node.no ? [0x05, ...this.block(node.no, scope, result)] : []
        return [...test, 0x04, 0x40, ...this.block(node.yes, scope, result), ...no, 0x0b]
      }
      case 'for': {
        const outer = scope.names
        scope.names = { map: new Map(), outer }
        const start = this.statement(node.start, scope, result)
        const test = this.need(this.value(node.test, scope), 'bool', line)
        const body = this.block(node.body, scope, result)
        const next = this.statement(node.next, scope, result)
        scope.names = outer
        return [...start, 0x02, 0x40, 0x03, 0x40, ...test, 0x45, 0x0d, 1, ...body, ...next, 0x0c, 0, 0x0b, 0x0b]
      }
      case 'switch': {
        const at = this.local(scope, 'u32')
        const chosen = this.need(this.value(node.value, scope), 'u32', line)
        const branch = ([first, ...rest]) => {
          const body = this.block(first.body, scope, result)
          if (first.match === null) return body
          const match = this.need(this.value(first.match, scope), 'u32', line)
          return [...get(at), ...match, 0x46, 0x04, 0x40, ...body, 0x05, ...branch(rest), 0x0b]
        }
        const ordered = [...node.cases].sort((a, b) => (a.match === null) - (b.match === null))
        return [...chosen, ...set(at), ...branch(ordered)]
      }
      default: return this.fail(line, `unsupported statement ${node.kind}`)
    }
  }

  assign(node, scope) {
    const { target, line } = node
    const op = node.op === '=' ? null : node.op.slice(0, -1)
    const value = (type) => {
      if (!op) return this.need(this.value(node.value, scope), type, line)
      const { code, type: found } = this.binary({ op, line, left: target, right: node.value }, scope)
      return this.need({ code, type: found }, type, line)
    }
    if (target.kind === 'index') {
      const element = this.element(target, scope, true)
      if (element.binding.space[1] !== 'read_write') this.fail(line, `'${element.binding.name}' is read-only`)
      return [...element.address, ...value('u32'), 0x36, 2, 0]
    }
    const root = target.kind === 'member' ? target.value : target
    let found
    for (let s = scope.names; s && !found; s = s.outer) found = s.map.get(root.name)
    if (!found?.writable) this.fail(line, `'${root.name}' is not a var`)
    const { type, at } = target.kind === 'member' ? this.read(target, scope) : found
    return [...value(type), ...this.store(at, this.width(type))]
  }

  /** True when every path through `body` returns. */
  returns(body) {
    const last = body.at(-1)
    if (last?.kind === 'return') return true
    if (last?.kind === 'switch') return last.cases.every((c) => this.returns(c.body))
    return last?.kind === 'if' && last.no !== null && this.returns(last.yes) && this.returns(last.no)
  }

  function(fn) {
    const scope = { count: 0, index: this.functions.get(fn.name).index, names: { map: new Map(), outer: null } }
    for (const p of fn.params) this.declare(scope, p.name, p.type.name, false, fn.line)
    const params = scope.count
    const code = fn.body.flatMap((node) => this.statement(node, scope, fn.result?.name))
    if (fn.result && !this.returns(fn.body)) this.fail(fn.line, `${fn.name} can end without returning a value`)
    const body = [...leb(1), ...leb(scope.count - params), I32, ...code, ...(fn.result ? [0x00] : []), 0x0b]
    return { params, results: fn.result ? this.width(fn.result.name) : 0, body: [...leb(body.length), ...body] }
  }

  binary_module() {
    const compiled = this.module.functions.map((fn) => this.function(fn))
    const types = [[0x60, 2, I32, I32, 0], ...compiled.map((f) => [
      0x60, ...list(Array(f.params).fill([I32])), ...list(Array(f.results).fill([I32])),
    ])]
    const imports = [
      [...text('host'), ...text('touch'), 0, 0], [...text('host'), ...text('memory'), 2, 0, 1],
      ...this.module.bindings.flatMap((b) => (
        ['base', 'size'].map((k) => [...text('host'), ...text(`${b.name}_${k}`), 3, I32, 1]))),
    ]
    const entries = this.module.functions.flatMap((fn, i) => (
      fn.attributes.compute ? [[...text(fn.name), 0, ...leb(i + 1)]] : []))
    return new Uint8Array([
      0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...section(1, types), ...section(2, imports),
      ...section(3, compiled.map((_, i) => leb(i + 1))), ...section(7, entries),
      ...section(10, compiled.map((f) => f.body)),
    ])
  }
}

/** Compiles WGSL text; `trace` reports each access to `state` as touch(index, writes). */
export function compileWgsl(source, { trace = false } = {}) {
  const module = parseWgsl(source)
  const compiler = new Compiler(module, trace)
  const entries = new Map(module.functions.filter((f) => f.attributes.compute).map((f) => [f.name, {
    size: Number(f.attributes.workgroup_size[0]), params: f.params.length,
  }]))
  const bindings = module.bindings.map((b) => ({
    name: b.name, space: b.space, group: Number(b.attributes.group[0]), binding: Number(b.attributes.binding[0]),
    size: b.space[0] === 'uniform' ? 4 * compiler.width(b.type.name) : 0,
  }))
  return { module: new WebAssembly.Module(compiler.binary_module()), entries, bindings }
}
