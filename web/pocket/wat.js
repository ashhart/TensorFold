/** Assembles the folded WAT subset of kernels.wat into a WebAssembly binary, in the page, with no build step. */

const TYPES = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c }

const PLAIN = {
  return: 0x0f, drop: 0x1a, select: 0x1b,
  'i32.eqz': 0x45, 'i32.lt_u': 0x49, 'i32.gt_u': 0x4b, 'i32.le_u': 0x4d, 'i32.ge_s': 0x4e,
  'f32.lt': 0x5d, 'f32.gt': 0x5e, 'f64.ne': 0x62, 'f64.lt': 0x63, 'f64.gt': 0x64,
  'i32.add': 0x6a, 'i32.sub': 0x6b, 'i32.and': 0x71, 'i32.shl': 0x74, 'i32.shr_u': 0x76,
  'i64.add': 0x7c, 'i64.shl': 0x86, 'i64.shr_u': 0x88, 'f32.abs': 0x8b, 'f64.neg': 0x9a, 'f64.sqrt': 0x9f,
  'f64.add': 0xa0, 'f64.sub': 0xa1, 'f64.mul': 0xa2, 'f64.div': 0xa3, 'f64.copysign': 0xa6,
  'i32.wrap_i64': 0xa7, 'i32.trunc_f64_s': 0xaa, 'i64.extend_i32_s': 0xac, 'f32.demote_f64': 0xb6,
  'f64.convert_i32_s': 0xb7, 'f64.convert_i32_u': 0xb8, 'f64.promote_f32': 0xbb,
  'i64.reinterpret_f64': 0xbd, 'f64.reinterpret_i64': 0xbf,
}

const MEMORY = {
  'f32.load': [0x2a, 2], 'f64.load': [0x2b, 3], 'i32.load8_u': [0x2d, 0],
  'f32.store': [0x38, 2], 'f64.store': [0x39, 3],
}

/** Reads S-expressions: a list is an array and an atom is its text. */
function parse(source) {
  const root = []
  const open = [root]
  for (const [token] of source.matchAll(/;;[^\n]*|"[^"]*"|[()]|[^\s()";]+/g)) {
    if (token.startsWith(';;')) continue
    if (token === '(') {
      const list = []
      open.at(-1).push(list)
      open.push(list)
    } else if (token === ')') {
      open.pop()
      if (open.length === 0) throw new Error('WAT: unmatched )')
    } else {
      open.at(-1).push(token)
    }
  }
  if (open.length !== 1 || root.length !== 1 || root[0][0] !== 'module') throw new Error('WAT: expected one module')
  return root[0].slice(1)
}

function unsigned(value) {
  const out = []
  for (let n = value; ; n >>>= 7) {
    if (n < 128) return [...out, n]
    out.push((n & 127) | 128)
  }
}

function signed(value) {
  const out = []
  for (let n = value; ; n >>= 7n) {
    const low = Number(n & 127n)
    if (n >= -64n && n < 64n) return [...out, low]
    out.push(low | 128)
  }
}

function float64(text) {
  const value = Number(text.replace('inf', 'Infinity'))
  if (Number.isNaN(value)) throw new Error(`WAT: bad number ${text}`)
  return [...new Uint8Array(new Float64Array([value]).buffer)]
}

const sized = (bytes) => [...unsigned(bytes.length), ...bytes]
const vector = (items) => [...unsigned(items.length), ...items.flat()]
const section = (id, items) => [id, ...sized(vector(items))]
const named = (text) => sized([...text.slice(1, -1)].map((c) => c.charCodeAt(0)))

/** Splits a function's fields into its name, export, signature, locals and body. */
function readFunction(fields) {
  const fn = { name: fields[0], exported: null, params: [], results: [], locals: [], names: [], body: [] }
  for (const field of fields.slice(1)) {
    const [head, name, type] = field
    if (head === 'export') fn.exported = name
    else if (head === 'result') fn.results.push(TYPES[name])
    else if (head === 'param' || head === 'local') {
      fn[head === 'param' ? 'params' : 'locals'].push(TYPES[type])
      fn.names.push(name)
    } else fn.body.push(field)
  }
  return fn
}

function find(names, name, what) {
  const index = names.indexOf(name)
  if (index < 0) throw new Error(`WAT: unknown ${what} ${name}`)
  return index
}

/** Emits one folded instruction: operands first, then the opcode. */
function emit(node, fn, functions, labels) {
  const [op, ...rest] = node
  const all = (nodes, scope = labels) => nodes.flatMap((n) => emit(n, fn, functions, scope))
  if (op === 'block' || op === 'loop') {
    return [op === 'block' ? 0x02 : 0x03, 0x40, ...all(rest.slice(1), [rest[0], ...labels]), 0x0b]
  }
  if (op === 'if') {
    const result = rest[0][0] === 'result' ? TYPES[rest.shift()[1]] : 0x40
    const [condition, yes, no] = rest
    const inner = ['', ...labels]
    const other = no ? [0x05, ...all(no.slice(1), inner)] : []
    return [...emit(condition, fn, functions, labels), 0x04, result, ...all(yes.slice(1), inner), ...other, 0x0b]
  }
  if (op === 'br' || op === 'br_if') {
    return [...all(rest.slice(1)), op === 'br' ? 0x0c : 0x0d, ...unsigned(find(labels, rest[0], 'label'))]
  }
  if (op === 'call') return [...all(rest.slice(1)), 0x10, ...unsigned(find(functions, rest[0], 'function'))]
  const local = { 'local.get': 0x20, 'local.set': 0x21, 'local.tee': 0x22 }[op]
  if (local) return [...all(rest.slice(1)), local, ...unsigned(find(fn.names, rest[0], 'local'))]
  if (op === 'i32.const') return [0x41, ...signed(BigInt.asIntN(32, BigInt(rest[0])))]
  if (op === 'i64.const') return [0x42, ...signed(BigInt.asIntN(64, BigInt(rest[0])))]
  if (op === 'f64.const') return [0x44, ...float64(rest[0])]
  if (MEMORY[op]) {
    const offset = typeof rest[0] === 'string' ? Number(rest.shift().replace('offset=', '')) : 0
    return [...all(rest), ...MEMORY[op], ...unsigned(offset)]
  }
  if (PLAIN[op] === undefined) throw new Error(`WAT: unknown instruction ${op}`)
  return [...all(rest), PLAIN[op]]
}

/** The WebAssembly binary for one `(module ...)` with one exported memory. */
export function assemble(source) {
  const fields = parse(source)
  const [, memoryExport, pages] = fields.find(([head]) => head === 'memory')
  const functions = fields.filter(([head]) => head === 'func').map((field) => readFunction(field.slice(1)))
  const names = functions.map((fn) => fn.name)
  const code = functions.map((fn) => {
    const locals = vector(fn.locals.map((type) => [1, type]))
    return sized([...locals, ...fn.body.flatMap((node) => emit(node, fn, names, [])), 0x0b])
  })
  const exported = functions.flatMap((fn, i) => (fn.exported ? [[...named(fn.exported), 0, ...unsigned(i)]] : []))
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, functions.map((fn) => [0x60, ...vector(fn.params), ...vector(fn.results)])),
    ...section(3, functions.map((_, i) => unsigned(i))),
    ...section(5, [[0, ...unsigned(Number(pages))]]),
    ...section(7, [[...named(memoryExport[1]), 2, 0], ...exported]),
    ...section(10, code),
  ])
}
