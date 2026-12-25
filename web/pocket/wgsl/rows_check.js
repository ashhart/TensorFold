/** Q4 and FP8 rows on fixed inputs. A GPU has to give the words native gave for them before its replies count. */
import { countDifferent, randomWords } from '../self_test.js'
import { BLOCKS, FP8_SPAN, affineProducts, affineValues, fp8Products, fp8Values, repack, shaderWords } from './quant.js'

/** Where a block keeps its half-precision scales. */
const HALVES = { Q4_0: [0], Q4_1: [0, 2], Q8_0: [0], Q4_K: [0, 2], Q6_K: [208] }

/** Numbers of similar size, of any size, too small for a normal FP32, or rows whose halves cancel. */
const STYLES = ['near', 'any', 'small', 'cancel']

function halfBits(next, style) {
  const word = next()
  const exponent = { any: word % 31, cancel: word % 31, small: word % 2 }[style] ?? 13 + (word % 4)
  return ((word >>> 16) & 0x83ff) | (exponent << 10)
}

/** FP32 numbers of a style; the `cleared` low bits of each are 0. */
function numbers(next, count, style, cleared = 0) {
  const out = new Uint32Array(count)
  for (let i = 0; i < count; i++) {
    const word = next()
    const exponent = { any: word % 188, small: word % 3, tiny: 100 + (word % 9) }[style] ?? 122 + (word % 9)
    out[i] = (next() & 0x807fffff & (-1 << cleared)) | (exponent << 23)
    if (style === 'cancel' && (word & 0x7000) === 0) out[i] &= 0x80000000
  }
  return new Float32Array(out.buffer)
}

/** Lets a row's second half take back the first, so that only rounding is left and any other order shows. */
function oppose(x, half) {
  for (let c = 0; c < x.length - half; c++) x[half + c] = c < half ? -x[c] : 0
}

function blockCase(kind, style, seed) {
  const next = randomWords(seed)
  const { values, size } = BLOCKS[kind]
  const [rows, cols] = [values === 32 ? 7 : 3, values === 32 ? 128 : 512]
  const bytes = Uint8Array.from({ length: ((rows * cols) / values) * size }, () => next() >>> 24)
  const view = new DataView(bytes.buffer)
  for (let at = 0; at < bytes.length; at += size) {
    for (const field of HALVES[kind]) view.setUint16(at + field, halfBits(next, style), true)
  }
  const x = numbers(next, cols, style)
  if (style === 'cancel') {
    const half = ((cols / values) * size) / 2
    for (let at = 0; at < bytes.length; at += 2 * half) bytes.copyWithin(at + half, at, at + half)
    oppose(x, cols / 2)
  }
  return { name: `${kind} ${style}`, kind, rows, cols, bytes, x }
}

/** Sums that need 53 to 55 bits. A bias of -15 or -13, minus the code, cancels them down to their rounding. */
function edgeCase(seed) {
  const next = randomWords(seed)
  const [rows, cols] = [2, 768]
  const { size } = BLOCKS.Q4_1
  const bytes = new Uint8Array(((rows * cols) / 32) * size)
  const view = new DataView(bytes.buffer)
  for (let at = 0; at < bytes.length; at += size) {
    const first = at < bytes.length / 2
    bytes.fill(first ? 0xff : 0xdd, at, at + size)
    view.setUint16(at, 0x3c00, true)
    view.setUint16(at + 2, first ? 0xcb80 : 0xca80, true)
  }
  const x = Uint32Array.from({ length: cols }, (_, c) => {
    const digits = (next() >>> 9) | 1
    return c % 32 < 24 ? ((120 + (Math.floor(c / 32) % 3)) << 23) | digits | 0x7f0000 : (100 << 23) | digits
  })
  return { name: 'Q4_1 edge', kind: 'Q4_1', rows, cols, bytes, x: new Float32Array(x.buffer) }
}

/** The first row holds every code, NaN too. Rows and columns end inside a scale's block. */
function fp8Case(style, seed) {
  const next = randomWords(seed)
  const [rows, cols] = [130, 259]
  const codes = Uint8Array.from({ length: rows * cols }, (_, i) => {
    const code = i < 256 ? i : next() >>> 24
    return i >= 256 && (code & 0x7f) === 0x7f ? code ^ 1 : code
  })
  const [down, across] = [rows, cols].map((n) => Math.ceil(n / FP8_SPAN))
  const kind = { any: 'any', small: 'tiny' }[style] ?? 'near'
  const scales = numbers(next, down * across, kind, style === 'any' ? 0 : 4)
  const x = numbers(next, cols, style)
  if (style === 'cancel') {
    for (let r = 1; r < rows; r++) codes.copyWithin(r * cols + FP8_SPAN, r * cols, r * cols + FP8_SPAN)
    for (let r = 0; r < down; r++) scales[r * across + 1] = scales[r * across]
    oppose(x, FP8_SPAN)
  }
  return { name: `FP8 ${style}`, kind: 'FP8', rows, cols, codes, scales, x }
}

/** The inputs of every check, always the same. */
export function rowCases() {
  const kinds = Object.keys(BLOCKS)
  return [...STYLES.flatMap((style, s) => [
    ...kinds.map((kind, k) => blockCase(kind, style, 0x51ed2701 + 16 * s + k)), fp8Case(style, 0x2f6b1c85 + s),
  ]), edgeCase(0x6d2b79f5)]
}

/** The words of `values`, with the one pattern the shader has for a NaN. */
function wordsOf(values) {
  const words = new Uint32Array(values.buffer.slice(0))
  const nan = values instanceof Float64Array ? [0, 0x7ff80000] : [0x7fc00000]
  values.forEach((value, i) => { if (Number.isNaN(value)) words.set(nan, nan.length * i) })
  return words
}

/** The words of every value and then of every row's product with x, from JavaScript's doubles. */
export function expectedWords({ kind, rows, cols, bytes, codes, scales, x }) {
  const matrix = kind === 'FP8' ? { codes, scales } : repack(kind, bytes)
  const [values, products] = kind === 'FP8'
    ? [fp8Values(matrix, cols), fp8Products(matrix, cols, x)]
    : [affineValues(matrix), affineProducts(matrix, cols, x)]
  const [first, second] = [wordsOf(values), wordsOf(products)]
  const words = new Uint32Array(first.length + rows)
  words.set(first)
  words.set(second, first.length)
  return words
}

/** The same words from the GPU's kernels. */
async function gpuWords(gpu, { kind, rows, cols, bytes, codes, scales, x }) {
  const fp8 = kind === 'FP8'
  const matrix = fp8 ? { bits: 8, span: FP8_SPAN, codes, scales } : repack(kind, bytes)
  const weights = shaderWords(matrix)
  const { bits, span } = matrix
  const at = Math.ceil((rows * cols) / 32) * bits
  const fields = { cols, bits, span, scales: at, biases: at + matrix.scales.length }
  const count = rows * cols
  const [unpack, project, size] = fp8 ? ['fp8_values', 'fp8_project', 2] : ['affine_embed', 'affine_project', 1]
  const first = await gpu.rows(unpack, weights, new Uint32Array(1), { ...fields, count }, size * count)
  const vector = new Uint32Array(x.buffer)
  const second = await gpu.rows(project, weights, vector, { ...fields, count: rows }, rows)
  const words = new Uint32Array(first.length + rows)
  words.set(first)
  words.set(second, first.length)
  return words
}

export async function sha256(words) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', words))
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('')
}

/** How many words of all cases differ on `gpu`. A case whose expected words are not `recorded` counts as wrong. */
export async function checkRows(gpu, recorded) {
  const failed = []
  let [total, wrong] = [0, 0]
  for (const one of rowCases()) {
    const expected = expectedWords(one)
    const known = recorded.rows[one.name] === await sha256(expected)
    const different = known ? countDifferent(expected, await gpuWords(gpu, one)) : expected.length
    if (different > 0) failed.push(one.name)
    total += expected.length
    wrong += different
  }
  return { total, wrong, failed }
}
