/** Quantized matrices as quant.wgsl reads them, and their rows in JavaScript's doubles, as native rounds them. */

/** GGUF's plain blocks: values and bytes in a block, then bits in a code and values under one scale. */
export const BLOCKS = {
  Q4_0: { values: 32, size: 18, bits: 4, span: 32 },
  Q4_1: { values: 32, size: 20, bits: 4, span: 32 },
  Q8_0: { values: 32, size: 34, bits: 8, span: 32 },
  Q4_K: { values: 256, size: 144, bits: 4, span: 32 },
  Q6_K: { values: 256, size: 210, bits: 6, span: 16 },
}

/** Rows and columns under one FP8 scale. */
export const FP8_SPAN = 128

function half(view, at) {
  const bits = view.getUint16(at, true)
  const fraction = bits & 0x3ff
  const exponent = (bits >> 10) & 31
  if (exponent === 31) throw new Error('GGUF: a quantized block has a scale that is not finite')
  const size = exponent === 0 ? fraction * 2 ** -24 : (1024 + fraction) * 2 ** (exponent - 25)
  return bits & 0x8000 ? -size : size
}

/** One block's codes and its [scale, bias] pairs, by kind; `b` holds its bytes and `view` the same bytes. */
const READ = {
  Q4_0: (b, view, code) => {
    for (let i = 0; i < 32; i++) code(i, (b[2 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15)
    const d = half(view, 0)
    return [[d, -8 * d]]
  },
  Q4_1: (b, view, code) => {
    for (let i = 0; i < 32; i++) code(i, (b[4 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15)
    return [[half(view, 0), half(view, 2)]]
  },
  Q8_0: (b, view, code) => {
    for (let i = 0; i < 32; i++) code(i, b[2 + i] ^ 0x80)
    const d = half(view, 0)
    return [[d, -128 * d]]
  },
  Q4_K: (b, view, code) => {
    for (let i = 0; i < 256; i++) code(i, (b[16 + 32 * (i >> 6) + (i & 31)] >> (i & 32 ? 4 : 0)) & 15)
    const [d, m] = [half(view, 0), half(view, 2)]
    const q = b.subarray(4, 16)
    return Array.from({ length: 8 }, (_, g) => {
      const scale = g < 4 ? q[g] & 63 : (q[g + 4] & 15) | ((q[g - 4] >> 6) << 4)
      const bias = g < 4 ? q[g + 4] & 63 : (q[g + 4] >> 4) | ((q[g] >> 6) << 4)
      return [d * scale, -m * bias]
    })
  },
  Q6_K: (b, view, code) => {
    for (let i = 0; i < 256; i++) {
      const [part, j, quarter] = [i >> 7, i & 31, (i >> 5) & 3]
      const low = (b[64 * part + 32 * (quarter & 1) + j] >> (4 * (quarter >> 1))) & 15
      code(i, low | (((b[128 + 32 * part + j] >> (2 * quarter)) & 3) << 4))
    }
    const d = half(view, 208)
    return Array.from({ length: 16 }, (_, g) => {
      const scale = d * view.getInt8(192 + g)
      return [scale, -32 * scale]
    })
  },
}

/** Splits GGUF blocks into a code per value and a scale and bias per `span` values. Nothing is rounded. */
export function repack(kind, bytes) {
  const { values, size, bits, span } = BLOCKS[kind]
  const blocks = bytes.length / size
  const codes = new Uint8Array(blocks * values)
  const scales = new Float32Array(codes.length / span)
  const biases = new Float32Array(codes.length / span)
  for (let n = 0; n < blocks; n++) {
    const b = bytes.subarray(n * size, (n + 1) * size)
    const code = (i, value) => { codes[n * values + i] = value }
    READ[kind](b, new DataView(b.buffer, b.byteOffset, size), code).forEach(([scale, bias], g) => {
      scales[(n * values) / span + g] = scale
      biases[(n * values) / span + g] = bias
    })
  }
  return { bits, span, codes, scales, biases }
}

/** Codes as words, 32 codes in `bits` words: code i takes bits [i * bits, (i + 1) * bits), low bit first. */
export function packCodes(codes, bits) {
  const words = new Uint32Array(Math.ceil(codes.length / 32) * bits)
  for (let i = 0; i < codes.length; i++) {
    const bit = (i % 32) * bits
    const at = Math.floor(i / 32) * bits + (bit >> 5)
    words[at] |= codes[i] << (bit & 31)
    if ((bit & 31) + bits > 32) words[at + 1] |= codes[i] >>> (32 - (bit & 31))
  }
  return words
}

const bitsOf = (floats) => new Uint32Array(floats.buffer, floats.byteOffset, floats.length)

/** The words quant.wgsl reads for a matrix: its codes, then its scales, then its biases if it has any. */
export function shaderWords({ bits, codes, scales, biases = new Float32Array(0) }) {
  const packed = packCodes(codes, bits)
  const words = new Uint32Array(packed.length + scales.length + biases.length)
  words.set(packed)
  words.set(bitsOf(scales), packed.length)
  words.set(bitsOf(biases), packed.length + scales.length)
  return words
}

/** Every value of an affine matrix, f32(scale * code + bias). */
export function affineValues({ span, codes, scales, biases }) {
  return Float32Array.from(codes, (code, i) => scales[Math.floor(i / span)] * code + biases[Math.floor(i / span)])
}

/** f32(sum over groups of scale * sum(x * code) + bias * sum(x)) for each row, adding from left to right. */
export function affineProducts({ span, codes, scales, biases }, cols, x) {
  return Float32Array.from({ length: codes.length / cols }, (_, row) => {
    let total = 0
    for (let start = 0; start < cols; start += span) {
      let coded = 0
      let plain = 0
      for (let c = start; c < start + span; c++) {
        coded += x[c] * codes[row * cols + c]
        plain += x[c]
      }
      const group = (row * cols + start) / span
      total += scales[group] * coded + biases[group] * plain
    }
    return total
  })
}

/** An e4m3 code's value; 0x7f and 0xff are NaN. */
export function e4m3(code) {
  if ((code & 0x7f) === 0x7f) return NaN
  const field = (code >> 3) & 15
  const size = field === 0 ? (code & 7) * 2 ** -9 : (8 + (code & 7)) * 2 ** (field - 10)
  return code & 0x80 ? -size : size
}

/** Every weight of an FP8 matrix, code * scale, which a double holds exactly. `scales` has a row per 128 rows. */
export function fp8Values({ codes, scales }, cols) {
  const across = Math.ceil(cols / FP8_SPAN)
  const block = (i) => Math.floor(Math.floor(i / cols) / FP8_SPAN) * across + Math.floor((i % cols) / FP8_SPAN)
  return Float64Array.from(codes, (code, i) => e4m3(code) * scales[block(i)])
}

/** f32(sum(x * weight)) for each FP8 row, adding from left to right. */
export function fp8Products(matrix, cols, x) {
  const values = fp8Values(matrix, cols)
  return Float32Array.from({ length: values.length / cols }, (_, row) => (
    x.reduce((sum, v, c) => sum + v * values[row * cols + c], 0)))
}
