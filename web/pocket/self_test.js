/** Operand pairs with their exact results, to check a GPU's integer arithmetic before its replies count. */

const EDGES = [
  0, -0, Infinity, -Infinity, NaN, 5e-324, 2.225073858507201e-308, 2.2250738585072014e-308, 1.7976931348623157e308,
  1, -1, 0.9999999999999999, 1.0000000000000002, 2 ** -150, 2 ** -149, 3.4028234663852886e38, 3.4028235677973366e38,
  1.0000000596046448, 709.782712893384, -745.1332191019411, 0.34657359027997264,
]

export function randomWords(seed) {
  let state = seed
  return () => {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    return state >>> 0
  }
}

/** `count` cases for forward.wgsl's `self_test`: eight operations in turn, `expected` from the f64 `kernels`. */
export function arithmeticCases(kernels, count = 8192) {
  const inputs = new Uint32Array(4 * count)
  const expected = new Uint32Array(2 * count)
  const doubles = new Float64Array(inputs.buffer)
  const results = new Float64Array(expected.buffer)
  const singles = new Float32Array(inputs.buffer)
  const next = randomWords(0x7f4a7c15)
  const near = (exponent, spread) => (exponent - spread + (next() % (2 * spread + 1))) * 2 ** 20
  for (let i = 0; i < count; i++) {
    const words = inputs.subarray(4 * i, 4 * i + 4)
    words.set([next(), next(), next(), next()])
    const style = (i >>> 3) % 4
    if (style === 0) doubles.set([EDGES[next() % EDGES.length], EDGES[next() % EDGES.length]], 2 * i)
    if (style === 1) for (const k of [1, 3]) words[k] = (words[k] & 0x800fffff) | near(1023, 28)
    if (style === 2) words.set([words[0] ^ (next() & 7), words[1] ^ 0x80000000], 2)
    if ((i & 7) === 5 && style > 0) doubles[2 * i] = ((next() / 2 ** 31) - 1) * [745, 30, 0.4][style - 1]
    if ((i & 7) === 7 && style > 0) words[1] = (words[1] & 0x800fffff) | near(1023, 155)
    const a = doubles[2 * i]
    const b = doubles[2 * i + 1]
    if ((i & 7) === 7) {
      expected[2 * i] = Number.isNaN(a) ? 0x7fc00000 : new Uint32Array(new Float32Array([a]).buffer)[0]
      continue
    }
    const value = [
      () => a + b, () => a - b, () => a * b, () => a / b, () => kernels.sqrt(a), () => kernels.exp(a),
      () => singles[4 * i] * singles[4 * i + 2],
    ][i & 7]()
    if (Number.isNaN(value)) expected.set([0, 0x7ff80000], 2 * i)
    else results[i] = value
  }
  return { count, inputs, expected }
}

/** How many of the 32-bit words differ; arrays of different length count as fully different. */
export function countDifferent(a, b) {
  if (a.length !== b.length) return Math.max(a.length, b.length)
  let different = 0
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) different++
  return different
}
