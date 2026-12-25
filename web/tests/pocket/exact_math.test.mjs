/** exp, cos, sin and the RoPE frequencies against bits taken from the native build's own functions. */
import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { cosSin, exp, ropeFrequencies } from '../../pocket/exact_math.js'
import { assemble } from '../../pocket/wat.js'

const source = (name) => readFileSync(new URL(`../../pocket/${name}`, import.meta.url), 'utf8')
const native = JSON.parse(readFileSync(new URL('native_math.json', import.meta.url), 'utf8'))
const view = new DataView(new ArrayBuffer(8))
const number = (hex) => {
  view.setBigUint64(0, BigInt(`0x${hex}`))
  return view.getFloat64(0)
}
const bits = (value) => {
  view.setFloat64(0, value)
  return view.getBigUint64(0).toString(16).padStart(16, '0')
}

test('exp has the bits of native exp, in JavaScript and in WebAssembly', async () => {
  const { instance } = await WebAssembly.instantiate(assemble(source('kernels.wat')))
  for (const [x, expected] of native.exp) {
    assert.equal(bits(exp(number(x))), expected, `exp(${number(x)})`)
    assert.equal(bits(instance.exports.exp(number(x))), expected, `kernels.wat exp(${number(x)})`)
  }
})

test('cos and sin have the bits of native sincos', () => {
  for (const [x, cos, sin] of native.cos_sin) assert.deepEqual(cosSin(number(x)).map(bits), [cos, sin], `${number(x)}`)
  assert.throws(() => cosSin(2 ** 21), /outside/)
})

test('RoPE frequencies have the bits of native pow', () => {
  for (const [base, dims, i, expected] of native.rope) {
    assert.equal(bits(ropeFrequencies(base, dims)[i]), expected, `${base}^(-2*${i}/${dims})`)
  }
  assert.throws(() => ropeFrequencies(12345, 8), /not 10000, 100000/)
})

// A last-digit slip in a small coefficient changes too few results for the checks above to see.
test('the three exp kernels use the same constants', () => {
  const words = (text) => new Set([...text.matchAll(/vec2u\(0x([0-9a-f]{1,8})u, 0x([0-9a-f]{1,8})u\)/g)]
    .map(([, low, high]) => (high.padStart(8, '0') + low.padStart(8, '0'))))
  const doubles = (text) => new Set([...text.matchAll(/-?\d+\.\d+(?:e-?\d+)?/g)].map(([value]) => bits(Number(value))))
  const between = (text, from, to) => text.slice(text.indexOf(from), text.indexOf(to))
  const js = doubles(between(source('exact_math.js'), 'const INV_LN2', 'const PIO4'))
  const wat = doubles(between(source('kernels.wat'), '(func $exp', '(func $scale'))
  const wgsl = words(between(source('forward.wgsl'), 'fn f64_exp', 'fn load('))
  assert.equal(js.size, 8)
  assert.deepEqual([...js].filter((value) => !wat.has(value)), [], 'kernels.wat')
  assert.deepEqual([...js].filter((value) => !wgsl.has(value)), [], 'forward.wgsl')
})
