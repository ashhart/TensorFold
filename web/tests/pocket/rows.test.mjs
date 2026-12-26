/** Q4 and FP8 rows: the digests are native's, the shader gives the same words, and a wrong shader is noticed. */
import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { admitModel, parseGguf } from '../../pocket/gguf.js'
import { WebGpuEngine } from '../../pocket/webgpu_engine.js'
import { BLOCKS, e4m3, packCodes, repack } from '../../pocket/wgsl/quant.js'
import { checkRows, expectedWords, rowCases, sha256 } from '../../pocket/wgsl/rows_check.js'
import { fakeGpu } from './fake_gpu.mjs'
import { randomBits, tinyModel } from './tiny_model.mjs'

const source = (name) => readFileSync(new URL(`../../pocket/${name}`, import.meta.url), 'utf8')
const shader = ['forward.wgsl', 'wgsl/quant.wgsl'].map(source).join('\n')
const native = JSON.parse(source('wgsl/native_rows.json'))
const model = admitModel(parseGguf(tinyModel()))
const check = async (code, order) => checkRows(await WebGpuEngine.create(model, code, fakeGpu({ order })), native)

test("JavaScript's doubles give native's words", async () => {
  const cases = rowCases()
  assert.deepEqual(cases.map((one) => one.name), Object.keys(native.rows))
  for (const one of cases) assert.equal(await sha256(expectedWords(one)), native.rows[one.name], one.name)
})

for (const order of ['forward', 'reverse', 'race']) {
  test(`the shader gives native's words, invocations in ${order} order`, async () => {
    assert.deepEqual(await check(shader, order), { total: 294566, wrong: 0, failed: [] })
  })
}

for (const [what, from, to] of [
  ['takes integers one bit too far', '- 2u - op.bits;', '- 1u - op.bits;'],
  ['never leaves the integers', 'high < 255u && high <= low + reach()', 'high < 255u'],
  ['adds the groups from right to left', 'for (var start = 0u; start < op.cols; start += op.span) {',
    'for (var back = op.cols; back > 0u; back -= op.span) {\n    let start = back - op.span;'],
  ['adds scale and bias parts one by one', 'f64_add(total, f64_add(scaled, shifted))',
    'f64_add(f64_add(total, scaled), shifted)'],
  ['loses the top of a code across two words', '(low | (weights[at + 1u] << (32u - shift)))', 'low'],
  ['rounds an FP8 weight to FP32', 'f64_mul(fp8_weight(row, c),',
    'f64_mul(f64_from_f32(f32_from_f64(fp8_weight(row, c))),'],
  ['reads e4m3 NaN as a number', 'if ((code & 0x7fu) == 0x7fu) { return 0x7fc00000u; }', ''],
]) {
  test(`notices a shader that ${what}`, async () => {
    assert.ok(shader.includes(from), from)
    assert.ok((await check(shader.replace(from, to))).wrong > 0)
  })
}

test('a recorded digest that does not fit fails its case', async () => {
  const gpu = await WebGpuEngine.create(model, shader, fakeGpu())
  const rows = { ...native.rows, 'FP8 near': native.rows['FP8 any'] }
  const { wrong, failed } = await checkRows(gpu, { rows })
  assert.deepEqual([wrong, failed], [67470, ['FP8 near']])
})

test('codes fill words from the low bit up, across word borders too', () => {
  const next = randomBits(9)
  for (const bits of [4, 6, 8]) {
    const codes = Uint8Array.from({ length: 256 }, () => next() >>> (32 - bits))
    const words = packCodes(codes, bits)
    const stream = [...words].reverse().reduce((all, word) => (all << 32n) | BigInt(word), 0n)
    codes.forEach((code, i) => assert.equal(Number((stream >> BigInt(i * bits)) & BigInt(2 ** bits - 1)), code))
  }
})

test('refuses a block whose scale is not finite', () => {
  for (const [kind, { size }] of Object.entries(BLOCKS)) {
    const bytes = new Uint8Array(size)
    new DataView(bytes.buffer).setUint16(kind === 'Q6_K' ? 208 : 0, 0x7c00, true)
    assert.throws(() => repack(kind, bytes), /not finite/, kind)
  }
})

test('e4m3 has 253 finite values from -448 to 448 and two NaN', () => {
  const values = Array.from({ length: 256 }, (_, code) => e4m3(code))
  assert.deepEqual([e4m3(0x01), e4m3(0x08), e4m3(0x38), e4m3(0x7e), e4m3(0xfe)], [2 ** -9, 2 ** -6, 1, 448, -448])
  assert.deepEqual([Object.is(e4m3(0x80), -0), values.filter(Number.isNaN).length], [true, 2])
  assert.equal(new Set(values.filter((value) => !Number.isNaN(value))).size, 253)
})
