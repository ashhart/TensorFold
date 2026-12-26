/** Both engines against replies recorded from the native server, and against each other bit for bit. */
import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { admitModel, parseGguf } from '../../pocket/gguf.js'
import { arithmeticCases, countDifferent } from '../../pocket/self_test.js'
import { Tokenizer } from '../../pocket/tokenizer.js'
import { tokenSha256 } from '../../pocket/verify_bridge.js'
import { WasmEngine } from '../../pocket/wasm_engine.js'
import { WebGpuEngine } from '../../pocket/webgpu_engine.js'
import { sha256 } from '../../pocket/wgsl/rows_check.js'
import { fakeGpu } from './fake_gpu.mjs'
import { GOLDEN_MODELS, QUANT_MODELS, tinyModel } from './tiny_model.mjs'

const source = (name) => readFileSync(new URL(`../../pocket/${name}`, import.meta.url), 'utf8')
const recorded = (name) => JSON.parse(readFileSync(new URL(name, import.meta.url), 'utf8'))
const native = recorded('native_replies.json')
const replies = { ...native.models, ...recorded('native_quant.json').models }
const shader = ['forward.wgsl', 'wgsl/quant.wgsl'].map(source).join('\n')
const load = (recipe) => admitModel(parseGguf(tinyModel(recipe)))
const onWasm = (model) => WasmEngine.create(model, source('kernels.wat'))
const onGpu = (model, order, code = shader) => WebGpuEngine.create(model, code, fakeGpu({ order }))

for (const [name, recipe] of Object.entries({ ...GOLDEN_MODELS, ...QUANT_MODELS })) {
  test(`${name}: both engines give native's tokens and equal state`, async () => {
    const model = load(recipe)
    const tokenizer = new Tokenizer(model.vocabulary)
    const wasm = await onWasm(model)
    const gpus = [await onGpu(model, 'forward'), await onGpu(model, 'reverse')]
    for (const [i, reply] of replies[name].entries()) {
      const prompt = tokenizer.encode(reply.input)
      assert.equal(prompt.length, reply.prompt_tokens)
      const ids = await wasm.generate(prompt, reply.count)
      assert.deepEqual(ids, reply.token_ids)
      const state = wasm.snapshot()
      if (reply.state_sha256) {
        const shared = state.subarray(0, state.length - 2 * wasm.length - 2)
        assert.equal(await sha256(shared), reply.state_sha256, "native's K/V rows and logits")
      } else {
        assert.equal(await tokenSha256(ids), reply.token_sha256)
      }
      const gpu = gpus[i % 2]
      assert.deepEqual(await gpu.generate(prompt, reply.count), reply.token_ids)
      assert.equal(countDifferent(state, await gpu.snapshot()), 0, 'K/V rows and logits')
    }
  })
}

test('the norm adds its squares from left to right', async () => {
  const row = [1, ...Array(15).fill(2 ** -27)]
  const inverse = (values) => 1 / Math.sqrt(values.reduce((sum, x) => sum + x * x, 0) / 16 + Math.fround(1e-5))
  assert.notEqual(inverse(row), inverse(row.toReversed()))
  const bits = new Uint32Array(Float32Array.from(row).buffer)
  const alter = (tensors) => tensors.map((t) => {
    if (/attn_output|ffn_down/.test(t.name)) return { ...t, data: t.data.map(() => 0) }
    return t.name === 'token_embd.weight' ? { ...t, data: t.data.map((_, i) => bits[i % 16]) } : t
  })
  const model = load({ alter })
  for (const engine of [await onWasm(model), await onGpu(model)]) {
    await engine.generate([1], 1)
    assert.deepEqual((await engine.snapshot()).slice(-2), new Uint32Array(new Float64Array([inverse(row)]).buffer))
  }
})

test('shader invocations never touch a word that another one writes', async () => {
  for (const recipe of [GOLDEN_MODELS.bf16_part_rope, QUANT_MODELS.q4_1_q8_0_tied]) {
    const model = load(recipe)
    const expected = await (await onWasm(model)).generate([1, 300, 301], 3)
    assert.deepEqual(await (await onGpu(model, 'race')).generate([1, 300, 301], 3), expected)
  }
})

/** The first token of the recorded f32 reply that is new after `from` tokens: a stop inside a GPU batch. */
function lateToken(from = 11) {
  const [{ input, token_ids: whole }] = native.models.f32
  const at = whole.findIndex((id, i) => i >= from && !whole.slice(0, i).includes(id))
  return { input, whole, at }
}

test('a stop token ends the reply, counts, and leaves the same state', async (t) => {
  t.mock.method(performance, 'now', () => 0)
  const { input, whole, at } = lateToken()
  const model = load({ ...GOLDEN_MODELS.f32, stop: whole[at] })
  const prompt = new Tokenizer(model.vocabulary).encode(input)
  const wasm = await onWasm(model)
  const gpu = await onGpu(model)
  assert.deepEqual(await wasm.generate(prompt, 64), whole.slice(0, at + 1))
  assert.deepEqual(await gpu.generate(prompt, 64), whole.slice(0, at + 1))
  assert.equal(countDifferent(wasm.snapshot(), await gpu.snapshot()), 0)
})

test('a logit that is not finite fails the reply on both engines, unless it comes after a stop', async (t) => {
  t.mock.method(performance, 'now', () => 0)
  const { input, whole, at } = lateToken()
  const infinite = (tensors) => {
    tensors.find((t) => t.name === 'token_embd.weight').data.fill(0x7f800000, 16 * whole[at], 16 * whole[at] + 16)
    return tensors
  }
  for (const stop of [2, whole[at]]) {
    const model = load({ ...GOLDEN_MODELS.f32, stop, alter: infinite })
    const prompt = new Tokenizer(model.vocabulary).encode(input)
    for (const engine of [await onWasm(model), await onGpu(model)]) {
      if (stop === 2) await assert.rejects(engine.generate(prompt, 64), /not finite/)
      else assert.deepEqual(await engine.generate(prompt, 64), whole.slice(0, at + 1))
    }
  }
})

test('the arithmetic check passes, and catches a wrong rounding, order or constant', async () => {
  const model = load()
  const { kernels } = await onWasm(model)
  const cases = arithmeticCases(kernels)
  const wrong = async (code) => {
    const gpu = await onGpu(model, 'forward', code)
    return countDifferent(cases.expected, await gpu.compute(cases.inputs))
  }
  assert.equal(cases.expected.length, 16384)
  assert.equal(await wrong(), 0)
  for (const [from, to] of [
    ['let tie = (m.x & 0x3ffu) == 0x200u;', 'let tie = false;'],
    ['quotient.x |= u32((rest.x | rest.y) != 0u);', ''],
    ['i < 55u; i++) {\n    rest = shift_left(rest, 2u);', 'i < 54u; i++) {\n    rest = shift_left(rest, 2u);'],
    ['0x3fe62e42u', '0x3fe62e43u'],
  ]) {
    assert.ok(shader.includes(from), from)
    assert.ok(await wrong(shader.replace(from, to)) > 0, from)
  }
})

test('says why there is no GPU engine', async () => {
  const model = load()
  await assert.rejects(WebGpuEngine.create(model, shader, undefined), /no WebGPU adapter/)
  await assert.rejects(onGpu(model, 'forward', 'fn broken( {'), /does not compile/)
  const small = fakeGpu({ limits: { maxStorageBufferBindingSize: 4096 } })
  await assert.rejects(WebGpuEngine.create(model, shader, small), /more than this GPU binds/)
})
