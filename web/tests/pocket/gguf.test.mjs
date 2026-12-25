/** The model reader and tokenizer: native's token ids, exact widening, and what the page must refuse. */
import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { admitModel, floatBits, parseGguf } from '../../pocket/gguf.js'
import { Tokenizer } from '../../pocket/tokenizer.js'
import { QUANT_MODELS, pairedCharacter, pairedToken, tinyModel } from './tiny_model.mjs'

const native = JSON.parse(readFileSync(new URL('native_replies.json', import.meta.url), 'utf8'))
const admit = (recipe) => admitModel(parseGguf(tinyModel(recipe)))
const U32 = 4
const STRING = 8

test('the tokenizer gives the ids native gives', () => {
  const tokenizer = new Tokenizer(admit().vocabulary)
  assert.ok(Object.keys(native.encodings).length > 15)
  for (const [text, ids] of Object.entries(native.encodings)) {
    assert.deepEqual(tokenizer.encode(text), ids, JSON.stringify(text))
  }
})

test('text for a hand-over re-encodes to the same ids, or there is none', () => {
  const tokenizer = new Tokenizer(admit().vocabulary)
  const ids = [...tokenizer.encode('the one'), pairedToken(4), pairedToken(9)]
  assert.equal(tokenizer.textFor(ids), `the one${pairedCharacter(4)}${pairedCharacter(9)}`)
  const [t, h] = [...'th'].map((letter) => tokenizer.ids.get(letter))
  assert.equal(tokenizer.textFor([1, t, h]), null, 'separate letters that the tokenizer would join')
  assert.equal(tokenizer.textFor([...ids, 2]), null, 'a control token')
  assert.equal(tokenizer.textFor([...ids, 3 + 0xe2]), null, 'half a character')
})

test('F16 and BF16 widen to the same value', () => {
  const words = Uint16Array.from({ length: 65536 }, (_, i) => i)
  const as = (kind) => floatBits({ kind, bytes: new Uint8Array(words.buffer) })
  const single = new Float32Array(1)
  const expected = (h) => {
    const [exponent, fraction] = [(h >> 10) & 31, h & 1023]
    const size = exponent ? (1 + fraction / 1024) * 2 ** (exponent - 15) : (fraction / 1024) * 2 ** -14
    single[0] = h & 0x8000 ? -size : size
    return new Uint32Array(single.buffer)[0]
  }
  const half = as('F16')
  for (let h = 0; h < 65536; h++) if (((h >> 10) & 31) !== 31) assert.equal(half[h], expected(h), `F16 ${h}`)
  assert.deepEqual([half[0x7c00], half[0xfc00]], [0x7f800000, 0xff800000])
  assert.ok(as('BF16').every((bits, h) => bits === h * 65536))
})

const without = (name) => (tensors) => tensors.filter((tensor) => tensor.name !== name)
const changed = (name, change) => (tensors) => tensors.map((t) => (t.name === name ? { ...t, ...change } : t))
const bias = { name: 'blk.0.attn_q.bias', shape: [16], kind: 'F32', data: new Uint32Array(16) }

for (const [what, recipe, reason] of [
  ['another architecture', { metadata: { 'general.architecture': [STRING, 'qwen3'] } }, /'qwen3' is not supported/],
  ['RoPE scaling', { metadata: { 'llama.rope.scaling.type': [STRING, 'yarn'] } }, /scaling 'yarn'/],
  ['a chat template of its own', { metadata: { 'tokenizer.chat_template': [STRING, '{{ x }}'] } }, /prepare_model\.py/],
  ['a BPE tokenizer', { metadata: { 'tokenizer.ggml.model': [STRING, 'gpt2'] } }, /tokenizer 'gpt2'/],
  ['uneven heads', { metadata: { 'llama.attention.head_count_kv': [U32, 3] } }, /do not divide/],
  ['no layer count', { metadata: { 'llama.block_count': null } }, /'llama\.block_count' is missing/],
  ['a missing tensor', { alter: without('blk.1.ffn_up.weight') }, /'blk\.1\.ffn_up\.weight' is missing/],
  ['an extra tensor', { alter: (tensors) => [...tensors, bias] }, /does not run: 'blk\.0\.attn_q\.bias'/],
  ['a wrong shape', { alter: changed('output_norm.weight', { shape: [8, 2] }) }, /is \[8,2\], not \[16\]/],
  ['another quantization', { alter: changed('blk.0.attn_q.weight', { kind: 'Q5_0' }) }, /GGML type 6; .* Q4_K, Q6_K/],
  ['rows that end inside a block', { alter: changed('blk.0.attn_q.weight', { kind: 'Q4_0' }) }, /16 values .* of 32$/],
  ['a quantized norm', { ...QUANT_MODELS.q4_0, alter: changed('output_norm.weight', { kind: 'Q4_0' }) },
    /'output_norm\.weight' is quantized/],
]) {
  test(`refuses ${what}`, () => assert.throws(() => admit(recipe), reason))
}

test('refuses a damaged file', () => {
  const file = tinyModel()
  assert.throws(() => parseGguf(file.slice(0, 1000)), /GGUF/)
  assert.throws(() => parseGguf(file.slice(0, -64)), /past the end/)
  assert.throws(() => parseGguf(new TextEncoder().encode('<!doctype html>')), /GGUF/)
  const old = file.slice()
  old[4] = 2
  assert.throws(() => parseGguf(old), /version 2/)
})
