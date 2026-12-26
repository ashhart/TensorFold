/** Small random llama GGUFs. Their best logits come in pairs one ULP apart, so rounding errors move tokens. */

const U32 = 4
const I32 = 5
const F32 = 6
const STRING = 8
const ARRAY = 9
const KINDS = { F32: 0, F16: 1, Q4_0: 2, Q4_1: 3, Q5_0: 6, Q8_0: 8, Q4_K: 12, Q6_K: 14, BF16: 30 }

/** Quantized blocks: values, bytes, and the offset and usual exponent of each half-precision scale. */
const BLOCKS = {
  Q4_0: [32, 18, [[0, 10]]], Q4_1: [32, 20, [[0, 10], [2, 13]]], Q8_0: [32, 34, [[0, 7]]],
  Q4_K: [256, 144, [[0, 5], [2, 8]]], Q6_K: [256, 210, [[208, 2]]],
}

/** Pieces with scores, so that the tokenizer has merges to rank. */
const PIECES = [
  '\u2581', 't', 'h', 'e', 'a', 'b', 'c', 'n', 'o', 's', 'th', 'he', 'the', '\u2581t', '\u2581th', '\u2581the',
  'an', 'on', 'ab', 'bc', 'abc', '\u2581a', '\u2581an', 'en', 'ten', 'one', '\u2581o', 'sh', 'she', '\u2581\u2581',
  '\u00e9', '\u2581s',
]
const PAIRS = 128
const FIRST_PAIR = 3 + 256 + PIECES.length

/** The one-character piece of a paired row. */
export const pairedCharacter = (i) => String.fromCodePoint(0x100 + i)
export const pairedToken = (i) => FIRST_PAIR + i

export function randomBits(seed) {
  let state = seed
  return () => {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    return state >>> 0
  }
}

class Writer {
  constructor() {
    this.parts = []
    this.length = 0
  }

  bytes(part) {
    this.parts.push(part)
    this.length += part.length
    return this
  }

  number(method, size, value) {
    const view = new DataView(new ArrayBuffer(size))
    view[method](0, value, true)
    return this.bytes(new Uint8Array(view.buffer))
  }

  u32(value) { return this.number('setUint32', 4, value) }
  u64(value) { return this.number('setBigUint64', 8, BigInt(value)) }
  f32(value) { return this.number('setFloat32', 4, value) }

  string(text) {
    const data = new TextEncoder().encode(text)
    return this.u64(data.length).bytes(data)
  }

  pad() { return this.bytes(new Uint8Array(-this.length & 31)) }

  value([kind, value, item]) {
    this.u32(kind)
    if (kind === ARRAY) {
      this.u32(item).u64(value.length)
      for (const one of value) this.#plain(item, one)
    } else {
      this.#plain(kind, value)
    }
    return this
  }

  #plain(kind, value) {
    if (kind === STRING) this.string(value)
    else if (kind === F32) this.f32(value)
    else this.u32(value)
  }

  join() {
    const out = new Uint8Array(this.length)
    let at = 0
    for (const part of this.parts) {
      out.set(part, at)
      at += part.length
    }
    return out
  }
}

/** Random blocks whose scales keep most weights below 1 in magnitude. */
function blocks(next, kind, count) {
  const [values, size, scales] = BLOCKS[kind]
  const out = Uint8Array.from({ length: (count / values) * size }, () => next() >>> 24)
  const view = new DataView(out.buffer)
  for (let at = 0; at < out.length; at += size) {
    for (const [offset, exponent] of scales) {
      const word = next()
      view.setUint16(at + offset, ((word >>> 16) & 0x83ff) | ((exponent + (word & 1)) << 10), true)
    }
  }
  return out
}

/** Random weights between 1/32 and 1 in magnitude, times 2^-`shrink`, as the stored bits. */
function weights(next, kind, count, shrink = 0) {
  if (BLOCKS[kind]) return blocks(next, kind, count)
  const [bits, fraction, top] = { F32: [32, 23, 126], BF16: [16, 7, 126], F16: [16, 10, 14] }[kind]
  const out = new (bits === 32 ? Uint32Array : Uint16Array)(count)
  for (let i = 0; i < count; i++) {
    const word = next()
    const exponent = top - shrink - (word % 5)
    out[i] = ((word >>> 31) * 2 ** (bits - 1)) + exponent * 2 ** fraction + ((next() >>> 3) & (2 ** fraction - 1))
  }
  return out
}

/** Rows for the head: quiet ones that never win, then pairs whose second row is the first moved by one ULP. */
function pairedRows(next, hidden) {
  const out = new Uint32Array((FIRST_PAIR + 2 * PAIRS) * hidden)
  out.set(weights(next, 'F32', FIRST_PAIR * hidden, 8))
  for (let i = 0; i < PAIRS; i++) {
    const row = weights(next, 'F32', hidden)
    const at = (FIRST_PAIR + 2 * i) * hidden
    out.set(row, at)
    out.set(row.map((bits) => bits + (next() & 1 ? 1 : -1)), at + hidden)
  }
  return out
}

function tokenizerMetadata(stop) {
  const controls = ['<unk>', '<s>', '</s>']
  const bytes = Array.from({ length: 256 }, (_, i) => `<0x${i.toString(16).toUpperCase().padStart(2, '0')}>`)
  const paired = Array.from({ length: 2 * PAIRS }, (_, i) => pairedCharacter(i))
  const tokens = [...controls, ...bytes, ...PIECES, ...paired]
  const scores = tokens.map((_, i) => (i < 259 ? 0 : 259 - i))
  const types = tokens.map((_, i) => (i === 0 ? 2 : i < 3 ? 3 : i < 259 ? 6 : 1))
  return {
    'tokenizer.ggml.model': [STRING, 'llama'],
    'tokenizer.ggml.tokens': [ARRAY, tokens, STRING],
    'tokenizer.ggml.scores': [ARRAY, scores, F32],
    'tokenizer.ggml.token_type': [ARRAY, types, I32],
    'tokenizer.ggml.bos_token_id': [U32, 1],
    'tokenizer.ggml.eos_token_id': [U32, stop],
    'tokenizer.chat_template': [STRING, "{{ bos_token }}{{ messages[-1]['content'] }}"],
  }
}

/** Gives a one-layer F32 model large terms that cancel, so that adding a sum in another order moves tokens. */
export function cancelling(tensors) {
  const huge = 2 ** 40
  const named = Object.fromEntries(tensors.map(({ name, shape, data }) => [name.replace(/^blk\.0\.|\.weight$/g, ''), {
    row: (r) => new Float32Array(data.buffer, 4 * r * shape[0], shape[0]), rows: shape[1] ?? 1,
  }]))
  const rowsOf = (name) => Array.from({ length: named[name].rows }, (_, r) => named[name].row(r))
  const twinRows = (name, ...rows) => rows.forEach((r) => named[name].row(r + 1).set(named[name].row(r)))
  const opposite = (name, ...columns) => {
    for (const row of rowsOf(name)) for (const c of columns) row.set([huge, -huge], c)
  }
  for (const row of ['token_embd', 'attn_norm', 'ffn_norm', 'output_norm'].flatMap(rowsOf)) row[8] = row[7]
  for (const name of ['attn_q', 'attn_v']) twinRows(name, 2, 6)
  for (const name of ['ffn_gate', 'ffn_up']) twinRows(name, 4)
  for (const name of ['attn_output', 'ffn_down']) twinRows(name, 7)
  for (const name of ['attn_q', 'attn_k', 'attn_v', 'ffn_gate', 'ffn_up', 'output']) opposite(name, 7)
  opposite('attn_output', 2, 6)
  opposite('ffn_down', 4)
  const keys = rowsOf('attn_k')
  keys[2].forEach((w, c) => { [keys[2][c], keys[3][c]] = [w * huge, -w * huge] })
  for (const row of keys.slice(4)) row.fill(0)
  for (const row of rowsOf('attn_v').slice(4)) row[12] = huge
  for (const row of rowsOf('token_embd')) row[12] = 0
  const [a, b] = ['a', 'b'].map((piece) => named.token_embd.row(259 + PIECES.indexOf(piece)))
  a[12] = 1
  b.set(a)
  b[12] = -1
  return tensors
}

/** `kinds` gives tensors their own type, `metadata` replaces entries (null drops one), `alter` edits the list. */
export function tinyModel({
  seed = 1, kind = 'F32', kinds = {}, tied = false, layers = 2, hidden = 16, heads = 4, kvHeads = 2, headDim = 4,
  ropeDims = headDim, ropeBase = 10000, intermediate = 24, context = 256, stop = 2, metadata = {},
  alter = (tensors) => tensors,
} = {}) {
  const next = randomBits(seed)
  const rows = FIRST_PAIR + 2 * PAIRS
  const matrix = (name, ...shape) => {
    const stored = kinds[name.split('.').at(-2)] ?? kind
    return { name, shape, kind: stored, data: weights(next, stored, shape[0] * shape[1]) }
  }
  const norm = (name) => ({ name, shape: [hidden], kind: 'F32', data: weights(next, 'F32', hidden) })
  const head = pairedRows(next, hidden)
  const table = (name, data) => {
    if (BLOCKS[kinds[name.split('.')[0]]]) return matrix(name, hidden, rows)
    return { name, shape: [hidden, rows], kind: 'F32', data }
  }
  const tensors = alter([
    table('token_embd.weight', tied ? head : weights(next, 'F32', hidden * rows)),
    ...(tied ? [] : [table('output.weight', head)]),
    norm('output_norm.weight'),
    ...Array.from({ length: layers }, (_, i) => [
      norm(`blk.${i}.attn_norm.weight`), norm(`blk.${i}.ffn_norm.weight`),
      matrix(`blk.${i}.attn_q.weight`, hidden, heads * headDim),
      matrix(`blk.${i}.attn_k.weight`, hidden, kvHeads * headDim),
      matrix(`blk.${i}.attn_v.weight`, hidden, kvHeads * headDim),
      matrix(`blk.${i}.attn_output.weight`, heads * headDim, hidden),
      matrix(`blk.${i}.ffn_gate.weight`, hidden, intermediate),
      matrix(`blk.${i}.ffn_up.weight`, hidden, intermediate),
      matrix(`blk.${i}.ffn_down.weight`, intermediate, hidden),
    ]).flat(),
  ])
  const entries = Object.entries({
    'general.architecture': [STRING, 'llama'],
    'llama.block_count': [U32, layers],
    'llama.embedding_length': [U32, hidden],
    'llama.feed_forward_length': [U32, intermediate],
    'llama.attention.head_count': [U32, heads],
    'llama.attention.head_count_kv': [U32, kvHeads],
    'llama.attention.key_length': [U32, headDim],
    'llama.attention.value_length': [U32, headDim],
    'llama.rope.dimension_count': [U32, ropeDims],
    'llama.rope.freq_base': [F32, ropeBase],
    'llama.context_length': [U32, context],
    'llama.attention.layer_norm_rms_epsilon': [F32, 1e-5],
    ...tokenizerMetadata(stop),
    ...metadata,
  }).filter(([, value]) => value !== null)
  const file = new Writer().bytes(new TextEncoder().encode('GGUF')).u32(3).u64(tensors.length).u64(entries.length)
  for (const [key, value] of entries) file.string(key).value(value)
  let offset = 0
  for (const { name, shape, kind: stored, data } of tensors) {
    file.string(name).u32(shape.length)
    for (const size of shape) file.u64(size)
    file.u32(KINDS[stored]).u64(offset)
    offset += (data.byteLength + 31) & ~31
  }
  file.pad()
  for (const { data } of tensors) file.bytes(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)).pad()
  return file.join()
}

/** The models whose replies native_replies.json holds. */
export const GOLDEN_MODELS = {
  f32: {},
  f16_tied: { seed: 2, kind: 'F16', tied: true, heads: 2, kvHeads: 2, headDim: 8, ropeBase: 500000 },
  bf16_part_rope: {
    seed: 3, kind: 'BF16', layers: 3, heads: 2, kvHeads: 1, headDim: 6, ropeDims: 4, ropeBase: 1000000,
  },
  cancelling: { seed: 4, layers: 1, heads: 2, kvHeads: 2, ropeDims: 2, alter: cancelling },
}

/** The models whose replies native_quant.json holds. The last one mixes types as a Q4_K_M file does. */
export const QUANT_MODELS = {
  q4_0: { seed: 5, kind: 'Q4_0', hidden: 32, headDim: 8, intermediate: 64, kinds: { token_embd: 'Q4_0' } },
  q4_1_q8_0_tied: {
    seed: 6, kind: 'Q4_1', layers: 1, hidden: 64, heads: 2, kvHeads: 1, headDim: 32, intermediate: 32, tied: true,
    kinds: { token_embd: 'Q8_0', attn_output: 'Q8_0', ffn_up: 'F16' },
  },
  q4_k_m: {
    seed: 7, kind: 'Q4_K', layers: 1, hidden: 256, kvHeads: 2, headDim: 64, intermediate: 256,
    kinds: { attn_v: 'Q6_K', ffn_down: 'Q6_K', token_embd: 'Q4_K', output: 'Q6_K' },
  },
}
