/** Reads a GGUF v3 file and admits the llama models the pocket engines reproduce bit for bit. */
import { BLOCKS } from './wgsl/quant.js'

const DENSE = { F32: { values: 1, size: 4 }, F16: { values: 1, size: 2 }, BF16: { values: 1, size: 2 } }
const NUMBERS = { F32: 0, F16: 1, Q4_0: 2, Q4_1: 3, Q8_0: 8, Q4_K: 12, Q6_K: 14, BF16: 30 }
const KINDS = new Map(Object.entries(NUMBERS).map(([name, n]) => [n, { name, ...DENSE[name], ...BLOCKS[name] }]))
const LIMIT = BigInt(Number.MAX_SAFE_INTEGER)

/** The chat template `prepare_model.py` writes: BOS, then the last message as it was typed. */
export const PASSTHROUGH_TEMPLATE = "{{ bos_token }}{{ messages[-1]['content'] }}"

/** Bytes as a string of one character per byte, so vocabulary lookups compare bytes as the server does. */
export function byteString(bytes) {
  let out = ''
  for (let i = 0; i < bytes.length; i += 4096) out += String.fromCharCode(...bytes.subarray(i, i + 4096))
  return out
}

export function stringBytes(text) {
  return Uint8Array.from(text, (c) => c.charCodeAt(0))
}

class Reader {
  constructor(bytes) {
    this.bytes = bytes
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    this.at = 0
  }

  take(size) {
    const at = this.at
    if (size > this.bytes.length - at) throw new Error('GGUF: the file ends inside its header')
    this.at += size
    return at
  }

  u32() {
    return this.view.getUint32(this.take(4), true)
  }

  u64() {
    const value = this.view.getBigUint64(this.take(8), true)
    if (value > LIMIT) throw new Error('GGUF: a count or offset is out of range')
    return Number(value)
  }

  string() {
    const size = this.u64()
    const at = this.take(size)
    return byteString(this.bytes.subarray(at, at + size))
  }

  value(kind) {
    const { view } = this
    switch (kind) {
      case 0: return view.getUint8(this.take(1))
      case 1: return view.getInt8(this.take(1))
      case 2: return view.getUint16(this.take(2), true)
      case 3: return view.getInt16(this.take(2), true)
      case 4: return this.u32()
      case 5: return view.getInt32(this.take(4), true)
      case 6: return view.getFloat32(this.take(4), true)
      case 7: return view.getUint8(this.take(1)) !== 0
      case 8: return this.string()
      case 9: return this.array()
      case 10: return this.u64()
      case 11: return Number(view.getBigInt64(this.take(8), true))
      case 12: return view.getFloat64(this.take(8), true)
      default: throw new Error(`GGUF: unknown metadata type ${kind}`)
    }
  }

  array() {
    const kind = this.u32()
    const count = this.u64()
    if (count > this.bytes.length - this.at) throw new Error('GGUF: an array is longer than the file')
    return Array.from({ length: count }, () => this.value(kind))
  }
}

function readTensor(reader) {
  const name = reader.string()
  const rank = reader.u32()
  if (rank < 1 || rank > 4) throw new Error(`GGUF: tensor '${name}' has rank ${rank}`)
  const shape = Array.from({ length: rank }, () => reader.u64())
  return { name, shape, kind: reader.u32(), offset: reader.u64() }
}

/** Splits a GGUF file into its metadata and its tensors' bytes. */
export function parseGguf(bytes) {
  const reader = new Reader(bytes)
  if (reader.u32() !== 0x46554747) throw new Error('not a GGUF file')
  const version = reader.u32()
  if (version !== 3) throw new Error(`GGUF version ${version} is not supported, only 3`)
  const tensorCount = reader.u64()
  const entryCount = reader.u64()
  const metadata = new Map()
  for (let i = 0; i < entryCount; i++) {
    const key = reader.string()
    metadata.set(key, reader.value(reader.u32()))
  }
  const alignment = metadata.get('general.alignment') ?? 32
  const heads = []
  for (let i = 0; i < tensorCount; i++) heads.push(readTensor(reader))
  const start = Math.ceil(reader.at / alignment) * alignment
  const tensors = new Map()
  for (const { name, shape, kind, offset } of heads) {
    const type = KINDS.get(kind)
    if (!type) {
      throw new Error(`tensor '${name}' has GGML type ${kind}; this page runs ${Object.keys(NUMBERS).join(', ')}`)
    }
    if (shape[0] % type.values !== 0) {
      throw new Error(`GGUF: rows of ${shape[0]} values in '${name}' do not fill ${type.name} blocks of ${type.values}`)
    }
    const size = (shape.reduce((a, b) => a * b, 1) / type.values) * type.size
    if (start + offset + size > bytes.length) throw new Error(`GGUF: tensor '${name}' runs past the end of the file`)
    tensors.set(name, { name, shape, kind: type.name, bytes: bytes.subarray(start + offset, start + offset + size) })
  }
  return { metadata, tensors }
}

function halfBits(h) {
  const sign = (h & 0x8000) << 16
  const exponent = (h >>> 10) & 31
  const fraction = h & 0x3ff
  if (exponent === 31) return (sign | 0x7f800000 | (fraction << 13)) >>> 0
  if (exponent !== 0) return (sign | ((exponent + 112) << 23) | (fraction << 13)) >>> 0
  if (fraction === 0) return sign >>> 0
  const shift = Math.clz32(fraction) - 21
  return (sign | ((113 - shift) << 23) | (((fraction << shift) & 0x3ff) << 13)) >>> 0
}

/** A dense tensor's values as FP32 bits; F16 and BF16 widen exactly. */
export function floatBits(tensor) {
  const { bytes, kind } = tensor
  if (kind === 'F32') {
    if (bytes.byteOffset % 4 === 0) return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4)
    return new Uint32Array(bytes.slice().buffer)
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const widen = kind === 'F16' ? halfBits : (h) => (h << 16) >>> 0
  return Uint32Array.from({ length: bytes.length / 2 }, (_, i) => widen(view.getUint16(2 * i, true)))
}

function readConfig(metadata, embedding) {
  const get = (key, fallback) => {
    const value = metadata.get(`llama.${key}`) ?? fallback
    if (typeof value !== 'number' || !(value > 0)) throw new Error(`GGUF: 'llama.${key}' is missing or not positive`)
    return value
  }
  const scaling = metadata.get('llama.rope.scaling.type') ?? 'none'
  if (scaling !== 'none') throw new Error(`RoPE scaling '${scaling}' is not supported`)
  const hidden = get('embedding_length')
  const heads = get('attention.head_count')
  const kvHeads = get('attention.head_count_kv', heads)
  const headDim = get('attention.key_length', hidden / heads)
  const config = {
    layers: get('block_count'), hidden, heads, kvHeads, headDim,
    intermediate: get('feed_forward_length'),
    ropeDims: get('rope.dimension_count', headDim),
    ropeBase: get('rope.freq_base', 10000),
    eps: Math.fround(get('attention.layer_norm_rms_epsilon')),
    context: Math.min(get('context_length'), 4096),
    rows: embedding.shape[1],
  }
  if (!Number.isInteger(headDim) || heads % kvHeads !== 0 || get('attention.value_length', headDim) !== headDim) {
    throw new Error('GGUF: the attention head sizes do not divide evenly')
  }
  if (config.ropeDims % 2 !== 0 || config.ropeDims > headDim) throw new Error('GGUF: rope.dimension_count is invalid')
  return config
}

function readVocabulary(metadata) {
  const get = (key) => metadata.get(`tokenizer.${key}`)
  const model = get('ggml.model')
  const tokens = get('ggml.tokens')
  if ((model !== 'llama' && model !== 'spm') || get('ggml.merges')?.length > 0) {
    throw new Error(`tokenizer '${model}' is not supported: this page encodes score-ranked SentencePiece vocabularies`)
  }
  if (!Array.isArray(tokens) || tokens.length === 0) throw new Error('GGUF: the tokenizer has no vocabulary')
  if (get('chat_template') !== PASSTHROUGH_TEMPLATE) {
    throw new Error('the model has its own chat template; run prepare_model.py on it so both sides see the same prompt')
  }
  const stops = ['eos', 'eot', 'eom'].map((name) => get(`ggml.${name}_token_id`)).filter((id) => id !== undefined)
  return {
    tokens, stops,
    scores: get('ggml.scores') ?? tokens.map(() => 0),
    types: get('ggml.token_type') ?? tokens.map(() => 1),
    bos: get('ggml.bos_token_id'),
    unknown: get('ggml.unk_token_id') ?? 0,
    spacePrefix: get('ggml.add_space_prefix') ?? true,
  }
}

/** Admits a llama model, or throws the reason it would not run exactly here. */
export function admitModel({ metadata, tensors }) {
  const architecture = metadata.get('general.architecture')
  if (architecture !== 'llama') throw new Error(`architecture '${architecture}' is not supported, only llama`)
  const left = new Map(tensors)
  const take = (name, ...shape) => {
    const tensor = left.get(name)
    if (!tensor) throw new Error(`GGUF: tensor '${name}' is missing`)
    if (tensor.shape.join() !== shape.join()) throw new Error(`GGUF: '${name}' is [${tensor.shape}], not [${shape}]`)
    if (shape.length === 1 && BLOCKS[tensor.kind]) throw new Error(`GGUF: the vector '${name}' is quantized`)
    left.delete(name)
    return tensor
  }
  const embedding = tensors.get('token_embd.weight')
  if (embedding?.shape.length !== 2) throw new Error("GGUF: tensor 'token_embd.weight' is missing")
  const config = readConfig(metadata, embedding)
  const { hidden, intermediate, heads, kvHeads, headDim, rows } = config
  const layers = Array.from({ length: config.layers }, (_, i) => ({
    attnNorm: take(`blk.${i}.attn_norm.weight`, hidden),
    q: take(`blk.${i}.attn_q.weight`, hidden, heads * headDim),
    k: take(`blk.${i}.attn_k.weight`, hidden, kvHeads * headDim),
    v: take(`blk.${i}.attn_v.weight`, hidden, kvHeads * headDim),
    o: take(`blk.${i}.attn_output.weight`, heads * headDim, hidden),
    ffnNorm: take(`blk.${i}.ffn_norm.weight`, hidden),
    gate: take(`blk.${i}.ffn_gate.weight`, hidden, intermediate),
    up: take(`blk.${i}.ffn_up.weight`, hidden, intermediate),
    down: take(`blk.${i}.ffn_down.weight`, intermediate, hidden),
  }))
  const outputNorm = take('output_norm.weight', hidden)
  const head = left.has('output.weight') ? take('output.weight', hidden, rows) : embedding
  take('token_embd.weight', hidden, rows)
  if (left.size > 0) throw new Error(`the model has a tensor this page does not run: '${left.keys().next().value}'`)
  const vocabulary = readVocabulary(metadata)
  const parameters = [...tensors.values()].reduce((sum, t) => sum + t.shape.reduce((a, b) => a * b, 1), 0)
  const model = { ...config, embedding, layers, outputNorm, head, vocabulary, parameters }
  return { ...model, choices: Math.min(rows, vocabulary.tokens.length) }
}
