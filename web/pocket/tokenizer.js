/** Score-ranked SentencePiece encoding and decoding, as zig/src/core/gguf_tokenizer_encode.zig runs it. */
import { byteString, stringBytes } from './gguf.js'

const SPACE = '\xe2\x96\x81'
const CONTROL = 3

function sequenceLength(lead) {
  if (lead < 0x80) return 1
  if (lead >= 0xc0 && lead < 0xe0) return 2
  if (lead >= 0xe0 && lead < 0xf0) return 3
  return lead >= 0xf0 && lead < 0xf8 ? 4 : 1
}

export class Tokenizer {
  constructor(vocabulary) {
    Object.assign(this, vocabulary)
    this.ids = new Map()
    this.byteIds = new Array(256).fill(this.unknown)
    this.tokens.forEach((piece, id) => {
      if (!this.ids.has(piece)) this.ids.set(piece, id)
      const byte = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece)
      if (byte) this.byteIds[parseInt(byte[1], 16)] = id
    })
  }

  /** The prompt's token ids: BOS, then the text without matching special tokens in it. */
  encode(text) {
    const typed = byteString(new TextEncoder().encode(text))
    const lead = this.spacePrefix && typed.length > 0 && typed[0] !== ' ' ? SPACE : ''
    const ids = this.#merge(lead + typed.replaceAll(' ', SPACE))
    return this.bos === undefined ? ids : [this.bos, ...ids]
  }

  #symbols(text) {
    const symbols = []
    for (let at = 0; at < text.length;) {
      const end = Math.min(at + sequenceLength(text.charCodeAt(at)), text.length)
      const id = this.ids.get(text.slice(at, end))
      if (id !== undefined) symbols.push({ id, start: at, end })
      else for (let i = at; i < end; i++) symbols.push({ id: this.byteIds[text.charCodeAt(i)], start: i, end: i + 1 })
      at = end
    }
    return symbols
  }

  /** Joins the best-scored adjacent pair, leftmost first on a tie, until no pair is in the vocabulary. */
  #merge(text) {
    const symbols = this.#symbols(text)
    const pairs = []
    const rank = (i) => {
      const next = symbols[i + 1]
      const id = next && this.ids.get(text.slice(symbols[i].start, next.end))
      pairs[i] = id === undefined || this.types[id] === CONTROL ? undefined : { id, score: this.scores[id] }
    }
    symbols.forEach((_, i) => rank(i))
    for (;;) {
      let best = -1
      for (let i = 0; i < pairs.length; i++) {
        if (pairs[i] && (best < 0 || pairs[i].score > pairs[best].score)) best = i
      }
      if (best < 0) return symbols.map((symbol) => symbol.id)
      symbols[best] = { id: pairs[best].id, start: symbols[best].start, end: symbols[best + 1].end }
      symbols.splice(best + 1, 1)
      pairs.splice(best + 1, 1)
      rank(best)
      if (best > 0) rank(best - 1)
    }
  }

  /** One token's bytes, one character each, with the space marker turned back into a space. */
  piece(id) {
    const piece = this.tokens[id] ?? ''
    if (this.types[id] === CONTROL) return piece
    const byte = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece)
    return byte ? String.fromCharCode(parseInt(byte[1], 16)) : piece.replaceAll(SPACE, ' ')
  }

  /** The ids' text. `continues` keeps a leading space, which a reply that follows a prompt has. */
  decode(ids, continues = false) {
    let out = ''
    let first = !continues && this.spacePrefix
    for (const id of ids) {
      const piece = this.piece(id)
      const control = this.types[id] === CONTROL
      out += first && !control && piece[0] === ' ' ? piece.slice(1) : piece
      if (!control) first = false
    }
    return new TextDecoder().decode(stringBytes(out))
  }

  /** The text that re-encodes to exactly `ids`, or null when the tokenizer would split it another way. */
  textFor(ids) {
    const typed = this.bos !== undefined && ids[0] === this.bos ? ids.slice(1) : ids
    if (typed.some((id) => this.types[id] === CONTROL)) return null
    const text = this.decode(typed)
    const again = this.encode(text)
    return again.length === ids.length && again.every((id, i) => id === ids[i]) ? text : null
  }
}
