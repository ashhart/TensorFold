// Strip only OSC 8 links to prevent PTY phishing; preserve other escapes and bound carry across chunks.

const OSC_8_STREAM = /(?:\x1b\]|\x9d)0*8;[^\x07\x18\x1a\x1b\x9c]*(?:\x07|\x9c|\x18|\x1a|\x1b\\|(?=\x1b[^\\]))/g
const OSC_8_SINGLE = /(?:\x1b\]|\x9d)0*8;[^\x07\x18\x1a\x1b\x9c]*(?:\x07|\x9c|\x18|\x1a|\x1b\\|(?=\x1b(?!\\)))/g
const OSC_8_PREFIX = /^(?:\x1b\]|\x9d)0*8;/
const OSC_DONE = /[\x07\x18\x1a\x9c]|\x1b[\s\S]/
const MAX_OSC_CARRY = 4096

function findLastOscOpen(text: string): number {
  const esc = text.lastIndexOf('\x1b]')
  const c1 = text.lastIndexOf('\x9d')
  return Math.max(esc, c1)
}

export function sanitizeTerminalChunk(chunk: string): string {
  return chunk.replace(OSC_8_SINGLE, '')
}

export function createTerminalSanitizer(): (chunk: string) => string {
  let carry = ''
  let droppingOsc8 = false
  return (chunk: string): string => {
    let input = carry + chunk
    carry = ''
    if (droppingOsc8) {
      const m = /[\x07\x18\x1a\x1b\x9c]/.exec(input)
      if (!m) return ''
      const idx = m.index
      const ch = input[idx]
      if (ch === '\x1b') {
        if (idx + 1 >= input.length) {
          carry = '\x1b'
          return ''
        }
        input = input[idx + 1] === '\\' ? input.slice(idx + 2) : input.slice(idx)
      } else {
        input = input.slice(idx + 1)
      }
      droppingOsc8 = false
    }
    let out = input.replace(OSC_8_STREAM, '')
    // Hold back a trailing partial OSC sequence until it terminates or hits the carry cap.
    const lastOpen = findLastOscOpen(out)
    if (lastOpen >= 0) {
      const tail = out.slice(lastOpen)
      const afterOpen = tail.startsWith('\x1b]') ? tail.slice(2) : tail.slice(1)
      if (!OSC_DONE.test(afterOpen)) {
        if (tail.length <= MAX_OSC_CARRY) {
          carry = tail
          return out.slice(0, lastOpen)
        }
        if (OSC_8_PREFIX.test(tail)) {
          droppingOsc8 = true
          return out.slice(0, lastOpen)
        }
        return out
      }
    }
    if (out.endsWith('\x1b')) {
      carry = '\x1b'
      out = out.slice(0, -1)
    }
    return out
  }
}
