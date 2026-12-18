import assert from 'node:assert/strict'
import { capScrollbackAnsiSafe } from './terminal-multiplex'

const ESC = '\x1b'
// Each sequence has a CSI parameter byte that is not a digit, ';' or '?', such as ':' (truecolor) or '>'.
for (const sequence of [`${ESC}[38:2::255:128:0m`, `${ESC}[>4;2m`, `${ESC}[=5u`, `${ESC}[<1u`]) {
  const text = `old output ${sequence}kept text`
  const cutAt = text.indexOf(sequence) + 3
  const capped = capScrollbackAnsiSafe(text, text.length - cutAt)
  assert.equal(capped, 'kept text', `a cut inside ${JSON.stringify(sequence)} moves past the whole sequence`)
}
assert.equal(capScrollbackAnsiSafe(`ab${ESC}[1;31mcdef`, 6), 'cdef', 'digit parameters are still skipped as before')
console.log('terminal multiplex CSI parameter tests passed')
