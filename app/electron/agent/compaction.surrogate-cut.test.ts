import assert from 'node:assert/strict'
import { deterministicCompactionSummary, renderTranscript } from './compaction.ts'
import type { ApiMessage } from './types'

const LONE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const user = (content: string): ApiMessage => ({ role: 'user', content })

const transcript = renderTranscript([user('a'.repeat(29_993) + '\u{1F600}'.repeat(20_000) + 'b')])
assert.doesNotMatch(transcript, LONE, 'the elided transcript neither ends its head nor starts its tail inside a surrogate pair')
assert.ok(transcript.startsWith('USER: ' + 'a'.repeat(29_993) + '\n\n…[middle elided]…'))
assert.ok(transcript.endsWith('\u{1F600}'.repeat(8_999) + 'b'))

const summary = deterministicCompactionSummary([user('a'.repeat(7_176) + '\u{1F600}'.repeat(3_000))])
assert.doesNotMatch(summary, LONE, 'a shortened message keeps whole characters on both sides of the omission marker')
assert.ok(summary.length <= 12_000)

const emoji = [user('\u{1F600}'.repeat(200)), user('x' + '\u{1F600}'.repeat(200)), user('\u{1F600}'.repeat(200))]
for (let maxChars = 150; maxChars <= 420; maxChars++) {
  const text = deterministicCompactionSummary(emoji, maxChars)
  assert.doesNotMatch(text, LONE, `summary capped at ${maxChars} units stays valid UTF-16`)
  assert.ok(text.length <= maxChars)
}
console.log('compaction surrogate cut: ok')
