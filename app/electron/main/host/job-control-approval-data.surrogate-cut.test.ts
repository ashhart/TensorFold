import assert from 'node:assert/strict'
import { appendRestoredToolMessage } from './job-control-approval-data'

const restored = (output: string) => {
  const thread: any = { timeline: [], apiMessages: [
    { role: 'user', content: 'read the notes' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'read_file', arguments: '{}' } }] },
  ] }
  appendRestoredToolMessage(thread, { callId: 'call-1', tool: 'read_file' } as any, output)
  const message = thread.apiMessages.at(-1)
  assert.equal(message.role, 'tool')
  assert.equal(message.tool_call_id, 'call-1')
  return message.content as string
}

// The emoji starts at unit 15,999, so a plain 16,000-unit cut keeps only its high surrogate.
const cut = restored(`${'a'.repeat(15_999)}😀 and more`)
const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
assert.doesNotMatch(cut, loneSurrogate, 'the restored tool output does not end in half an emoji')
assert.equal(cut.at(-1), 'a', 'the cut stops before the split emoji')
assert.ok(cut.endsWith('a'.repeat(15_999)), 'everything before the split emoji is kept')
assert.equal(new TextDecoder('utf-8', { fatal: true }).decode(new TextEncoder().encode(cut)), cut, 'the content survives a UTF-8 round trip')

const whole = restored(`${'a'.repeat(15_998)}😀 and more`)
assert.ok(whole.endsWith(`${'a'.repeat(15_998)}😀`), 'an emoji that fits whole is kept')
assert.doesNotMatch(whole, loneSurrogate, 'a whole emoji at the limit stays a valid pair')

const short = restored('ok 😀')
assert.ok(short.endsWith('\n\nok 😀'), 'short output is unchanged')
assert.match(short, /^Tool output restored for read_file\./)
console.log('PASS job-control-approval-data: restored tool output is cut off a surrogate pair')
