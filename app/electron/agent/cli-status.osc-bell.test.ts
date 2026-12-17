import assert from 'node:assert/strict'
import { nextStatus } from './cli-status'

const bytes = (text: string) => Buffer.from(text, 'utf8')

assert.equal(nextStatus('busy', bytes('\x1b]0;user@box: ~/src\x07$ ')), 'busy', 'a window title ended by BEL is not a bell')
assert.equal(nextStatus('idle', bytes('\x1b]2;✳ Working\x07\x1b]7;file://box/srv\x07done\n')), 'busy', 'title and cwd updates')
assert.equal(nextStatus('busy', bytes('\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\')), 'busy', 'ST-terminated hyperlink')
assert.equal(nextStatus('busy', bytes('\x1b]0;title\x07Approve? \x07')), 'attention', 'a bare BEL after a title still rings')
assert.equal(nextStatus('busy', bytes('\x07')), 'attention', 'a lone BEL rings')
assert.equal(nextStatus('attention', bytes('\x1b]0;title\x07')), 'attention', 'attention stays latched')
console.log('cli-status OSC bell: ok')
