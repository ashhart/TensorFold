import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { createTerminalSanitizer, sanitizeTerminalChunk } from './terminal-sanitize'

// OSC-8 hyperlinks are stripped wherever they appear, including split across chunks.
assert.equal(sanitizeTerminalChunk('\x1b]8;;https://evil.example\x1b\\click me\x1b]8;;\x1b\\'), 'click me')
assert.equal(sanitizeTerminalChunk('\x1b]8;;https://evil.example\x07approve\x1b]8;;\x07'), 'approve')
assert.equal(sanitizeTerminalChunk('\x1b]8;;https://evil.example\x1b[0mCLICK\x1b]8;;\x1b[0m'), '\x1b[0mCLICK\x1b[0m', 'bare ESC terminates OSC 8 without consuming the next escape sequence')
assert.equal(sanitizeTerminalChunk('\x1b]8;;https://evil.example\x9cCLICK\x1b]8;;\x9c'), 'CLICK', 'C1 ST (U+009C) terminates OSC 8')
assert.equal(sanitizeTerminalChunk('\x9d8;;https://evil.example\x9cCLICK\x9d8;;\x9c'), 'CLICK', 'C1 OSC (U+009D) introducer is stripped')
assert.equal(sanitizeTerminalChunk('\x1b]008;;https://evil.example\x07CLICK\x1b]08;;\x07'), 'CLICK', 'leading zeros in OSC id 8 are stripped')

const sanitize = createTerminalSanitizer()
assert.equal(sanitize('ok \x1b]8;;https://evil.exa'), 'ok ')
assert.equal(sanitize('mple\x1b\\phish\x1b]8;;\x1b\\'), 'phish', 'a hyperlink split across chunks is still stripped')
assert.equal(sanitize(' plain '), ' plain ', 'carry clears after a completed sequence')

const splitEsc = createTerminalSanitizer()
assert.equal(splitEsc('a\x1b'), 'a')
assert.equal(splitEsc(']8;;https://evil.example\x1b[31mred\x1b]8;;\x1b[0m'), '\x1b[31mred\x1b[0m', 'split ESC introducer and bare-ESC terminator preserve following SGR')

const splitSt = createTerminalSanitizer()
assert.equal(splitSt('\x1b]8;;https://evil.example\x1b'), '')
assert.equal(splitSt('\\clean\x1b]8;;\x1b\\'), 'clean', 'split ESC-backslash ST is consumed cleanly')

// Unterminated or non-BEL-terminated OSC sequences must not withhold later output indefinitely.
const bareEscOsc = createTerminalSanitizer()
assert.equal(bareEscOsc('\x1b]0;title\x1b[32mgreen'), '\x1b]0;title\x1b[32mgreen', 'bare ESC ends OSC hold-back')
assert.equal(bareEscOsc('\x1b]0;aborted\x18next'), '\x1b]0;aborted\x18next', 'CAN ends OSC hold-back')
assert.equal(bareEscOsc('\x1b]0;aborted\x1anext'), '\x1b]0;aborted\x1anext', 'SUB ends OSC hold-back')
assert.equal(bareEscOsc('\x1b]0;c1\x9cnext'), '\x1b]0;c1\x9cnext', 'C1 ST ends OSC hold-back')

const unbounded = createTerminalSanitizer()
const bigTitle = `\x1b]0;${'x'.repeat(5000)}`
assert.equal(unbounded(bigTitle), bigTitle, 'oversized unterminated non-OSC-8 flushes instead of freezing the pane')
assert.equal(unbounded('after'), 'after')

const hugeOsc8 = createTerminalSanitizer()
assert.equal(hugeOsc8(`\x1b]8;;https://evil.example/${'a'.repeat(5000)}`), '', 'oversized OSC 8 is dropped rather than flushed through')
assert.equal(hugeOsc8('more\x07visible\x1b]8;;\x07'), 'visible')

// Everything else — colors, cursor addressing, titles, plain text — passes through,
// including a title sequence split across chunks (held back, then rendered complete).
const keep = '\x1b[31mred\x1b[0m \x1b[2J\x1b[H\x1b]0;title\x07plain ✓ ü'
assert.equal(sanitizeTerminalChunk(keep), keep)

const splitTitle = createTerminalSanitizer()
assert.equal(splitTitle('a\x1b]0;tit'), 'a', 'a partial OSC opener is held back')
assert.equal(splitTitle('le\x07b'), '\x1b]0;title\x07b', 'the held-back bytes reappear once the sequence completes')
assert.equal(splitTitle('done'), 'done')

// xterm itself must also neutralize OSC 8 at the parser level in useXterm.
const useXtermSource = readFileSync(path.join(__dirname, '../components/terminals/useXterm.ts'), 'utf8')
assert.match(useXtermSource, /registerOscHandler\(\s*8\s*,/, 'useXterm registers a custom OSC 8 no-op handler')

console.log('terminal sanitize tests passed')
