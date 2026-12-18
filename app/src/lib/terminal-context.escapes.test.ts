import assert from 'node:assert/strict'
import { buildTerminalReference, stripAnsi, terminalTail } from './terminal-context'

// Escapes that real shells and TUIs print must not leave ESC bytes or their parameters in the reference.
const cases: [string, string, string][] = [
  ['tput sgr0 charset reset', '\x1b[1mbold\x1b(B\x1b[m plain', 'bold plain'],
  ['cursor save/restore and scroll region', '\x1b7\x1b[0;23r\x1b8\x1b[1AProgress: [ 40%]', 'Progress: [ 40%]'],
  ['keypad modes', '\x1b[?1h\x1b=file contents\x1b[?1l\x1b>', 'file contents'],
  ['private CSI parameters', '\x1b[>4;2mvim\x1b[>4;m', 'vim'],
  ['colon truecolor SGR', '\x1b[38:2::255:0:0mred\x1b[0m', 'red'],
  ['terminal reset', '\x1bcclean', 'clean'],
]
for (const [name, input, expected] of cases) assert.equal(stripAnsi(input), expected, name)

// The composer reference built from such a backlog contains only the visible text.
const reference = buildTerminalReference('build', '$ make\r\n\x1b[1;32mok\x1b(B\x1b[m\r\n\x1b7done\x1b8\r\n')
assert.ok(!reference.includes('\x1b'), 'no ESC byte reaches the composer')
assert.match(reference, /```\n\$ make\nok\ndone\n```/)

// Controls: ordinary colours, OSC titles/hyperlinks and plain text are handled as before.
assert.equal(stripAnsi('\x1b[31merror\x1b[0m: \x1b]0;title\x07x \x1b]8;;https://example.test\x1b\\link\x1b]8;;\x1b\\'), 'error: x link')
assert.equal(stripAnsi('plain [brackets] and (parens)'), 'plain [brackets] and (parens)')
assert.equal(terminalTail('a\n\x1b[2Kb\n'), 'a\nb')

console.log('terminal context: common escape sequences are stripped from the reference')
