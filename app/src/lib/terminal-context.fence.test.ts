import assert from 'node:assert/strict'
import { buildTerminalReference, terminalTail } from './terminal-context'

// CommonMark: a fence of N backticks is closed by the first later line of at least N backticks and nothing else.
function firstFencedBlock(markdown: string): { body: string; after: string } | null {
  const lines = markdown.split('\n')
  const open = lines.findIndex((line) => /^`{3,}[^`]*$/.test(line))
  if (open < 0) return null
  const size = /^`+/.exec(lines[open])![0].length
  const close = lines.findIndex((line, index) => index > open && new RegExp(`^\`{${size},}\\s*$`).test(line))
  if (close < 0) return null
  return { body: lines.slice(open + 1, close).join('\n'), after: lines.slice(close + 1).join('\n') }
}

// `cat README.md` prints the file's own fences; the reference still quotes the whole excerpt as one block.
{
  const raw = '$ cat README.md\r\n# App\r\n```bash\r\nnpm i\r\n```\r\n\r\nDone.\r\n$ '
  const reference = buildTerminalReference('zsh', raw)
  const block = firstFencedBlock(`${reference}why does install fail?`)
  assert.ok(block, 'the reference opens and closes a fenced block')
  assert.equal(block.body, terminalTail(raw), 'the inner ``` lines do not end the excerpt early')
  assert.equal(block.after.trim(), 'why does install fail?', 'the question typed after it is outside the block')
  assert.match(reference, /\n````\n/)
}

// A longer run in the output gets a longer fence again.
{
  const raw = 'log\n`````\nmore\n'
  const block = firstFencedBlock(`${buildTerminalReference('build', raw)}next`)
  assert.equal(block?.body, 'log\n`````\nmore')
  assert.equal(block?.after.trim(), 'next')
}

// Controls: output without backtick runs keeps the three-backtick fence, and empty output keeps its note.
{
  assert.equal(buildTerminalReference('zsh', 'ok\n'), 'Regarding recent output from the “zsh” terminal:\n\n```\nok\n```\n\n')
  assert.equal(buildTerminalReference('zsh', 'use `npm test` or ``x``\n'), 'Regarding recent output from the “zsh” terminal:\n\n```\nuse `npm test` or ``x``\n```\n\n')
  assert.equal(buildTerminalReference('zsh', '\n\n'), 'Regarding the “zsh” terminal (no recent output captured): ')
}

console.log('terminal context: output holding its own ``` fences stays inside one quoted block')
