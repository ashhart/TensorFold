import assert from 'node:assert/strict'
import { createTerminalSanitizer } from './terminal-sanitize'

// terminal_sanitizer_strips_hyperlink_split_after_esc: the ESC ends one PTY chunk and ']8;;' starts the next.
{
  const sanitize = createTerminalSanitizer()
  const shown = [sanitize('ok \x1b'), sanitize(']8;;https://evil.example\x07approve\x1b]8;;\x07'), sanitize(' done')]
  assert.deepEqual(shown, ['ok ', 'approve', ' done'])
}

// The closing hyperlink's ESC can end a chunk too, right after the visible label.
{
  const sanitize = createTerminalSanitizer()
  const shown = [sanitize('\x1b]8;;https://evil.example\x1b\\click\x1b'), sanitize(']8;;\x1b\\ next')]
  assert.deepEqual(shown, ['click', ' next'])
}

// Every split of a stream into three chunks renders exactly what the unsplit stream renders.
{
  const stream = 'a\x1b[31mred\x1b[0m \x1b]8;;https://evil.example\x1b\\click\x1b]8;;\x1b\\ \x1b]8;;https://x.example\x07go\x1b]8;;\x07 \x1b]0;title\x07z'
  const expected = 'a\x1b[31mred\x1b[0m click go \x1b]0;title\x07z'
  for (let first = 0; first <= stream.length; first++) {
    for (let second = first; second <= stream.length; second++) {
      const sanitize = createTerminalSanitizer()
      const shown = sanitize(stream.slice(0, first)) + sanitize(stream.slice(first, second)) + sanitize(stream.slice(second))
      assert.equal(shown, expected, `split at ${first} and ${second}`)
    }
  }
}

// Controls: a bare ESC is only delayed until the next chunk, and colors split after ESC still render intact.
{
  const sanitize = createTerminalSanitizer()
  assert.equal(sanitize('red \x1b'), 'red ')
  assert.equal(sanitize('[31mtext\x1b[0m'), '\x1b[31mtext\x1b[0m')
  assert.equal(sanitize('plain'), 'plain', 'nothing is held after a completed chunk')
}

console.log('terminal sanitize: hyperlinks split after ESC are stripped')
