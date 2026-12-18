import assert from 'node:assert/strict'
import { compressToolOutput } from './tool-output-compression'

const filler = (from: number) => Array.from({ length: 300 }, (_, i) => `step ${from + i}: fetched package metadata`).join('\n')
const error = 'npm error E404 Not Found - GET https://registry.npmjs.org/@acme%2fmissing'
for (const long of [`downloading ${'#'.repeat(13_000)} 100%`, `${'x'.repeat(4_000)}\n${'y'.repeat(4_000)}`]) {
  const output = `${filler(0)}\n${long}\n${error}\n${filler(300)}\n`
  for (const maxChars of [undefined, 8_000]) {
    const result = compressToolOutput({ tool: 'run_command', args: { command: 'npm ci' }, output, ok: false, maxChars })
    assert.equal(result.compressed, true)
    assert.ok(result.content.includes(error), `an error line after ${long.length} chars of context is kept (maxChars ${maxChars})`)
    assert.equal(result.omittedDiagnosticLines, 0)
  }
}

const short = `${filler(0)}\nresolving @acme/missing\nfetching manifest\n${error}\n${filler(300)}\n`
const kept = compressToolOutput({ tool: 'run_command', args: { command: 'npm ci' }, output: short, ok: false, maxChars: 8_000 })
assert.ok(kept.content.includes(`resolving @acme/missing\nfetching manifest\n${error}`), 'short context lines before the error stay whole')
