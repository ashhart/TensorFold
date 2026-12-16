import assert from 'node:assert/strict'
import { nativeCli } from './command'

// A real child process writes each UTF-8 character in two pipe chunks, separated by a timer.
const child = (stream: 'stdout' | 'stderr', first: number[], second: number[]) =>
  `process.${stream}.write(Buffer.from(${JSON.stringify(first)})); setTimeout(() => process.${stream}.write(Buffer.from(${JSON.stringify(second)})), 150)`
const run = (script: string) => nativeCli(process.execPath, ['-e', script], { PATH: process.env.PATH }, new AbortController().signal, 10_000)

const split = Buffer.from('{"model":"café-α","note":"✓ ready 🚀"}', 'utf8')
const at = split.indexOf(Buffer.from('é')) + 1
const stdout = await run(child('stdout', [...split.subarray(0, at)], [...split.subarray(at)]))
assert.equal(stdout.code, 0)
assert.equal(stdout.stdout, split.toString('utf8'))
assert.deepEqual(JSON.parse(stdout.stdout), { model: 'café-α', note: '✓ ready 🚀' })
assert.equal(stdout.stderr, '')

const emoji = Buffer.from('warn: 🚀 done', 'utf8')
const middle = emoji.indexOf(Buffer.from('🚀')) + 2
const stderr = await run(child('stderr', [...emoji.subarray(0, middle)], [...emoji.subarray(middle)]))
assert.equal(stderr.stderr, 'warn: 🚀 done')
assert.equal(stderr.stdout, '')

// Bytes that never complete a character still decode to one replacement character at exit.
const truncated = await run('process.stdout.write(Buffer.from([0x6f, 0x6b, 0xc3]))')
assert.equal(truncated.stdout, 'ok�')

// ASCII plus a lone UTF-8 lead byte: the U+FFFD flushed at exit adds three bytes the output limits must count.
const leadTail = (stream: 'stdout' | 'stderr', ascii: number) =>
  `process.${stream}.write(Buffer.alloc(${ascii}, 0x61)); process.${stream}.write(Buffer.from([0xc3]))`
for (const [stream, limit] of [['stdout', 4 * 1024 * 1024], ['stderr', 1024 * 1024]] as const) {
  const atLimit = await run(leadTail(stream, limit - 3))
  assert.equal(atLimit.code, 0)
  assert.equal(Buffer.byteLength(atLimit[stream]), limit)
  assert.ok(atLimit[stream].endsWith('a\uFFFD'))
  await assert.rejects(run(leadTail(stream, limit - 2)), /exceeded its command output limit/)
  await assert.rejects(run(leadTail(stream, limit)), /exceeded its command output limit/)
}

console.log('PASS native CLI output: UTF-8 characters split across pipe chunks decode intact on stdout and stderr')
