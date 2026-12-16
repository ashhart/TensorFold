import assert from 'node:assert/strict'
import type { Thread, Ticket } from '../../agent/types'
import { summarizeTicketWorkerOutcome } from './ticket-helpers'

const ticket = { id: 't1', title: 'Synthetic ticket' } as unknown as Ticket
const run = (command: string, output: string) => {
  const thread = { id: 'thread-1', timeline: [{ id: 'i1', kind: 'tool', command, output, state: 'ok' }] } as unknown as Thread
  return summarizeTicketWorkerOutcome(ticket, thread, 'build', false, null)
}

// Node's test runner ends every run with label-first counts, `# cancelled 0` included (TAP, and spec with ℹ).
const tap = 'TAP version 13\nok 1 - adds\nok 2 - subtracts\n1..2\n# tests 2\n# suites 0\n# pass 2\n# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n# duration_ms 41.2'
const spec = '✔ adds (0.4ms)\n✔ subtracts (0.1ms)\nℹ tests 2\nℹ suites 0\nℹ pass 2\nℹ fail 0\r\nℹ cancelled 0\r\nℹ skipped 0\nℹ todo 0'
for (const [command, output] of [['node --test', tap], ['npx tsx --test src/math.test.ts', spec], ['npm test', `> app@1.0.0 test\n> node --test\n\n${tap}`]] as const) {
  const out = run(command, output)
  assert.equal(out.testsPassed, true, `a passing node:test run counts as passed: ${command}`)
  assert.ok(out.evidence.some(item => item.kind === 'test' && item.summary.startsWith(`Test passed: ${command}`)), command)
}

// A run with a failed or cancelled test is still a failure, even if its exit status was lost.
for (const output of [
  tap.replace('# pass 2\n# fail 0', '# pass 1\n# fail 1'),
  spec.replace('ℹ fail 0', 'ℹ fail 1'),
  tap.replace('# cancelled 0', '# cancelled 1'),
  'ok 1 - adds\n# fail 0\n# cancelled 0\nError: listen EADDRINUSE',
]) {
  const out = run('node --test', output)
  assert.equal(out.testsPassed, false, output)
  assert.ok(!out.evidence.some(item => item.kind === 'test'), output)
}

// A count of 0 outside a label-first summary line keeps its meaning.
assert.equal(run('npm test', 'Test 0 failed').testsPassed, false)
assert.equal(run('npm test', 'cancelled 0 of 3 jobs').testsPassed, false)

console.log('PASS ticket helpers: a passing node:test run is not failed by its "# cancelled 0" summary line')
