// Run: node electron/main/host/ticket-helpers.test-pass-signal.test.ts
import assert from 'node:assert/strict'
import type { Thread, Ticket } from '../../agent/types'
import { summarizeTicketWorkerOutcome } from './ticket-helpers'

const ticket = { id: 't1', title: 'Synthetic ticket' } as unknown as Ticket
const run = (command: string, output: string) => {
  const thread = { id: 'thread-1', timeline: [{ id: 'i1', kind: 'tool', command, output, state: 'ok' }] } as unknown as Thread
  return summarizeTicketWorkerOutcome(ticket, thread, 'build', false, null)
}

for (const [command, output] of [
  ['npx vitest run src/error-handling.test.ts', 'Test Files  1 passed (1)'],
  ['npm test -- --grep "pending invites"', '12 passing'],
  ['cargo test', 'test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured'],
  ['npm run lint', '1 problem (0 errors, 1 warning)'],
  ['npm test', 'Tests: 8 passed, 0 failed\r\nDone'],
] as const) {
  const out = run(command, output)
  assert.equal(out.testsPassed, true, `a passing run is not failed by its command text or a zero count: ${command}`)
  assert.ok(out.evidence.some(item => item.kind === 'test' && item.summary.startsWith(`Test passed: ${command}`)), command)
}
for (const [command, output] of [
  ['cargo test', 'test result: FAILED. 4 passed; 1 failed; 0 ignored'],
  ['npm test', '10 failed'],
  ['npx vitest run', 'exited with code 1'],
  ['npm test', 'Test 0 failed'],
  ['pytest', 'attempt 0 failed: retrying\n3 passed'],
  ['cargo test', 'case 0 failed; 4 passed'],
  ['npm test', '4 passed, 0\nfailed: teardown'],
  ['npm test', '4 passed; 0\nFAILED tests/a.test.ts'],
] as const) {
  const out = run(command, output)
  assert.equal(out.testsPassed, false, `a failing run stays failed: ${output}`)
  assert.ok(!out.evidence.some(item => item.kind === 'test'), output)
}
console.log('PASS ticket helpers: test passes are judged by output; only zero summary counts are not failures')
