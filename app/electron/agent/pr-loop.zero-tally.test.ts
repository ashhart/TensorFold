import assert from 'node:assert/strict'
import { buildLocalPrLoopSummary, shouldAutoStartLocalPrReview } from './pr-loop.ts'

function summaryFor(command: string, output: string, meta = 'exit 0') {
  const thread: any = {
    id: 'thread_impl', title: 'Build', kind: 'task', projectId: 'p1', cwd: '/synthetic-root/pr', providerId: 'codex', providerAccountId: null,
    model: 'm', createdAt: 1_000, updatedAt: 2_000, status: 'idle', apiMessages: [], goal: 'Build it.', goalStatus: 'active', plan: [],
    timeline: [
      { id: 'diff_1', kind: 'tool', tool: 'apply_patch', title: 'Edited src/lib.rs', path: 'src/lib.rs', state: 'ok', diff: [{ type: 'add', text: 'fn a() {}' }], meta: '1 line changed', createdAt: 1_200 },
      { id: 'check_1', kind: 'tool', tool: 'run_command', title: 'Run checks', command, output, state: 'ok', meta, createdAt: 1_500 },
    ],
  }
  return buildLocalPrLoopSummary(thread, {
    localPrId: 'lpr_1', branch: 'tfq/pr/lpr_1', baseBranch: 'main', worktree: '/synthetic-root/pr', implementationThreadId: 'thread_impl', reviewThreadId: 'thread_review',
  }, 3_000)
}

const passing: Array<[string, string]> = [
  ['cargo test', 'running 3 tests\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'],
  ['npx tsc --noEmit', 'Found 0 errors.'],
  ['npm run lint', '0 problems (0 errors, 0 warnings)'],
  ['mvn test', 'Tests run: 5, Failures: 0, Errors: 0, Skipped: 0'],
  ['cargo test error_paths', 'test result: ok. 2 passed; 0 failed'],
  ['npm test -- failure-modes.test.ts', 'ok 4 - all passed'],
]
for (const [command, output] of passing) {
  const summary = summaryFor(command, output)
  assert.equal(summary.checkRefs[0].passed, true, `${command}: ${output}`)
  assert.equal(summary.readyForReview, true, `${command} is ready for review`)
  assert.equal(shouldAutoStartLocalPrReview(summary), true)
}

const failing: Array<[string, string, string?]> = [
  ['cargo test', 'test result: FAILED. 2 passed; 1 failed; 0 ignored'],
  ['npx tsc --noEmit', 'src/a.ts(1,1): error TS2304: Cannot find name x.\nFound 1 error.'],
  ['mvn test', 'Tests run: 5, Failures: 2, Errors: 0, Skipped: 0'],
  ['npm test', 'Tests: 10 failed, 0 errors'],
  ['go test ./...', 'ok', 'exit 1'],
]
for (const [command, output, meta] of failing) {
  const summary = summaryFor(command, output, meta)
  assert.equal(summary.checkRefs[0].passed, false, `${command}: ${output}`)
  assert.equal(summary.readyForReview, false)
}
console.log('PASS a passing check that prints zero failure tallies is ready for local PR review')
